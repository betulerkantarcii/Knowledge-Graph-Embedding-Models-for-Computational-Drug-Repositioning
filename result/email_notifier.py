#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MQTT subscriber -> Email notifier for cycle summaries
Sends ONE email after each full sweep of all models:
- If any model's results_with_publications increased vs cache: list only those changes.
- Otherwise: "no changes" email.
"""

import os
import json
import smtplib
from email.mime.text import MIMEText
import paho.mqtt.client as mqtt

# MQTT
MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USER = os.getenv("MQTT_USER", "")
MQTT_PASS = os.getenv("MQTT_PASS", "")

# Subscribe to the summary topic emitted by the backend
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "kge/refresh/summary")

# SMTP
SMTP_HOST = os.getenv("SMTP_HOST", "localhost")
SMTP_PORT = int(os.getenv("SMTP_PORT", "25"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
EMAIL_FROM = os.getenv("EMAIL_FROM", "kge-notify@localhost")
EMAIL_TO   = os.getenv("EMAIL_TO",   "you@example.com")

def send_email(subject: str, body: str):
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO

    use_ssl = os.getenv("SMTP_USE_SSL", "0") == "1"

    if use_ssl:
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as s:
            # s.set_debuglevel(1)  # enable for verbose SMTP logs
            if SMTP_USER or SMTP_PASS:
                s.login(SMTP_USER, SMTP_PASS)
            s.sendmail(EMAIL_FROM, [EMAIL_TO], msg.as_string())
    else:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as s:
            # s.set_debuglevel(1)  # enable for verbose SMTP logs
            if SMTP_USER or SMTP_PASS or os.getenv("SMTP_FORCE_STARTTLS", "0") == "1":
                s.starttls()
                if SMTP_USER or SMTP_PASS:
                    s.login(SMTP_USER, SMTP_PASS)
            s.sendmail(EMAIL_FROM, [EMAIL_TO], msg.as_string())

def format_summary_email(payload: dict) -> tuple[str, str]:
    """
    Build subject/body from a cycle_summary payload.
    payload:
      {
        "event": "cycle_summary",
        "ts": 123456,
        "any_changes": bool,
        "changed": [ {model_name, old, new, delta, increased}, ... ],
        "all":     [ ... per model ... ]
      }
    """
    any_changes = payload.get("any_changes", False)
    changed = payload.get("changed", [])
    all_items = payload.get("all", [])
    ts = payload.get("ts")

    if any_changes and changed:
        subject = "[KGE] Cycle summary: NEW publications found"
        lines = ["New results_with_publications detected in:"]
        for x in changed:
            lines.append(f"- {x['model_name']}: {x['old']} -> {x['new']} (Δ{('+ ' if x['delta']>=0 else '')}{x['delta']})")
        # Optionally show a compact table of all models:
        lines.append("\nAll models (old → new):")
        for x in all_items:
            lines.append(f"  · {x['model_name']}: {x['old']} → {x['new']} (Δ{('+ ' if x['delta']>=0 else '')}{x['delta']})")
        body = "\n".join(lines)
    else:
        subject = "[KGE] Cycle summary: no changes"
        lines = ["No increases in results_with_publications this cycle.", "", "All models (old → new):"]
        for x in all_items:
            lines.append(f"  · {x['model_name']}: {x['old']} → {x['new']} (Δ{('+ ' if x['delta']>=0 else '')}{x['delta']})")
        body = "\n".join(lines)

    # Append timestamp if you’d like
    if ts:
        body += f"\n\nTimestamp: {ts}"
    return subject, body

def on_connect(client, userdata, flags, reason_code, properties):
    print(f"[EmailWorker] MQTT connected: reason_code={reason_code}")
    client.subscribe(MQTT_TOPIC, qos=1)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except Exception:
        print("[EmailWorker] Non-JSON payload; skipping.")
        return

    if payload.get("event") != "daily_job_finished":
        return  # ignore others

    any_changes = payload.get("any_changes", False)
    changed = payload.get("changed", [])
    all_items = payload.get("all", [])
    ts = payload.get("ts")

    if any_changes and changed:
        subject = "[KGE] Daily update: new results found"
        lines = ["New publications found:"]
        for x in changed:
            # --- UPDATED: include both pair-count and PMID changes ---
            pair_delta = x.get("delta", 0)
            parts = []
            if x.get("pairs_increased"):
                parts.append(f"pairs: {x.get('old')} → {x.get('new')} (Δ{pair_delta:+d})")
            if x.get("articles_increased"):
                article_changes = x.get("article_changes", [])
                total_new_pmids = sum(c.get("delta_pmid", 0) for c in article_changes)
                parts.append(f"PMIDs: +{total_new_pmids} across {len(article_changes)} pair(s)")
            if not parts:
                # fallback if old payload without new fields
                parts.append(f"pairs: {x.get('old')} → {x.get('new')} (Δ{pair_delta:+d})")

            lines.append(f"- {x['model_name']}: " + "; ".join(parts))
    else:
        subject = "[KGE] Daily update: no new publications"
        lines = ["No increases in results_with_publications today."]


    lines.append("\nFull model status:")
    for x in all_items:
        pair_delta = x.get("delta", 0)
        base_line = f"· {x['model_name']}: {x.get('old')} → {x.get('new')} (Δ{pair_delta:+d})"
        if x.get("articles_increased"):
            article_changes = x.get("article_changes", [])
            total_new_pmids = sum(c.get("delta_pmid", 0) for c in article_changes)
            base_line += f" [PMIDs +{total_new_pmids} in {len(article_changes)} pair(s)]"
        lines.append(base_line)


    if ts:
        lines.append(f"\nTimestamp: {ts}")
    body = "\n".join(lines)

    try:
        send_email(subject, body)
        print(f"[EmailWorker] Sent daily summary email. any_changes={any_changes}")
    except Exception as e:
        print(f"[EmailWorker] Email send failed: {e}")


def main():
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="kge-email-worker"
    )
    if MQTT_USER or MQTT_PASS:
        client.username_pw_set(MQTT_USER, MQTT_PASS)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    client.loop_forever()

if __name__ == "__main__":
    main()
