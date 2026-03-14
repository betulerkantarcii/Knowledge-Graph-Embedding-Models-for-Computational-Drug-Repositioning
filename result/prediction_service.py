

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KGE cache + MQTT + daily fresh + REST API
Updated: Nov 4, 2025
"""

import os
import re
import json
import time
from pathlib import Path
from datetime import datetime

import pandas as pd
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from Bio import Entrez, Medline

# MQTT & Scheduler
import paho.mqtt.client as mqtt
from apscheduler.schedulers.background import BackgroundScheduler
from datetime import datetime
import pytz


# =========================
# 0) CONFIG
# =========================
MODEL_PATH = '/Users/betulerkantarci/AWS_thesis/Evaluation/my_deployed_model/'
LABELS = ['PLAUSIBLE', 'IMPLAUSIBLE']
id_to_label = {0: 'PLAUSIBLE', 1: 'IMPLAUSIBLE'}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

KGE_RESULTS_DIR = '/Users/betulerkantarci/AWS_thesis/Evaluation/KGE_results/'
KGE_SCORE_THRESHOLD = 0
KGE_SCORE_COLUMN = 'Z Score'  # CSV column name (comma decimal in file)

# PubMed / Entrez
ENTREZ_EMAIL = "betulerkantarci@gmail.com"
Entrez.email = ENTREZ_EMAIL
SLEEP_BETWEEN_CALLS = 0.34
RETMAX_PER_QUERY = 10  # fetch up to 10 PMIDs/abstracts per pair

# Disk cache
CACHE_FILE = Path(__file__).with_name('kge_cache.json')

# MQTT config
MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USER = os.getenv("MQTT_USER", "")
MQTT_PASS = os.getenv("MQTT_PASS", "")
MQTT_BASE_TOPIC = os.getenv("MQTT_BASE_TOPIC", "kge")  # e.g., kge/refresh/status

# Scheduler config
#SCHED_TZ = pytz.timezone(os.getenv("SCHED_TIMEZONE", "Europe/Istanbul"))
#REFRESH_EVERY_SECONDS = int(os.getenv("REFRESH_EVERY_SECONDS", "60"))  # minute by default
# List your 10 models exactly as in the <select> values:
MODELS_TO_REFRESH = [
    "KGE1: custom-TransF_f50_e50",
    "KGE2: custom-ProjE_f75_e200",
    "KGE3: custom-TransR_f50_e50",
    "KGE4: custom-TransR_f75_e50",
    "KGE5: custom-TransR_f100_e100",
    "KGE6: custom-TransR_f50_e100",
    "KGE7: custom-ProjE_f50_e200",
    "KGE8: custom-TransR_f100_e50",
    "KGE9: basic-TransD_f50_e100",
    "KGE10: basic-TransD_f75_e100"
]

# you can set these from env or hardcode defaults
REFRESH_HOUR = int(os.getenv("REFRESH_HOUR", "15"))      # e.g. 03:00
REFRESH_MINUTE = int(os.getenv("REFRESH_MINUTE", "52"))
SCHED_TZ = os.getenv("SCHED_TIMEZONE", "Europe/Istanbul")

LAST_COUNTS = {}
CYCLE_BUFFER = []
CYCLE_SIZE = len(MODELS_TO_REFRESH)


# Globals
model = None
tokenizer = None
cache = {}         # in-memory cache (kge_cache.json)
mqtt_client = None
scheduler = None
rr_index = 0       # round-robin state


# =========================
# 1) UTILS
# =========================
def truncate_float(value, decimals=2):
    """Truncate (no rounding) to fixed decimals."""
    try:
        n = float(value)
    except Exception:
        return 0.0
    sign = -1 if n < 0 else 1
    n = abs(n)
    factor = 10 ** decimals
    t = int(n * factor) / factor
    return sign * t

def load_cache():
    global cache
    if CACHE_FILE.exists():
        try:
            cache = json.loads(CACHE_FILE.read_text(encoding='utf-8'))
        except Exception as e:
            print(f"Failed to read cache: {e}")
            cache = {}
    else:
        cache = {}
    cache.setdefault("models", {})
    print(f"[CACHE] Loaded models: {list(cache['models'].keys())}")
    
def init_last_counts_from_cache():
    global LAST_COUNTS
    LAST_COUNTS = {}
    for m in MODELS_TO_REFRESH:
        cached = cache_get_model_results(m)
        cnt = sum(1 for p in (cached or {}).get("pairs", []) if (p.get("pmid_count", 0) or 0) > 0)
        LAST_COUNTS[m] = cnt
    print("[INIT] Loaded last counts:", LAST_COUNTS)

def save_cache():
    tmp = CACHE_FILE.with_suffix('.json.tmp')
    try:
        tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(CACHE_FILE)
    except Exception as e:
        print(f"Failed to save cache: {e}")

def cache_has_model(model_name: str) -> bool:
    return model_name in cache.get("models", {})

def cache_get_model_results(model_name: str):
    return cache["models"].get(model_name, None)

def cache_put_model_results(model_name: str, results: dict):
    cache["models"][model_name] = results
    save_cache()

def cache_find_pair(model_name: str, drug: str, disease: str):
    m = cache_get_model_results(model_name)
    if not m:
        return None
    for itm in m.get("pairs", []):
        if itm.get("drug") == drug and itm.get("disease") == disease:
            return itm
    return None

def cache_upsert_pair_details(model_name: str, drug: str, disease: str, details: dict):
    m = cache_get_model_results(model_name)
    if not m:
        cache_put_model_results(model_name, {
            "timestamp": int(time.time()),
            "total_pairs": 0,
            "pairs": []
        })
        m = cache_get_model_results(model_name)

    found = None
    for itm in m["pairs"]:
        if itm.get("drug") == drug and itm.get("disease") == disease:
            found = itm
            break
    if found is None:
        found = {"drug": drug, "disease": disease, "kge_score": 0.0,
                 "label": "IMPLAUSIBLE", "confidence": 0.0, "pmid_count": 0}
        m["pairs"].append(found)

    found["details"] = details
    m["timestamp"] = int(time.time())
    save_cache()

def pub_topic(sub):
    return f"{MQTT_BASE_TOPIC}/{sub}"


# =========================
# 2) NLP / CLASSIFIERS
# =========================
def apply_entity_highlighting(sentence, subject, obj):
    subject = str(subject)
    obj = str(obj)
    subject_marked = f'[DRUG_START] {subject} [DRUG_END]'
    object_marked = f'[DISEASE_START] {obj} [DISEASE_END]'
    sentence = re.sub(re.escape(subject), subject_marked, sentence, count=1, flags=re.IGNORECASE)
    if re.search(re.escape(obj), sentence, flags=re.IGNORECASE):
        sentence = re.sub(re.escape(obj), object_marked, sentence, count=1, flags=re.IGNORECASE)
    return ' '.join(sentence.split())

def classify_new_sentence(sentence, subject_name, object_name):
    global model, tokenizer, DEVICE, id_to_label
    if model is None or tokenizer is None:
        raise RuntimeError("Model or Tokenizer not loaded.")

    marked_sentence = apply_entity_highlighting(sentence, subject_name, object_name)
    tokenized_input = tokenizer(
        marked_sentence, truncation=True, max_length=128, padding='max_length', return_tensors="pt"
    )

    model.eval()
    with torch.no_grad():
        input_ids = tokenized_input['input_ids'].to(DEVICE)
        attention_mask = tokenized_input['attention_mask'].to(DEVICE)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

    probabilities = torch.softmax(logits, dim=1)
    predicted_id = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0, predicted_id].item()
    predicted_label = id_to_label[predicted_id]  # 'PLAUSIBLE' or 'NON_PLAUSIBLE'

    return predicted_label, confidence, marked_sentence


# =========================
# 3) DATA IO
# =========================
def medline_details_single(pmids: list[str]) -> list[dict]:
    out: list[dict] = []
    if not pmids:
        return out
    try:
        wanted = pmids[:RETMAX_PER_QUERY]
        with Entrez.efetch(db="pubmed", id=",".join(wanted), rettype="medline", retmode="text") as h:
            records = list(Medline.parse(h))
        for rec in records:
            pmid = str(rec.get("PMID", "")).strip()
            if not pmid:
                continue
            out.append({
                "PMID": pmid,
                "Abstract": rec.get("AB", ""),
                "Title": rec.get("TI", ""),
            })
            if len(out) >= RETMAX_PER_QUERY:
                break
    except Exception as e:
        print(f"Error fetching Medline details for PMIDs {pmids}: {e}")
        return []
    return out

def get_high_score_pairs(model_file_name: str) -> pd.DataFrame:
    """
    Returns DataFrame with columns: SUBJECT_NAME, OBJECT_NAME, KGE_SCORE
    """
    model_name = model_file_name.split(": ")[1].strip() if ": " in model_file_name else model_file_name.strip()
    file_path = Path(KGE_RESULTS_DIR) / f"{model_name}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"KGE score file not found: {file_path}")

    # CSV uses ';' and comma-decimal values
    df = pd.read_csv(file_path)
    required_cols = ["SUBJECT_NAME", "OBJECT_NAME", KGE_SCORE_COLUMN]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"KGE file {model_name}.csv missing columns: {required_cols}. Found: {list(df.columns)}")

    df['KGE_SCORE_FLOAT'] = pd.to_numeric(df[KGE_SCORE_COLUMN].astype(str).str.replace(',', '.'), errors='coerce')
    df.dropna(subset=['KGE_SCORE_FLOAT'], inplace=True)

    df_filtered = df[df['KGE_SCORE_FLOAT'] > KGE_SCORE_THRESHOLD].copy()
    df_filtered.rename(columns={'KGE_SCORE_FLOAT': 'KGE_SCORE'}, inplace=True)
    return df_filtered[['SUBJECT_NAME', 'OBJECT_NAME', 'KGE_SCORE']]



# =========================
# 4) MQTT + SCHEDULER
# =========================
def mqtt_connect():
    global mqtt_client
    # Use modern callback API (VERSION2)
    mqtt_client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"kge-backend-{int(time.time())}"
    )
    if MQTT_USER or MQTT_PASS:
        mqtt_client.username_pw_set(MQTT_USER, MQTT_PASS)
    mqtt_client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    mqtt_client.loop_start()
    print(f"[MQTT] Connected to {MQTT_HOST}:{MQTT_PORT}")

def mqtt_publish(subtopic: str, payload: dict, retain=False):
    if not mqtt_client:
        return
    topic = pub_topic(subtopic)
    try:
        mqtt_client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=1, retain=retain)
    except Exception as e:
        print(f"[MQTT] Publish error on {topic}: {e}")


def daily_refresh_all_models():
    """Run full daily cycle for all models, one after another."""
    global LAST_COUNTS, CYCLE_BUFFER
    print(f"[DailyJob] Starting full refresh cycle at {datetime.now()}")
    CYCLE_BUFFER = []

    # Each call will push a summary dict into CYCLE_BUFFER
    for model_name in MODELS_TO_REFRESH:
        refresh_one_model(model_name)

    # "changed" now means: either new pairs OR new PMIDs
    changed = [x for x in CYCLE_BUFFER if x.get("increased")]
    any_changes = len(changed) > 0

    mqtt_publish("refresh/summary", {
        "event": "daily_job_finished",
        "ts": int(time.time()),
        "any_changes": any_changes,
        "changed": changed,
        "all": CYCLE_BUFFER
    })

    print(f"[DailyJob] Completed daily refresh. any_changes={any_changes}")


    
def refresh_one_model(model_name: str):
    """
    Refresh logic; builds pairs_payload and writes cache.
    Also records delta vs LAST_COUNTS and appends to CYCLE_BUFFER.
    """
    try:
        old_count = LAST_COUNTS.get(model_name, 0)

        high_score_df = get_high_score_pairs(model_name)
        total_pairs = len(high_score_df)
        pairs_payload = []
        # --- NEW: load previous pmid_count per (drug, disease) from cache ---
        prev_model = cache_get_model_results(model_name) or {}
        prev_pairs = prev_model.get("pairs", [])
        prev_pmid_by_pair = {
            (p.get("drug"), p.get("disease")): p.get("pmid_count", 0) or 0
            for p in prev_pairs
        }

        if not high_score_df.empty:
            for _, row in high_score_df.iterrows():
                drug_name = row['SUBJECT_NAME']
                disease_name = row['OBJECT_NAME']
                kge_score = float(row['KGE_SCORE'])

                det = classify_abstracts_for_pair(drug_name, disease_name)

                if (det["pmid_count"] or 0) == 0:
                    continue

                p = det["votes"]["PLAUSIBLE"]
                n = det["votes"]["IMPLAUSIBLE"]
                if det["classified_count"] == 0:
                    final_label = "IMPLAUSIBLE"
                    conf = 0.0
                else:
                    if p > n:
                        final_label = "PLAUSIBLE"; maj = p
                    elif n > p:
                        final_label = "IMPLAUSIBLE"; maj = n
                    else:
                        final_label = "IMPLAUSIBLE"; maj = p
                    conf = truncate_float(maj / det["classified_count"], 2)

                pairs_payload.append({
                    "drug": drug_name,
                    "disease": disease_name,
                    "kge_score": truncate_float(kge_score, 2),
                    "label": final_label,
                    "confidence": conf,
                    "pmid_count": det["pmid_count"],
                    "details": {
                        "pmid_count": det["pmid_count"],
                        "classified_count": det["classified_count"],
                        "votes": det["votes"],
                        "final_label": final_label,
                        "vote_confidence": conf,
                        "items": det["items"]
                    }
                })
                
        # --- NEW: detect new PMIDs per pair compared to previous cache ---
        articles_increased = False
        article_changes = []
        for p in pairs_payload:
            key = (p["drug"], p["disease"])
            old_pmid = prev_pmid_by_pair.get(key, 0)
            new_pmid = p.get("pmid_count", 0) or 0
            if new_pmid > old_pmid:
                articles_increased = True
                article_changes.append({
                    "drug": p["drug"],
                    "disease": p["disease"],
                    "old_pmid": old_pmid,
                    "new_pmid": new_pmid,
                    "delta_pmid": new_pmid - old_pmid,
                })
        # ------------------------------------------------------------------

        cache_put_model_results(model_name, {
            "timestamp": int(time.time()),
            "total_pairs": total_pairs,
            "pairs": pairs_payload
        })

        new_count = len(pairs_payload)  # results with publications (already filtered)
        increased = new_count > old_count
        delta = new_count - old_count
        
        # --- UPDATED: distinguish pair increase vs article increase ---
        pairs_increased = new_count > old_count
        increased = pairs_increased or articles_increased
        delta = new_count - old_count
        # ---------------------------------------------------------------

        # update memory for this model
        LAST_COUNTS[model_name] = new_count

        # append to current cycle buffer
        CYCLE_BUFFER.append({
            "model_name": model_name,
            "old": old_count,
            "new": new_count,
            "delta": delta,
            "increased": increased,              # now also true if only new PMIDs
            "pairs_increased": pairs_increased,  # NEW
            "articles_increased": articles_increased,  # NEW
            "article_changes": article_changes,  # NEW: list of per-pair deltas
        })

        # still publish per-model info (optional)
        mqtt_publish(
            "refresh/status",
            {
                "event": "model_refreshed",
                "model_name": model_name,
                "total_pairs_scanned": total_pairs,
                "results_with_publications": new_count,
                "delta": delta,
                "increased": increased,
                "ts": int(time.time())
            }
        )
        return True, total_pairs, new_count
    except Exception as e:
        mqtt_publish(
            "refresh/status",
            {
                "event": "model_refresh_error",
                "model_name": model_name,
                "error": str(e),
                "ts": int(time.time())
            }
        )
        return False, 0, 0


def classify_abstracts_for_pair(drug_name: str, disease_name: str):
    """Fetch up to RETMAX_PER_QUERY abstracts and classify each."""
    votes = {"PLAUSIBLE": 0, "IMPLAUSIBLE": 0}
    items = []

    query = f"({drug_name}[ab]) AND ({disease_name}[ab])"
    with Entrez.esearch(db="pubmed", term=query, retmax=RETMAX_PER_QUERY) as h:
        rec = Entrez.read(h)
    pmids = [str(x) for x in rec.get("IdList", [])]
    time.sleep(SLEEP_BETWEEN_CALLS)

    if not pmids:
        return {"pmid_count": 0, "classified_count": 0, "items": [], "votes": votes}

    details = medline_details_single(pmids)
    time.sleep(SLEEP_BETWEEN_CALLS)

    classified = 0
    for det in details:
        pmid = det.get("PMID", "")
        title = det.get("Title", "") or ""
        abstract = (det.get("Abstract") or "").strip()
        if len(abstract) <= 10:
            continue
        try:
            pred_label, pred_conf, _ = classify_new_sentence(abstract, drug_name, disease_name)
            ui_label = "PLAUSIBLE" if pred_label == "PLAUSIBLE" else "IMPLAUSIBLE"
            votes[ui_label] += 1
            classified += 1
            items.append({
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "label": ui_label,
                "confidence": truncate_float(float(pred_conf), 2)
            })
        except Exception as e:
            print(f"Classification error for PMID {pmid}: {e}")

    return {
        "pmid_count": len(pmids),
        "classified_count": classified,
        "items": items,
        "votes": votes
    }


def start_scheduler():
    scheduler = BackgroundScheduler(timezone=pytz.timezone(SCHED_TZ))
    scheduler.add_job(
        daily_refresh_all_models,
        trigger="cron",
        hour=REFRESH_HOUR,
        minute=REFRESH_MINUTE,
        id="daily_refresh",
        misfire_grace_time=1800,  # tolerate 30min delay
        coalesce=True
    )
    scheduler.start()
    print(f"[Scheduler] Daily refresh set for {REFRESH_HOUR:02d}:{REFRESH_MINUTE:02d} {SCHED_TZ}")




# =========================
# 5) FLASK APP
# =========================
app = Flask(__name__)
CORS(app)

def load_artifacts():
    global model, tokenizer, DEVICE
    print(f"Loading model from {MODEL_PATH}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH,
            num_labels=len(LABELS),
            id2label=id_to_label,
            label2id={v: k for k, v in id_to_label.items()}
        )
        model.to(DEVICE)
        print(f"Model & tokenizer ready on: {DEVICE}")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None
        tokenizer = None


@app.route('/predict', methods=['POST'])
def predict():
    if model is None or tokenizer is None:
        return jsonify({"error": "Model not ready. Check logs."}), 503
    try:
        data = request.get_json(force=True)
        for f in ['sentence', 'subject_name', 'object_name']:
            if f not in data:
                return jsonify({"error": f"Missing field: {f}"}), 400
        label, confidence, marked = classify_new_sentence(
            data['sentence'], data['subject_name'], data['object_name']
        )
        ui_label = 'PLAUSIBLE' if label == 'PLAUSIBLE' else 'IMPLAUSIBLE'
        return jsonify({
            "status": "success",
            "prediction": {
                "label": ui_label,
                "confidence": truncate_float(confidence, 2),
                "subject": data['subject_name'],
                "object": data['object_name']
            },
            "debug": {"marked_sentence": marked}
        })
    except Exception as e:
        print(f"/predict error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/kge_load_cached', methods=['POST'])
def kge_load_cached():
    """Return cached results for model_name (only pmid_count > 0)."""
    try:
        data = request.get_json(force=True)
        model_name = data.get('model_name', '').strip()
        if not model_name:
            return jsonify({"error": "Model name not provided."}), 400

        if not cache_has_model(model_name):
            return jsonify({
                "status": "success",
                "model_name": model_name,
                "total_pairs": 0,
                "classified_results": []
            })

        mres = cache_get_model_results(model_name)
        filtered_pairs = [p for p in mres.get("pairs", []) if (p.get("pmid_count", 0) or 0) > 0]
        return jsonify({
            "status": "success",
            "model_name": model_name,
            "total_pairs": mres.get("total_pairs", 0),
            "classified_results": filtered_pairs
        })
    except Exception as e:
        print(f"/kge_load_cached error: {e}")
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500


@app.route('/kge_refresh', methods=['POST'])
def kge_refresh():
    """Manual refresh via HTTP for a single model; publishes MQTT."""
    if model is None or tokenizer is None:
        return jsonify({"error": "Transformer Model not ready for classification."}), 503
    try:
        data = request.get_json(force=True)
        model_name = data.get('model_name', '').strip()
        if not model_name:
            return jsonify({"error": "Model name not provided."}), 400

        ok, total_pairs, kept = refresh_one_model(model_name)
        mres = cache_get_model_results(model_name) or {"pairs": []}

        return jsonify({
            "status": "success" if ok else "error",
            "model_name": model_name,
            "total_pairs": total_pairs,
            "classified_results": mres.get("pairs", [])
        })
    except Exception as e:
        print(f"/kge_refresh error: {e}")
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500


@app.route('/kge_pair_details', methods=['POST'])
def kge_pair_details():
    """
    Return details for a single pair from cache if available; otherwise compute,
    cache them, and return.
    """
    if model is None or tokenizer is None:
        return jsonify({"error": "Transformer Model not ready for classification."}), 503
    try:
        data = request.get_json(force=True)
        model_name = data.get('model_name', '').strip()
        drug = data.get('drug', '').strip()
        disease = data.get('disease', '').strip()
        if not drug or not disease:
            return jsonify({"error": "Missing 'drug' or 'disease'."}), 400

        pair = cache_find_pair(model_name, drug, disease)
        if pair and pair.get("details"):
            det = pair["details"]
            return jsonify({
                "status": "success",
                "model_name": model_name,
                "drug": drug,
                "disease": disease,
                "pmid_count": det.get("pmid_count", 0),
                "classified_count": det.get("classified_count", 0),
                "final_label": det.get("final_label", "IMPLAUSIBLE"),
                "vote_confidence": det.get("vote_confidence", 0.0),
                "votes": det.get("votes", {"PLAUSIBLE":0, "IMPLAUSIBLE":0}),
                "items": det.get("items", [])
            })

        det = classify_abstracts_for_pair(drug, disease)
        if det["classified_count"] == 0:
            final_label = "IMPLAUSIBLE"
            conf = 0.0
        else:
            p = det["votes"]["PLAUSIBLE"]
            n = det["votes"]["IMPLAUSIBLE"]
            if p > n:
                final_label = "PLAUSIBLE"; maj = p
            elif n > p:
                final_label = "IMPLAUSIBLE"; maj = n
            else:
                final_label = "IMPLAUSIBLE"; maj = p
            conf = truncate_float(maj / det["classified_count"], 2)

        details_payload = {
            "pmid_count": det["pmid_count"],
            "classified_count": det["classified_count"],
            "votes": det["votes"],
            "final_label": final_label,
            "vote_confidence": conf,
            "items": det["items"]
        }
        cache_upsert_pair_details(model_name, drug, disease, details_payload)

        return jsonify({
            "status": "success",
            "model_name": model_name,
            "drug": drug,
            "disease": disease,
            "pmid_count": det["pmid_count"],
            "classified_count": det["classified_count"],
            "final_label": final_label,
            "vote_confidence": conf,
            "votes": det["votes"],
            "items": det["items"]
        })

    except Exception as e:
        print(f"/kge_pair_details error: {e}")
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500


# =========================
# 6) MAIN
# =========================
if __name__ == '__main__':
    load_cache()
    init_last_counts_from_cache()
    load_artifacts()
    mqtt_connect()
    start_scheduler()
    port = 8080
    print(f"Flask app on http://127.0.0.1:{port}/")
    # Important: avoid double-scheduling
    app.run(host='0.0.0.0', port=port, use_reloader=False)
