#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse, csv, re
from pathlib import Path
import pandas as pd

SCORE_COL = "Z Score"
KNOWN_MODELS = {"transe","transd","transr","transh","transf","rescal","proje"}  # lowercased

def infer_model_meta(path: Path) -> str:
    tier = None; model = None; freq = None; emb = None
    for seg in path.parts:
        low = seg.lower()
        if low in {"basic","custom"} and tier is None:
            tier = seg
        if low in KNOWN_MODELS and model is None:
            model = seg
        if low.startswith("frequency") and freq is None:
            n = re.sub(r"[^0-9]", "", seg);  freq = n or freq
        if low.startswith("embedding") and emb is None:
            n = re.sub(r"[^0-9]", "", seg);  emb = n or emb
    if model is None:
        model = path.parent.name  # fallback
    return f"{(tier+'-') if tier else ''}{model}_f{(freq or 'NA')}_e{(emb or 'NA')}"

def robust_read_csv(p: Path) -> pd.DataFrame:
    attempts = [
        {"sep": None, "engine": "python"},   # sniff
        {"sep": ";",  "engine": "python"},
        {"sep": "\t", "engine": "python"},
        {"sep": ",",  "engine": "python"},
    ]
    encodings = ["utf-8", "utf-8-sig", "latin-1"]
    last_err = None
    for enc in encodings:
        for opt in attempts:
            try:
                df = pd.read_csv(
                    p,
                    dtype=str, na_filter=False,
                    encoding=enc, encoding_errors="replace",
                    on_bad_lines="skip", quoting=csv.QUOTE_MINIMAL,
                    **opt
                )
                df.columns = [str(c).strip() for c in df.columns]
                return df
            except Exception as e:
                last_err = e
                continue
    raise last_err if last_err else RuntimeError(f"Could not read {p}")

def collect_scores(root, pattern="*result_zranked.csv"):
    root = Path(root)
    paths = list(root.rglob(pattern))
    if not paths:
        raise SystemExit(f"No files matched pattern '{pattern}' under {root}")

    rows = []
    for p in paths:
        try:
            df = robust_read_csv(p)
        except Exception:
            continue

        # Strict: must have exact "Normalized Score" (any case accepted)
        score_col = SCORE_COL if SCORE_COL in df.columns else next(
            (c for c in df.columns if c.strip().lower() == SCORE_COL.lower()), None
        )
        if score_col is None:
            continue

        # Entity columns
        if {"SUBJECT_NAME","OBJECT_NAME"}.issubset(df.columns):
            drug_col, dis_col = "SUBJECT_NAME", "OBJECT_NAME"
        elif {"Drug","Disease"}.issubset(df.columns):
            drug_col, dis_col = "Drug", "Disease"
        else:
            continue

        label = infer_model_meta(p)
        out = df[[drug_col, dis_col, score_col]].copy()
        out.columns = ["Drug", "Disease", label]   # keep values EXACTLY as-is
        rows.append(out)

    if not rows:
        raise SystemExit("No usable CSVs with entities and 'Normalized Score' were found.")

    merged = rows[0]
    for nxt in rows[1:]:
        merged = merged.merge(nxt, on=["Drug","Disease"], how="outer")

    base = ["Drug","Disease"]
    score_cols = sorted([c for c in merged.columns if c not in base])
    return merged[base + score_cols]

def main():
    ap = argparse.ArgumentParser(description="Integrate Normalized Score columns, preserving comma decimals verbatim.")
    ap.add_argument("--root", required=True, help="Root directory to scan")
    ap.add_argument("--out", required=True, help="Output merged CSV path")
    ap.add_argument("--pattern", default="*result_zranked.csv", help="Glob (default: *result_zranked.csv)")
    args = ap.parse_args()

    merged = collect_scores(args.root, pattern=args.pattern)
    # Write standard comma-separated CSV; fields with commas are quoted automatically (values unchanged)
    merged.to_csv(args.out, index=False)
    print(f"[Consolidate] Wrote {args.out} with shape={merged.shape}")

if __name__ == "__main__":
    main()




