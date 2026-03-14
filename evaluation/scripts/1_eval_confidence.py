#!/usr/bin/env python3
# stage1_confidence_from_bracketed_raw.py

import argparse
import csv
import pandas as pd
import numpy as np
from scipy.stats import skew

EXCLUDE = {"Drug", "Disease"}  # only these are non-model columns

def softmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    x = x - np.max(x)
    ex = np.exp(x)
    s = ex.sum()
    return ex / s if s > 0 else np.full_like(x, 1.0 / len(x))

def info_measures(scores: np.ndarray):
    p = softmax(scores)
    if p.size == 0:
        return 0.0, 0.0
    entropy = float(-(p * np.log(p)).sum())
    gini = float(1.0 - (p ** 2).sum())
    return entropy, gini

def parse_bracketed_series(col: pd.Series) -> pd.Series:
    """
    Parse strings like '[-4.03444]' or '[2.8404288]' to floats.
    (If you ever have comma decimals inside the brackets, they’ll be handled too.)
    """
    s = col.astype(str).str.strip()
    s = s.str.strip("[]() ")
    s = s.str.replace(",", ".", regex=False)
    s = s.replace({"": np.nan})
    return pd.to_numeric(s, errors="coerce")

def main(in_csv: str, out_csv: str):
    # Read as strings; we’ll parse model columns explicitly
    df = pd.read_csv(in_csv, dtype=str, na_filter=False, quoting=csv.QUOTE_MINIMAL)

    # Model columns = all columns except Drug/Disease
    model_cols = [c for c in df.columns if c not in EXCLUDE]
    if not model_cols:
        raise SystemExit("No model columns found (expect columns beyond Drug and Disease).")

    rows = []
    for col in model_cols:
        s = parse_bracketed_series(df[col]).dropna()
        n = int(len(s))
        if n == 0:
            continue

        mean_raw = float(s.mean())
        std_raw  = float(s.std(ddof=1)) if n > 1 else 0.0
        comp     = mean_raw - 0.5 * std_raw
        skw      = float(skew(s, bias=False)) if n > 2 else 0.0
        ent, gin = info_measures(s.values)

        rows.append({
            "Model": col,
            "Mean": mean_raw,
            "Std": std_raw,
            "Composite": comp,
            "Skew": skw,
            "Entropy": ent,
            "Gini": gin,
            "N": n,
        })

    if not rows:
        raise SystemExit("No usable model columns after parsing raw bracketed scores.")

    res = (pd.DataFrame(rows)
           .sort_values(["Composite", "Gini"], ascending=[False, False])
           .reset_index(drop=True))
    res.to_csv(out_csv, index=False)
    print(f"[Stage1] Wrote {out_csv} with {len(res)} models.")
    print("Top 10 by Composite:")
    print(res.loc[:9, ["Model","Composite","Mean","Std","Gini","Entropy","Skew","N"]].to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rank models using raw bracketed scores (mean - 0.5*std, +info measures).")
    ap.add_argument("in_csv", help="Merged CSV with columns: Drug,Disease,<model1>,<model2>,...")
    ap.add_argument("-o", "--out_csv", default="Stage1_confidence.csv", help="Output CSV path")
    args = ap.parse_args()
    main(args.in_csv, args.out_csv)
