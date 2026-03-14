#!/usr/bin/env python3
# augment_stage1_with_aucpr_macro_z.py
#
# Merge Stage-1 metrics (Skew, Entropy, Gini) with AUC_PR_macro,
# z-score each metric across models, apply weights, and rank.
# Output headers include metric weights, e.g. Entropy(-0.05), Gini(+0.10), AUC_PR_macro(+0.30).

import argparse
import pandas as pd
import numpy as np

# Stage-1 metrics to keep (Mean/Std/Composite removed)
WANTED_S1 = ["Skew", "Entropy", "Gini"]
# Only this metric from the AUC-PR ranking file
WANTED_PR = ["AUC_PR_macro"]

# Weights (sign = desired direction; z-scored values are unitless)
WEIGHTS = {
    "Skew":         +0.10,
    "Entropy":      -0.10,
    "Gini":         +0.20,
    "AUC_PR_macro": +0.30,
}

def base_model_name(s: str) -> str:
    if not isinstance(s, str):
        return s
    return s[:-6] if s.endswith("__norm") else s

def choose_id_column(df: pd.DataFrame) -> str:
    if "Model" in df.columns:
        return "Model"
    if "ModelSpec" in df.columns:
        return "ModelSpec"
    raise SystemExit("Each input must include either 'Model' or 'ModelSpec'.")

def zscore(series: pd.Series) -> pd.Series:
    """Standardize to mean 0, std 1 across models. If std==0 or invalid -> 0."""
    s = pd.to_numeric(series, errors="coerce")
    mu = s.mean(skipna=True)
    sd = s.std(ddof=0, skipna=True)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(s), dtype=float), index=s.index)
    return (s - mu) / sd

def compute_weighted_score(df: pd.DataFrame) -> pd.Series:
    """
    Z-score each metric across the merged cohort, then apply WEIGHTS.
    Negative weights penalize higher z; positive weights reward higher z.
    """
    score = pd.Series(0.0, index=df.index, dtype=float)
    for col, w in WEIGHTS.items():
        if col not in df.columns:
            continue
        z = zscore(df[col])
        score = score.add(w * z.fillna(0.0), fill_value=0.0)
    return score

def make_weighted_headers(cols: list[str]) -> dict[str, str]:
    rename = {}
    for c in cols:
        if c in WEIGHTS:
            w = WEIGHTS[c]
            rename[c] = f"{c}({w:+.2f})"
    return rename

def main(stage1_csv, aucpr_csv, out_csv):
    # Read inputs
    s1_full = pd.read_csv(stage1_csv)
    pr_full = pd.read_csv(aucpr_csv)

    # Identify IDs and build keys
    id_s1 = choose_id_column(s1_full)
    id_pr = choose_id_column(pr_full)

    s1 = s1_full.copy()
    pr = pr_full.copy()
    s1["Key"] = s1[id_s1].map(base_model_name)
    pr["Key"] = pr[id_pr].map(base_model_name)

    # Keep only needed columns
    s1_keep = ["Key"] + [c for c in WANTED_S1 if c in s1.columns]
    pr_keep = ["Key"] + [c for c in WANTED_PR if c in pr.columns]
    s1 = s1[s1_keep].copy()
    pr = pr[pr_keep].copy()

    # Validate AUC_PR_macro exists
    if not set(WANTED_PR).issubset(pr.columns):
        missing = [c for c in WANTED_PR if c not in pr.columns]
        raise SystemExit(f"{aucpr_csv}: missing required columns: {missing}")

    # Merge (outer keeps everything)
    merged = s1.merge(pr, on="Key", how="outer")

    # Prefer PR names if present, otherwise Stage-1 names, else the Key
    name_map = {}
    s1_tmp = s1_full[[id_s1]].copy()
    s1_tmp["Key"] = s1_full[id_s1].map(base_model_name)
    for _, row in s1_tmp.drop_duplicates(subset=["Key"]).iterrows():
        if pd.notna(row[id_s1]):
            name_map.setdefault(row["Key"], row[id_s1])
    pr_tmp = pr_full[[id_pr]].copy()
    pr_tmp["Key"] = pr_full[id_pr].map(base_model_name)
    for _, row in pr_tmp.drop_duplicates(subset=["Key"]).iterrows():
        if pd.notna(row[id_pr]):
            name_map[row["Key"]] = row[id_pr]  # override with PR name if present
    merged["Model"] = merged["Key"].map(lambda k: name_map.get(k, k))

    # Ensure numeric dtypes for kept metrics
    for col in (WANTED_S1 + WANTED_PR):
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")

    # Compute z-scored weighted score and sort
    merged["WeightedScore"] = compute_weighted_score(merged)
    merged = merged.sort_values("WeightedScore", ascending=False, kind="mergesort").reset_index(drop=True)

    # Final columns (ordered)
    metric_cols = [c for c in WANTED_S1 if c in merged.columns]
    out_cols = ["Model"] + metric_cols + ["AUC_PR_macro", "WeightedScore"]

    # Rename headers to include weights
    rename_map = make_weighted_headers(out_cols)
    out_df = merged[out_cols].rename(columns=rename_map)

    # Write
    out_df.to_csv(out_csv, index=False)
    print(f"[Augment-Z] Wrote {out_csv} with shape={out_df.shape}")
    print(out_df.head(10).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Merge Stage-1 (Skew/Entropy/Gini) with AUC_PR_macro, z-score across models, and rank by weighted score."
    )
    ap.add_argument("--stage1", required=True,
                    help="CSV with Stage-1 metrics (Model/ModelSpec + Skew, Entropy, Gini)")
    ap.add_argument("--aucpr", required=True,
                    help="CSV with AUC_PR_macro (Model/ModelSpec present)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    args = ap.parse_args()
    main(args.stage1, args.aucpr, args.out)
