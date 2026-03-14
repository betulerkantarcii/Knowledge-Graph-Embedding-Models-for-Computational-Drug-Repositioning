#!/usr/bin/env python3
# combine_then_normalize_then_label.py
# Combine pos/neg per model -> (optional) normalize Model Score to [-1,1] -> add label -> sort by Model Score DESC -> write per-model CSVs.
"""
import argparse
import csv
import re
from pathlib import Path
import numpy as np
import pandas as pd

# exact columns to preserve (order)
KEEP_COLS = [
    "Model Score", 
    "SUBJECT_CUI", "SUBJECT_NAME",
    "OBJECT_CUI", "OBJECT_NAME",
]

def infer_model_spec(p: Path) -> str:
    tier = None; model = None; freq = None; emb = None
    parts = list(p.parts)
    for i, seg in enumerate(parts):
        low = seg.lower()
        if low in {"basic","custom"} and tier is None:
            tier = seg
            if i + 1 < len(parts):
                model = parts[i+1]
        if low.startswith("frequency") and freq is None:
            n = re.sub(r"[^0-9]", "", seg);  freq = n or freq
        if low.startswith("embedding") and emb is None:
            n = re.sub(r"[^0-9]", "", seg);  emb = n or emb
    if model is None:
        model = p.parent.name
    return f"{(tier+'-') if tier else ''}{model}_f{(freq or 'NA')}_e{(emb or 'NA')}"

def robust_read_csv(path: Path) -> pd.DataFrame:
    attempts = [
        {"sep": None, "engine": "python"},
        {"sep": ";",  "engine": "python"},
        {"sep": "\t", "engine": "python"},
        {"sep": ",",  "engine": "python"},
    ]
    encs = ["utf-8","utf-8-sig","latin-1"]
    last_err = None
    for enc in encs:
        for opt in attempts:
            try:
                df = pd.read_csv(
                    path, dtype=str, na_filter=False,
                    encoding=enc, encoding_errors="replace",
                    on_bad_lines="skip", quoting=csv.QUOTE_MINIMAL, **opt
                )
                df.columns = [str(c).strip() for c in df.columns]
                return df
            except Exception as e:
                last_err = e
    raise last_err if last_err else RuntimeError(f"Could not read {path}")

def pick_cols(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    miss = [c for c in KEEP_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"{path} missing columns: {miss}")
    return df[KEEP_COLS].copy()

def parse_model_score(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.strip("[]() ").str.replace(",", ".", regex=False)
    s = s.replace({"": np.nan})
    return pd.to_numeric(s, errors="coerce")

def load_tag(root: Path, pattern: str, source: str) -> pd.DataFrame:
    paths = sorted(root.rglob(pattern))
    if not paths:
        raise SystemExit(f"No files matched '{pattern}' under {root}")
    rows = []
    for p in paths:
        try:
            df = robust_read_csv(p)
            sub = pick_cols(df, p)
            sub.insert(0, "ModelSpec", infer_model_spec(p))
            sub["__source__"] = source  # "pos" or "neg"
            rows.append(sub)
        except Exception as e:
            print(f"[Skip] {p}: {e}")
    if not rows:
        raise SystemExit(f"No usable files after scanning {root} with pattern {pattern}")
    return pd.concat(rows, ignore_index=True)

def normalize_group(df: pd.DataFrame) -> pd.Series:
    s = parse_model_score(df["Model Score"])
    vmin, vmax = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(vmin) or pd.isna(vmax) or vmin == vmax:
        return pd.Series(np.nan, index=s.index)
    z = (s - vmin) / (vmax - vmin)          # [0,1]
    return -1.0 + 2.0 * z                   # [-1,1]

def finalize_group(grp: pd.DataFrame, add_norm: bool) -> pd.DataFrame:
    out = grp.copy()
    if add_norm:
        out["Score_norm_m11"] = normalize_group(out)
    out["label"] = np.where(out["__source__"] == "pos", 1, 0)
    score_float = parse_model_score(out["Model Score"])
    out = out.assign(_score_float=score_float).sort_values("_score_float", ascending=False).reset_index(drop=True)
    out = out.drop(columns=["__source__", "_score_float"])
    return out

def main(pos_root: str, neg_root: str, out_dir: str, no_norm: bool):
    pos_df = load_tag(Path(pos_root), "*_result_ranked.csv", source="pos")
    neg_df = load_tag(Path(neg_root), "*_negative_sample_ranked.csv", source="neg")
    combined = pd.concat([pos_df, neg_df], ignore_index=True)

    out_base = Path(out_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    manifest = []
    for model, grp in combined.groupby("ModelSpec", sort=True):
        finalized = finalize_group(grp, add_norm=(not no_norm))
        out_path = out_base / f"{model}_labeled_sorted.csv"
        finalized.to_csv(out_path, index=False)
        manifest.append({"ModelSpec": model, "rows": len(finalized), "path": str(out_path)})

    pd.DataFrame(manifest).sort_values("ModelSpec").to_csv(out_base / "manifest.csv", index=False)
    print(f"[Combine+Label+Sort] Wrote {len(manifest)} per-model files to {out_base}")
    print(f"[Manifest] {out_base/'manifest.csv'}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Combine pos/neg per model, (optional) normalize to [-1,1], add labels, and SORT by original Model Score (DESC)."
    )
    ap.add_argument("--pos-root", required=True,
                    help="Root: .../(basic|custom)/{Model}/frequencyN/embeddingM/*_result_ranked.csv")
    ap.add_argument("--neg-root", required=True,
                    help="Root: .../(basic|custom)/{Model}/frequencyN/embeddingM/*_negative_sample_ranked.csv")
    ap.add_argument("--out-dir", required=True, help="Output directory for per-model labeled & sorted CSVs")
    ap.add_argument("--no-norm", action="store_true",
                    help="Do NOT add the computed [-1,1] Score_norm_m11 column")
    args = ap.parse_args()
    main(args.pos_root, args.neg_root, args.out_dir, args.no_norm)
"""


#!/usr/bin/env python3
# combine_then_zscore_then_label.py
# Combine pos/neg per model -> (optional) z-score normalize Model Score -> add label -> sort by Model Score DESC -> write per-model CSVs.

import argparse
import csv
import re
from pathlib import Path
import numpy as np
import pandas as pd

# exact columns to preserve (order)
KEEP_COLS = [
    "Model Score",
    "SUBJECT_CUI", "SUBJECT_NAME",
    "OBJECT_CUI", "OBJECT_NAME",
]

def infer_model_spec(p: Path) -> str:
    """.../(basic|custom)/{Model}/frequencyN/embeddingM/file.csv -> {tier-}{Model}_f{N}_e{M}"""
    tier = None; model = None; freq = None; emb = None
    parts = list(p.parts)
    for i, seg in enumerate(parts):
        low = seg.lower()
        if low in {"basic","custom"} and tier is None:
            tier = seg
            if i + 1 < len(parts):
                model = parts[i+1]
        if low.startswith("frequency") and freq is None:
            n = re.sub(r"[^0-9]", "", seg);  freq = n or freq
        if low.startswith("embedding") and emb is None:
            n = re.sub(r"[^0-9]", "", seg);  emb = n or emb
    if model is None:
        model = p.parent.name
    return f"{(tier+'-') if tier else ''}{model}_f{(freq or 'NA')}_e{(emb or 'NA')}"

def robust_read_csv(path: Path) -> pd.DataFrame:
    """Read CSV as strings; sniff delimiter, keep values as-is."""
    attempts = [
        {"sep": None, "engine": "python"},
        {"sep": ";",  "engine": "python"},
        {"sep": "\t", "engine": "python"},
        {"sep": ",",  "engine": "python"},
    ]
    encs = ["utf-8","utf-8-sig","latin-1"]
    last_err = None
    for enc in encs:
        for opt in attempts:
            try:
                df = pd.read_csv(
                    path, dtype=str, na_filter=False,
                    encoding=enc, encoding_errors="replace",
                    on_bad_lines="skip", quoting=csv.QUOTE_MINIMAL, **opt
                )
                df.columns = [str(c).strip() for c in df.columns]
                return df
            except Exception as e:
                last_err = e
    raise last_err if last_err else RuntimeError(f"Could not read {path}")

def pick_cols(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    miss = [c for c in KEEP_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"{path} missing columns: {miss}")
    return df[KEEP_COLS].copy()

def parse_model_score(series: pd.Series) -> pd.Series:
    """Parse bracketed numeric strings like '[10.64]' or '[-4.03]' (comma/dot decimals) into float for sorting."""
    s = series.astype(str).str.strip().str.strip("[]() ").str.replace(",", ".", regex=False)
    s = s.replace({"": np.nan})
    return pd.to_numeric(s, errors="coerce")

# ---------- z-score normalization ----------
def zscore_group(df: pd.DataFrame) -> pd.Series:
    """
    Return per-row z-score from parsed Model Score:
      z = (x - mean) / std  (population std, ddof=0)
    If std==0 or invalid, returns zeros.
    """
    s = parse_model_score(df["Model Score"])
    mu = s.mean(skipna=True)
    sd = s.std(ddof=0, skipna=True)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(s), dtype=float), index=s.index)
    return (s - mu) / sd
# ------------------------------------------

def finalize_group(grp: pd.DataFrame, add_norm: bool) -> pd.DataFrame:
    """
    For a single model (pos+neg combined):
      - Optional Score_z from Model Score (z-score)
      - Add label from __source__
      - Sort by numeric Model Score DESC
    """
    out = grp.copy()
    if add_norm:
        out["Score_z"] = zscore_group(out)
    out["label"] = np.where(out["__source__"] == "pos", 1, 0)
    score_float = parse_model_score(out["Model Score"])
    out = out.assign(_score_float=score_float).sort_values("_score_float", ascending=False).reset_index(drop=True)
    out = out.drop(columns=["__source__", "_score_float"])
    return out

def load_tag(root: Path, pattern: str, source: str) -> pd.DataFrame:
    paths = sorted(root.rglob(pattern))
    if not paths:
        raise SystemExit(f"No files matched '{pattern}' under {root}")
    rows = []
    for p in paths:
        try:
            df = robust_read_csv(p)
            sub = pick_cols(df, p)
            sub.insert(0, "ModelSpec", infer_model_spec(p))
            sub["__source__"] = source  # "pos" or "neg"
            rows.append(sub)
        except Exception as e:
            print(f"[Skip] {p}: {e}")
    if not rows:
        raise SystemExit(f"No usable files after scanning {root} with pattern {pattern}")
    return pd.concat(rows, ignore_index=True)

def main(pos_root: str, neg_root: str, out_dir: str, no_norm: bool):
    pos_df = load_tag(Path(pos_root), "*_result_ranked.csv", source="pos")
    neg_df = load_tag(Path(neg_root), "*_negative_sample_ranked.csv", source="neg")
    combined = pd.concat([pos_df, neg_df], ignore_index=True)

    out_base = Path(out_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    manifest = []
    for model, grp in combined.groupby("ModelSpec", sort=True):
        finalized = finalize_group(grp, add_norm=(not no_norm))
        out_path = out_base / f"{model}_labeled_sorted.csv"
        finalized.to_csv(out_path, index=False)
        manifest.append({"ModelSpec": model, "rows": len(finalized), "path": str(out_path)})

    pd.DataFrame(manifest).sort_values("ModelSpec").to_csv(out_base / "manifest.csv", index=False)
    print(f"[Combine+Label+Sort] Wrote {len(manifest)} per-model files to {out_base}")
    print(f"[Manifest] {out_base/'manifest.csv'}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Combine pos/neg per model, (optional) z-score normalize, add labels, and SORT by original Model Score (DESC)."
    )
    ap.add_argument("--pos-root", required=True,
                    help="Root: .../(basic|custom)/{Model}/frequencyN/embeddingM/*_result_ranked.csv")
    ap.add_argument("--neg-root", required=True,
                    help="Root: .../(basic|custom)/{Model}/frequencyN/embeddingM/*_negative_sample_ranked.csv")
    ap.add_argument("--out-dir", required=True, help="Output directory for per-model labeled & sorted CSVs")
    ap.add_argument("--no-norm", action="store_true",
                    help="Do NOT add the computed z-score column (Score_z)")
    args = ap.parse_args()
    main(args.pos_root, args.neg_root, args.out_dir, args.no_norm)
