#!/usr/bin/env python3
# rank_by_aucpr.py
#
# Rank (per-model) CSVs by PR-AUC metrics under "rare negatives":
# - AUC_PR_pos  : standard PR-AUC for the positive class (label=1)
# - AUC_PR_neg  : PR-AUC for the negative class (flip labels; use -score)
# - AUC_PR_macro: (AUC_PR_pos + AUC_PR_neg) / 2   (nan-aware)
#
# Usage examples:
#   python rank_by_aucpr.py --in /path/to/one_model_labeled_sorted.csv --out scores.csv
#   python rank_by_aucpr.py --in /path/to/out_dir --out scores.csv
#   python rank_by_aucpr.py --in /path/to/out_dir --out scores.csv --use-norm
#
# If --use-norm is passed, the script prefers "Score_norm_m11" (if present),
# otherwise any "*__norm" column. Else it prefers "Model Score".
# Both bracketed strings (e.g., "[1,234]") and plain numerics are handled;
# comma decimals are converted to dots.

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# Columns we may see but should ignore when auto-detecting potential scores
EXCLUDE = {"Drug","Disease","label","SUBJECT_CUI","SUBJECT_NAME","OBJECT_CUI","OBJECT_NAME","ModelSpec"}

def parse_numeric(col: pd.Series) -> pd.Series:
    """
    Parse numbers that might be in bracketed or comma-decimal form.
    Examples: "[10,64]" -> 10.64 ; "(-4,03)" -> -4.03 ; "  7.5  " -> 7.5
    """
    s = col.astype(str).str.strip().str.strip("[]() ")
    s = s.str.replace(",", ".", regex=False)
    s = s.replace({"": np.nan})
    return pd.to_numeric(s, errors="coerce")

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

def pick_score_column(df: pd.DataFrame, use_norm: bool) -> str:
    """
    Decide which score column to use.
    - If use_norm: prefer 'Score_norm_m11'; else any column ending with '__norm'.
    - Otherwise: prefer 'Model Score'; else try first non-excluded numeric-like column.
    """
    if use_norm:
        if "Score_norm_m11" in df.columns:
            return "Score_norm_m11"
        norm_cols = [c for c in df.columns if c.endswith("__norm")]
        if norm_cols:
            return norm_cols[0]
        raise SystemExit("Requested --use-norm, but no normalized column found (expected 'Score_norm_m11' or '*__norm').")
    else:
        if "Model Score" in df.columns:
            return "Model Score"
        candidates = [c for c in df.columns if c not in EXCLUDE]
        if not candidates:
            raise SystemExit("No suitable score column found.")
        for c in candidates:
            s = parse_numeric(df[c])
            if s.notna().any():
                return c
        raise SystemExit("Could not parse any candidate column as numeric for scores.")

def infer_modelspec_from_file(df: pd.DataFrame, path: Path) -> str:
    """
    Prefer the ModelSpec column if present. Otherwise derive from filename.
    """
    if "ModelSpec" in df.columns and df["ModelSpec"].notna().any():
        m = df["ModelSpec"].iloc[0]
        if isinstance(m, str) and m.strip():
            return m.strip()
    stem = path.stem
    if stem.endswith("_labeled_sorted"):
        stem = stem[:-len("_labeled_sorted")]
    return stem

def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision with guardrails: return np.nan if degenerate."""
    if y_true.size == 0 or y_score.size == 0:
        return float("nan")
    # need at least one positive and one negative for meaningful AP
    u = np.unique(y_true)
    if u.size < 2:
        return float("nan")
    try:
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")

def compute_metrics_for_file(path: Path, use_norm: bool):
    df = robust_read_csv(path)

    if "label" not in df.columns:
        raise SystemExit(f"{path}: missing required 'label' column (1=positive, 0=negative).")

    # Parse label as integers
    y = pd.to_numeric(df["label"], errors="coerce")

    score_col = pick_score_column(df, use_norm=use_norm)
    s = parse_numeric(df[score_col])

    valid = (~s.isna()) & (~y.isna())
    yy = y[valid].astype(int).to_numpy()
    ss = s[valid].astype(float).to_numpy()

    n_total = len(df)
    n_valid = int(valid.sum())
    n_pos = int((yy == 1).sum()) if n_valid > 0 else 0
    n_neg = int((yy == 0).sum()) if n_valid > 0 else 0

    # Standard PR-AUC for positives
    ap_pos = _safe_ap(yy, ss)

    # PR-AUC for negatives: flip labels (1 means "original negative"),
    # and use -score so that higher values mean "more likely negative".
    yy_neg = 1 - yy
    ss_neg = -ss
    ap_neg = _safe_ap(yy_neg, ss_neg)

    # Macro average (nan-aware): if one side is nan, fallback to the other
    if np.isnan(ap_pos) and np.isnan(ap_neg):
        ap_macro = float("nan")
    elif np.isnan(ap_pos):
        ap_macro = ap_neg
    elif np.isnan(ap_neg):
        ap_macro = ap_pos
    else:
        ap_macro = 0.5 * (ap_pos + ap_neg)

    modelspec = infer_modelspec_from_file(df, path)

    return {
        "Model": modelspec,
        "AUC_PR_pos": ap_pos,
        "AUC_PR_neg": ap_neg,
        "AUC_PR_macro": ap_macro,
        "N_valid": n_valid,
        "Pos": n_pos,
        "Neg": n_neg,
        "ScoreColumn": score_col,
        "File": str(path),
        "N_total_rows": n_total,
    }

def gather_input_paths(in_path: Path) -> list[Path]:
    if in_path.is_file():
        return [in_path]
    if in_path.is_dir():
        files = sorted(in_path.rglob("*_labeled_sorted.csv"))
        if not files:
            files = sorted(in_path.rglob("*.csv"))
        if not files:
            raise SystemExit(f"No CSV files found under {in_path}")
        return files
    raise SystemExit(f"--in path not found: {in_path}")

def main():
    ap = argparse.ArgumentParser(description="Rank per-model CSVs by PR-AUC (AUC_PR_pos, AUC_PR_neg, AUC_PR_macro).")
    ap.add_argument("--in", dest="in_path", required=True,
                    help="Input CSV (single per-model file) or directory of *_labeled_sorted.csv files.")
    ap.add_argument("--out", required=True, help="Output summary CSV (ranking across models/files).")
    ap.add_argument("--use-norm", action="store_true",
                    help="Use normalized scores if present (prefers 'Score_norm_m11' or '*__norm').")
    ap.add_argument("--topk", type=int, default=10, help="Print top-K preview to stdout (default: 10).")
    args = ap.parse_args()

    in_path = Path(args.in_path)
    paths = gather_input_paths(in_path)

    rows, errors = [], []
    for p in paths:
        try:
            rows.append(compute_metrics_for_file(p, use_norm=args.use_norm))
        except SystemExit as se:
            errors.append(f"{p}: {se}")
        except Exception as e:
            errors.append(f"{p}: {e}")

    if not rows and errors:
        for e in errors:
            print(f"[Error] {e}", file=sys.stderr)
        raise SystemExit("No valid files processed.")

    res = (pd.DataFrame(rows)
           .sort_values(["AUC_PR_macro","AUC_PR_neg","AUC_PR_pos"], ascending=[False, False, False])
           .reset_index(drop=True))

    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)

    print(f"[PR-AUC] Wrote {out_csv} with {len(res)} models/files ranked by AUC_PR_macro.")
    # Preview
    print(res.head(args.topk).to_string(index=False))

    if errors:
        print("\n[Warnings/Errors on some files]", file=sys.stderr)
        for e in errors[:10]:
            print(f"- {e}", file=sys.stderr)
        if len(errors) > 10:
            print(f"... and {len(errors)-10} more.", file=sys.stderr)

if __name__ == "__main__":
    main()
