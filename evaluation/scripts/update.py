# save as update_entropy_gini_inplace.py
import sys
import re
import pandas as pd

# Map base metric -> weight (used to recompute WeightedScore)
WEIGHTS = {
    "Mean": +0.10,
    "Std": -0.10,
    "Composite": +0.20,
    "Skew": +0.05,
    "Entropy": -0.05,
    "Gini": +0.10,
    "AUC_PR_macro": +0.30,
}

POSSIBLE_ID_COLS = ["Model", "model", "model_name", "name", "ID", "id"]

def pick_id_col(df):
    for c in POSSIBLE_ID_COLS:
        if c in df.columns:
            return c
    return df.columns[0]

def base_name(col):
    """
    Turn 'Entropy(-0.05)' -> 'Entropy', 'AUC_PR_macro(+0.30)' -> 'AUC_PR_macro'
    """
    m = re.match(r"\s*([A-Za-z0-9_]+)", str(col))
    return m.group(1) if m else str(col)

def find_column_for_base(df, target_base):
    """
    Return the actual column name in df whose base_name matches target_base.
    Prefer exact base match including parentheses form if present.
    """
    # First try exact base match on stripped names
    candidates = [c for c in df.columns if base_name(c) == target_base]
    if len(candidates) == 1:
        return candidates[0]
    # If multiple (rare), prefer one that starts with the target and has '('
    for c in candidates:
        if str(c).startswith(target_base + "("):
            return c
    # Otherwise, just return the first if any
    if candidates:
        return candidates[0]
    return None

def to_numeric_safe(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def recompute_weighted_score(df):
    # Build list of actual column names for each metric base
    cols_needed = {}
    for base_metric in WEIGHTS:
        col = find_column_for_base(df, base_metric)
        if col is None:
            # If a metric column is truly missing, treat as 0
            df[base_metric] = 0.0
            cols_needed[base_metric] = base_metric
        else:
            cols_needed[base_metric] = col

    # Ensure numeric
    to_numeric_safe(df, list(cols_needed.values()))

    # Weighted sum
    total = 0
    for base_metric, weight in WEIGHTS.items():
        col = cols_needed[base_metric]
        total = total + weight * df[col].fillna(0)
    df["WeightedScore"] = total
    return df

def main(main_csv, new_scores_csv, out_csv):
    main_df = pd.read_csv(main_csv)
    new_df = pd.read_csv(new_scores_csv)

    id_main = pick_id_col(main_df)
    id_new  = pick_id_col(new_df)

    # Identify actual Entropy/Gini columns in both files
    ent_col_main = find_column_for_base(main_df, "Entropy")
    gin_col_main = find_column_for_base(main_df, "Gini")
    if ent_col_main is None or gin_col_main is None:
        raise ValueError("Could not find Entropy/Gini columns in main CSV (e.g., 'Entropy(-0.05)', 'Gini(+0.10)').")

    ent_col_new = find_column_for_base(new_df, "Entropy")
    gin_col_new = find_column_for_base(new_df, "Gini")
    if ent_col_new is None or gin_col_new is None:
        raise ValueError("Could not find Entropy/Gini columns in new scores CSV.")

    # Align by ID and overwrite IN PLACE (no _NEW columns)
    if id_new != id_main:
        new_df = new_df.rename(columns={id_new: id_main})

    new_df = new_df[[id_main, ent_col_new, gin_col_new]].copy()
    to_numeric_safe(new_df, [ent_col_new, gin_col_new])

    # Build lookup series keyed by ID
    ent_map = new_df.set_index(id_main)[ent_col_new]
    gin_map = new_df.set_index(id_main)[gin_col_new]

    # Overwrite where we have new values; keep old where missing
    main_df[ent_col_main] = main_df[id_main].map(ent_map).fillna(main_df[ent_col_main])
    main_df[gin_col_main] = main_df[id_main].map(gin_map).fillna(main_df[gin_col_main])

    # Recompute WeightedScore using weights (parses columns with parentheses automatically)
    recompute_weighted_score(main_df)
    
    main_df = main_df.sort_values(by="WeightedScore", ascending=False, kind="mergesort")

    main_df.to_csv(out_csv, index=False)
    print(f"[OK] Updated Entropy/Gini in place and recalculated WeightedScore -> {out_csv}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python update_entropy_gini_inplace.py <main_csv> <new_scores_csv> <out_csv>")
        sys.exit(1)
    main(*sys.argv[1:])
