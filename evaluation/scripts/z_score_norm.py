#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, numpy as np, pandas as pd, csv

root_dir = "/Users/betulerkantarci/AWS_thesis/thesis_project/ubuntu/basic"

def fmt_bracket_smart(x: float) -> str:
    ax = abs(float(x))
    if ax == 0:
        s = "0.000"
    elif 1e-3 <= ax < 1e3:
        s = f"{x:.3f}"
    else:
        s = f"{x:.3g}"
    return f"[{s}]"

def read_csv_safely(path, prefer_usecols=True):
    # Probe header to decide if we can narrow to just "Model Score"
    usecols = None
    try:
        hdr = pd.read_csv(path, nrows=0, engine="python", sep=None)
        if prefer_usecols and "Model Score" in hdr.columns:
            usecols = ["Model Score"]
    except Exception:
        pass

    attempts = [
        dict(sep=",", engine="c"),
        dict(sep=",", engine="python"),
        dict(sep="\t", engine="python"),
        dict(sep=";", engine="python"),
        dict(sep=r"\s+", engine="python"),
        dict(sep=None, engine="python"),
    ]
    last_err = None
    for opts in attempts:
        try:
            df = pd.read_csv(
                path,
                **opts,
                quoting=csv.QUOTE_MINIMAL,
                escapechar="\\",
                on_bad_lines="skip",
                dtype=str,
                keep_default_na=False
            )
            if usecols is not None and "Model Score" in df.columns:
                df = df[usecols + [c for c in df.columns if c not in usecols]]
            return df
        except Exception as e:
            last_err = e
    raise last_err if last_err else RuntimeError(f"Could not read {path}")

# 1) Delete old *_zranked.csv files
for subdir, _, files in os.walk(root_dir):
    for file in files:
        if file.endswith("_zranked.csv"):
            try:
                os.remove(os.path.join(subdir, file))
                print(f"🗑️ Deleted old z-ranked file: {file}")
            except Exception as e:
                print(f"⚠️ Could not delete {file}: {e}")

# 2) Process each base CSV
for subdir, _, files in os.walk(root_dir):
    for file in files:
        if file.endswith(".csv") and not file.endswith("_zranked.csv"):
            file_path = os.path.join(subdir, file)
            print(f"Processing: {file_path}")

            try:
                df = read_csv_safely(file_path, prefer_usecols=True)
            except Exception as e:
                print(f"⚠️ Skipping {file_path} (cannot parse robustly): {e}")
                continue

            if "Model Score" not in df.columns:
                print(f"⚠️ Skipping {file_path} (no 'Model Score' column after parsing)")
                continue

            # Parse float from "[...]" or plain strings
            score_str = df["Model Score"].astype(str).str.strip().str.strip("[]")
            score_float = pd.to_numeric(score_str, errors="coerce")

            # Sort by true score (DESC) — no Rank column added
            df = df.assign(_score_float=score_float).sort_values(
                by="_score_float", ascending=False, kind="mergesort"
            ).reset_index(drop=True)

            # Z-score normalization (population std, ddof=0)
            mu = score_float.mean(skipna=True)
            sd = score_float.std(ddof=0, skipna=True)
            if not np.isfinite(sd) or sd == 0:
                z_vals = np.zeros(len(df), dtype=float)
            else:
                z_vals = (score_float - mu) / sd

            # Pretty formatting
            df["Model Score"] = score_float.map(fmt_bracket_smart)
            df["Z Score"] = pd.Series(z_vals, index=df.index).map(fmt_bracket_smart)

            # Place "Z Score" right after "Model Score"
            cols = list(df.columns)
            cols.remove("_score_float")
            cols.remove("Z Score")
            ms_idx = cols.index("Model Score")
            cols.insert(ms_idx + 1, "Z Score")
            df = df[cols]

            # Save as *_zranked.csv
            out_path = os.path.join(subdir, file.replace(".csv", "_zranked.csv"))
            try:
                df.to_csv(out_path, index=False)
                print(f"✅ Saved Z-scored file (no Rank): {out_path}")
            except Exception as e:
                print(f"⚠️ Could not write {out_path}: {e}")
