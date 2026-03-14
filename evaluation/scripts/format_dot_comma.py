#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 23:58:29 2025

@author: betulerkantarci
"""

#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from typing import Optional

import pandas as pd

# Columns to keep as-is
EXCLUDE = {"Drug", "Disease", "label", "approval_status"}

# Robust numeric token: optional sign, decimals, optional exponent
_NUM_RX = re.compile(r"[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?")

def parse_score_cell(x) -> Optional[float]:
    """Parse values like '[-0.878]', '-0.878', ' [ -0.878 ] ' into float. Return None if not parseable."""
    if pd.isna(x):
        return None
    s = str(x).strip()
    # normalize unicode minus and comma decimal if present
    s = s.replace("−", "-").replace(",", ".")
    try:
        return float(s)
    except Exception:
        m = _NUM_RX.search(s)
        if not m:
            return None
        try:
            return float(m.group(0))
        except Exception:
            return None

def format_decimal_comma(val: Optional[float], decimals: int) -> str:
    """Format float with fixed decimals and a decimal comma. Empty string if None/NaN."""
    if val is None or pd.isna(val):
        return ""
    s = f"{float(val):.{decimals}f}"         # e.g., -0.878
    return s.replace(".", ",")               # e.g., -0,878

def main(in_path: str, out_path: str, decimals: int):
    df = pd.read_csv(in_path)

    # Identify model columns (everything not in EXCLUDE)
    model_cols = [c for c in df.columns if c not in EXCLUDE]

    # Convert each model column: parse -> format with decimal comma (no brackets)
    for col in model_cols:
        parsed = df[col].map(parse_score_cell)
        df[col] = parsed.map(lambda v: format_decimal_comma(v, decimals))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[Format] Wrote {out_path} with decimal comma, no brackets. Processed {len(model_cols)} model columns.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Rewrite merged score columns to strings with decimal comma (e.g., -0,878) and no brackets."
    )
    ap.add_argument("--in", dest="in_path", required=True, help="Path to merged CSV")
    ap.add_argument("--out", dest="out_path", required=True, help="Output CSV path")
    ap.add_argument("--decimals", type=int, default=3, help="Number of digits after decimal (default: 3)")
    args = ap.parse_args()
    main(args.in_path, args.out_path, args.decimals)
