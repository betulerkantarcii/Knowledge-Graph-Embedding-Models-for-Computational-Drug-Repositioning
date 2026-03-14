# -*- coding: utf-8 -*-
"""
Count PLAUSIBLE / IMPLAUSIBLE per model from kge_cache.json
and plot them as a grouped bar chart with labels KGE1, KGE2, ...
"""

import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= 1) Load JSON =========
json_path = "/Users/betulerkantarci/AWS_thesis/Evaluation/kge_cache.json"

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

models_dict = data.get("models", {})

# ========= 2) Count labels per model =========
rows = []

for model_name, model_info in models_dict.items():
    pairs = model_info.get("pairs", [])
    
    n_plausible = 0
    n_non_plausible = 0
    
    for pair in pairs:
        raw_label = pair.get("label", "")
        norm = raw_label.upper().replace("-", "_").replace(" ", "_")
        
        if norm == "PLAUSIBLE":
            n_plausible += 1
        elif norm in ("NON_PLAUSIBLE", "NONPLAUSIBLE", "IMPLAUSIBLE"):
            n_non_plausible += 1
        else:
            if norm not in ("", "PLAUSIBLE", "NON_PLAUSIBLE", "NONPLAUSIBLE"):
                print(f"Warning: unexpected label '{raw_label}' in model '{model_name}'")
    
    rows.append({
        "model_full": model_name,
        "PLAUSIBLE": n_plausible,
        "IMPLAUSIBLE": n_non_plausible,
    })

df = pd.DataFrame(rows)

# ========= 3) Extract KGE label and clean model name =========
def split_model_name(s):
    if ":" in s:
        left, right = s.split(":", 1)
        return left.strip(), right.strip()
    else:
        return s.strip(), s.strip()

df["KGE"], df["model_clean"] = zip(*df["model_full"].map(split_model_name))

# ========= 4) Sort by numeric part of KGE =========
def kge_index(label):
    m = re.search(r'\d+', label)
    return int(m.group()) if m else 0

df = df.sort_values("KGE", key=lambda s: s.map(kge_index)).reset_index(drop=True)

print("Model mapping (correct order):")
print(df[["KGE", "model_clean", "PLAUSIBLE", "IMPLAUSIBLE"]])

# ========= 5) BETTER VISUALIZATION =========
x = np.arange(len(df))           # positions for models
width = 0.35                     # bar width

# higher dpi + bigger figure
fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

bars1 = ax.bar(x - width/2, df["PLAUSIBLE"], width, label="PLAUSIBLE")
bars2 = ax.bar(x + width/2, df["IMPLAUSIBLE"], width, label="IMPLAUSIBLE")

ax.set_xlabel("Model", fontsize=12)
ax.set_ylabel("Number of pairs", fontsize=12)
#ax.set_title("PLAUSIBLE vs IMPLAUSIBLE pairs per model", fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(df["KGE"], fontsize=11)
ax.tick_params(axis='y', labelsize=11)

# add light horizontal grid for readability
ax.yaxis.grid(True, linestyle='--', alpha=0.7)

ax.legend(fontsize=11)

# annotate bars with counts
for bars in (bars1, bars2):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f'{int(height)}',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),           # 3 points vertical offset
            textcoords="offset points",
            ha='center', va='bottom',
            fontsize=9
        )

plt.savefig("/Users/betulerkantarci/AWS_thesis/Evaluation/kge_plausible_implausible.png", dpi=300, bbox_inches="tight")

plt.tight_layout()
plt.show()

