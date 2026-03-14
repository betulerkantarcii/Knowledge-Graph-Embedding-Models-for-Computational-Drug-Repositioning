
import argparse, pandas as pd, numpy as np
from scipy.stats import mannwhitneyu, spearmanr

EXCLUDE = {"Drug","Disease","label","approval_status"}

def main(repo_path, lss_path, out_path):
    repo = pd.read_csv(repo_path)
    lss = pd.read_csv(lss_path)
    if "LSS" not in lss.columns:
        raise SystemExit("literature_support.csv must include LSS column.")
    df = repo.merge(lss[["Drug","Disease","LSS"]], on=["Drug","Disease"], how="left")
    df["LSS"] = df["LSS"].fillna(0.0)
    model_cols = [c for c in repo.columns if c not in EXCLUDE]
    rows = []
    for col in model_cols:
        s = pd.to_numeric(df[col], errors="coerce").fillna(0).values
        l = df["LSS"].values
        rho, rho_p = spearmanr(s, l)
        med = np.nanmedian(l)
        hi = s[l >= med]; lo = s[l < med]
        delta = float(np.nanmean(hi) - np.nanmean(lo))
        p_mwu = mannwhitneyu(hi, lo, alternative="greater").pvalue if (len(hi)>0 and len(lo)>0) else np.nan
        rows.append({"Model": col, "Spearman_rho": float(0.0 if np.isnan(rho) else rho),
                     "Spearman_p": float(1.0 if np.isnan(rho_p) else rho_p),
                     "Delta_mean_LSS": delta, "MWU_p": p_mwu})
    out = pd.DataFrame(rows).sort_values(["Spearman_rho","Delta_mean_LSS"], ascending=[False, False]).reset_index(drop=True)
    out.to_csv(out_path, index=False)
    print(f"[Stage3] Wrote {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Merged RepoDB positives file")
    ap.add_argument("--lss", required=True, help="Aggregated literature support CSV with LSS")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    main(args.repo, args.lss, args.out)
