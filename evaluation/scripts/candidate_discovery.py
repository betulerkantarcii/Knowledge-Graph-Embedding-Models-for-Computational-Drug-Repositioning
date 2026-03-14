
import argparse, pandas as pd, numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import MinMaxScaler

EXCLUDE = {"Drug","Disease","label","approval_status"}

def calibrate_models(repo_pos, U, model_cols, sample_neg=2000, seed=42):
    calibrators = {}
    U_small = U.sample(n=min(sample_neg, len(U)), random_state=seed) if len(U)>0 else U
    for m in model_cols:
        x_pos = pd.to_numeric(repo_pos[m], errors="coerce").fillna(0).values
        x_neg = pd.to_numeric(U_small[m], errors="coerce").fillna(0).values
        x = np.concatenate([x_pos, x_neg])
        y = np.concatenate([np.ones_like(x_pos), np.zeros_like(x_neg)])
        calibrators[m] = IsotonicRegression(out_of_bounds='clip').fit(x, y)
    return calibrators

def diversify(group, N=5, sim_cols=None, penalty=0.2):
    df = group.sort_values("FusionScore", ascending=False).reset_index(drop=True).copy()
    if sim_cols is None or len(df) == 0:
        return df.head(N)
    sims = df[sim_cols].fillna(0.0).values
    chosen = []
    for _ in range(min(N, len(df))):
        if not chosen:
            chosen.append(0); continue
        penal = np.array([np.max(sims[i] * sims[chosen].mean(axis=0)) if len(chosen)>0 else 0.0 for i in range(len(df))])
        score = df["FusionScore"].values - penalty * penal
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    return df.iloc[chosen].sort_values("FusionScore", ascending=False)

def main(unlabeled_path, repo_path, top5_path, out_path):
    U = pd.read_csv(unlabeled_path)
    repo = pd.read_csv(repo_path)
    top5 = pd.read_csv(top5_path)
    # infer model columns: intersection between repo/neg and listed Top-5 "Model" names
    model_cols_all = [c for c in repo.columns if c not in EXCLUDE]
    model_cols_all = [c for c in model_cols_all if c in U.columns]
    chosen = [m for m in top5["Model"].tolist() if m in model_cols_all]
    if not chosen:
        raise SystemExit("Top5 does not match any model columns in the provided files.")
    calibrators = calibrate_models(repo, U, chosen)
    for m in chosen:
        U[f"prob_{m}"] = calibrators[m].predict(pd.to_numeric(U[m], errors='coerce').fillna(0).values)
    U["EnsembleProb"] = U[[f"prob_{m}" for m in chosen]].mean(axis=1)
    for col in ["TextPrior","TargetOverlap","ContraFlag"]:
        if col not in U.columns:
            U[col] = 0.0
    U["TextPrior"] = MinMaxScaler().fit_transform(U[["TextPrior"]])
    U["TargetOverlap"] = MinMaxScaler().fit_transform(U[["TargetOverlap"]])
    U["FusionScore"] = 0.7*U["EnsembleProb"] + 0.15*U["TextPrior"] + 0.15*U["TargetOverlap"] - 0.2*U["ContraFlag"]
    U = U.sort_values("FusionScore", ascending=False).reset_index(drop=True)
    n = len(U)
    U["pval_proxy"] = (np.arange(1, n+1) / (n+1))
    q = 0.10
    thresholds = q * (np.arange(1, n+1) / n)
    discover_mask = U["pval_proxy"].values <= thresholds
    U["BH_discover"] = False
    if discover_mask.any():
        k = np.where(discover_mask)[0].max()
        U.loc[:k, "BH_discover"] = True
    discoveries = U[U["BH_discover"]].copy()
    shortlists = []
    for disease, group in discoveries.groupby("Disease"):
        shortlists.append(diversify(group, N=5, sim_cols=["TargetOverlap"], penalty=0.2))
    shortlisted = pd.concat(shortlists).reset_index(drop=True) if shortlists else discoveries
    U.to_csv(out_path.replace(".csv","_scored_full.csv"), index=False)
    shortlisted.to_csv(out_path, index=False)
    print(f"[Stage5] Wrote {out_path} (shortlist) and scored full table.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlabeled", required=True, help="Merged curated negatives file (same schema)")
    ap.add_argument("--repo", required=True, help="Merged RepoDB positives file")
    ap.add_argument("--top5", required=True, help="Stage 4 Top-5 CSV")
    ap.add_argument("--out", required=True, help="Output CSV for plausible candidates")
    args = ap.parse_args()
    main(args.unlabeled, args.repo, args.top5, args.out)
