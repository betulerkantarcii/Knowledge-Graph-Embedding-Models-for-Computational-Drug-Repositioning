
import argparse, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

EXCLUDE = {"Drug","Disease","label","approval_status"}

def evaluate(repo_path, neg_path, out_path):
    pos = pd.read_csv(repo_path).copy()
    neg = pd.read_csv(neg_path).copy()
    pos["label"] = 1
    neg["label"] = 0
    # Align to common columns: keep Drug,Disease + intersection of model columns
    mpos = [c for c in pos.columns if c not in EXCLUDE]
    mneg = [c for c in neg.columns if c not in EXCLUDE]
    model_cols = sorted(set(mpos).intersection(mneg))
    # Long format concat
    all_df = pd.concat([pos[["Drug","Disease","label"]+model_cols], neg[["Drug","Disease","label"]+model_cols]], ignore_index=True)
    rows = []
    for col in model_cols:
        y = all_df["label"].values
        s = pd.to_numeric(all_df[col], errors="coerce").fillna(0).values
        auroc = roc_auc_score(y, s)
        if auroc < 0.5:
            s = -s
            auroc = roc_auc_score(y, s)
        auprc = average_precision_score(y, s)
        prec, rec, thr = precision_recall_curve(y, s)
        f1 = (2*prec*rec)/(prec+rec+1e-12)
        idx = int(np.nanargmax(f1))
        best = dict(Precision=float(prec[idx]), Recall=float(rec[idx]), F1=float(f1[idx]), Threshold=float(thr[idx]) if idx < len(thr) else 0.0)
        rows.append({"Model": col, "AUROC": auroc, "AUPRC": auprc, **best})
    out = pd.DataFrame(rows).sort_values(["AUPRC","AUROC"], ascending=[False, False]).reset_index(drop=True)
    out.to_csv(out_path, index=False)
    print(f"[Stage2] Wrote {out_path} with {len(out)} models.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Merged RepoDB positives file")
    ap.add_argument("--neg", required=True, help="Merged curated negatives file (same columns)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    evaluate(args.repo, args.neg, args.out)
