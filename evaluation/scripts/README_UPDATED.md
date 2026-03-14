# 0
python scripts/0_consolidate_scores.py \
  --root "/Users/betulerkantarci/AWS_thesis/thesis_project/ubuntu" \
  --out "/Users/betulerkantarci/AWS_thesis/thesis_pipeline/merged_z_scores.csv"

# 1
python scripts/1_eval_confidence.py \
  "/Users/betulerkantarci/AWS_thesis/thesis_pipeline/merged_z_scores.csv" \
  --o "/Users/betulerkantarci/AWS_thesis/thesis_pipeline/zscore_summary.csv"

# 2
python scripts/2_test_combination.py \ 
  --pos-root "/Users/betulerkantarci/AWS_thesisy/thesis_project/ubuntu" \        
  --neg-root "/Users/betulerkantarci/AWS_thesisy/thesis_project/ubuntu" \                         
  --out-dir "/Users/betulerkantarciAWS_thesis/thesis_pipeline/combined_per_zmodel" \


# 3

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -U pip setuptools wheel
pip install numpy pandas scikit-learn

python scripts/3_rank_by_aucpr.py --in /Users/betulerkantarci/AWS_thesis/thesis_pipeline/combined_per_zmodel --out /Users/betulerkantarci/AWS_thesis/thesis_pipeline/combined_per_zmodel/aucpr_ranking.csv

#4

python scripts/4_combine_scores.py \
  --stage1 "/Users/betulerkantarci/AWS_thesis/thesis_pipeline/zscore_summary.csv" \
  --aucpr  "/Users/betulerkantarci/AWS_thesis/thesis_pipeline/combined_per_zmodel/aucpr_ranking.csv" \
  --out    "/Users/betulerkantarci/AWS_thesis/thesis_pipeline/final_z_ranking.csv"

