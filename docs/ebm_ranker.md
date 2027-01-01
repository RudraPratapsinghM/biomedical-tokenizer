# Explainable Boosting Machine ranker

The historical final P2 ranker is an InterpretML `ExplainableBoostingRegressor`, not the earlier experimental `GradientBoostingRegressor`. Original implementation: `03_ebm_ranking_and_selection/ML_02_score_pool.py`.

Training uses 1,040 labeled candidate rows with target `aggregate_label`. Rows whose `agreement_tier` is `Low` receive sample weight 0.5; others receive weight 1.0. The historical configuration is `interactions=10`, `outer_bags=8`, `inner_bags=0`, `n_jobs=-1`, `random_state=42`.

Input features, in exact order: `log_frequency`, `log_dispersion`, `domain_specificity`, `npmi`, `fragmentation_ratio`, `fragmentation_pieces`, `word_count`, `npmi_missing`, `shape_glued`, `shape_reconstructed_hyphen`, `shape_reconstructed_charge`. The log features use base-10 logs with frequency and dispersion clipped to at least 1. Missing NPMI is passed as a missing numerical value, and its missingness is represented by `npmi_missing`.

The ranking code loads a saved EBM model and sorts its predictions from highest to lowest. It exports the ranked full table and a configurable top-N subset. Unlike the original research-only scorer, this portable version does not automatically compute the separate old-formula comparison or the historical cross-validation study. Those remain documented historical experiments rather than newly reproduced measurements.

The initial fixture tests cover feature transformation, the historical model parameters and weights, ranking order, missing data and trusted-model loading. **They do not train InterpretML in this environment** or demonstrate a complete 1,040-row refit; that requires the original labeled training table and the InterpretML dependency. Serialized pickle models must only be loaded from trusted sources.

For a real run from the repository root:

```bash
python scripts/train_ebm.py --train-table /path/to/P2_training_table_v3.tsv --out artifacts/ebm_final_model.pkl
python scripts/score_ebm.py --pool /path/to/P2.1.5_scored.tsv --model artifacts/ebm_final_model.pkl --out artifacts/P2_ML_ranked_pool.tsv
```

The feature table should use the **corrected** domain-specificity inputs; the labels need not be regenerated merely to correct the feature columns. Full-input historical equivalence is pending comparison with the original 1,040-row table, pool, and model outputs. Model files, the 5.48M-row ranked pool and the original large training datasets are intentionally not bundled.
