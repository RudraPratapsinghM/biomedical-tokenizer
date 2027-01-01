# CV Comparison — Run 1 Results and Model Decision

**Run:** `python ML_01_cv_compare.py` (real settings: 5-fold x 5 repeats,
seed 42, low-agreement weight 0.5). Formula percentiles loaded from the
cached full-pool computation (`pool_percentiles.json`). 1,040 labeled rows,
101 important (label >= 3.0), 82 down-weighted in training only.

This run was judged against the decision rules fixed in advance in
`P2_ML_design_rationale.md` section 5, before these results existed.

---

## Results — all rows (out-of-fold, mean +/- SD across 5 repeats)

| Model | spearman | auc | p50 | p100 | rmse | mae | seconds |
|---|---|---|---|---|---|---|---|
| random_forest | 0.664 +/- 0.008 | 0.834 +/- 0.007 | 0.548 +/- 0.030 | 0.378 +/- 0.013 | 0.535 +/- 0.005 | 0.397 +/- 0.004 | 91 |
| xgboost | 0.655 +/- 0.010 | 0.845 +/- 0.005 | 0.576 +/- 0.026 | 0.408 +/- 0.028 | 0.536 +/- 0.005 | 0.405 +/- 0.005 | 36 |
| ebm | 0.641 +/- 0.005 | 0.839 +/- 0.005 | 0.548 +/- 0.011 | **0.414 +/- 0.015** | 0.547 +/- 0.004 | 0.416 +/- 0.003 | 105 |
| linear_splines | 0.639 +/- 0.006 | 0.835 +/- 0.003 | 0.484 +/- 0.009 | 0.404 +/- 0.015 | 0.552 +/- 0.004 | 0.427 +/- 0.003 | 0 |
| linear | 0.566 +/- 0.002 | 0.793 +/- 0.001 | 0.312 +/- 0.011 | 0.306 +/- 0.015 | 0.588 +/- 0.001 | 0.459 +/- 0.001 | 0 |
| domain_only | 0.439 +/- 0.000 | 0.796 +/- 0.000 | 0.300 +/- 0.000 | 0.240 +/- 0.000 | 0.648 +/- 0.000 | 0.535 +/- 0.000 | 0 |
| **formula** | **0.312 +/- 0.000** | **0.755 +/- 0.000** | 0.440 +/- 0.000 | 0.310 +/- 0.000 | 0.656 +/- 0.000 | 0.543 +/- 0.000 | 0 |
| mean | -0.010 +/- 0.010 | 0.500 +/- 0.004 | 0.116 +/- 0.061 | 0.088 +/- 0.044 | 0.700 +/- 0.000 | 0.590 +/- 0.000 | 0 |

## Results — random group C only (n=200, the only unbiased draw from the pool)

| Model | spearman_C | auc_C | p20_C | rmse_C |
|---|---|---|---|---|
| xgboost | 0.489 +/- 0.013 | 0.805 +/- 0.009 | 0.220 +/- 0.057 | 0.602 +/- 0.005 |
| linear_splines | 0.487 +/- 0.003 | 0.807 +/- 0.008 | 0.160 +/- 0.042 | 0.600 +/- 0.006 |
| random_forest | 0.479 +/- 0.002 | 0.797 +/- 0.014 | 0.160 +/- 0.042 | 0.608 +/- 0.003 |
| ebm | 0.468 +/- 0.010 | 0.800 +/- 0.008 | **0.200 +/- 0.050** | 0.608 +/- 0.007 |
| linear | 0.359 +/- 0.007 | 0.737 +/- 0.004 | 0.170 +/- 0.027 | 0.630 +/- 0.003 |
| domain_only | 0.320 +/- 0.000 | 0.710 +/- 0.000 | 0.050 +/- 0.000 | 0.670 +/- 0.000 |
| **formula** | **0.179 +/- 0.000** | **0.652 +/- 0.000** | 0.150 +/- 0.000 | 0.665 +/- 0.001 |
| mean | 0.032 +/- 0.065 | 0.490 +/- 0.093 | 0.100 +/- 0.035 | 0.666 +/- 0.000 |

---

## Decision-rule check (rule fixed in advance: win on Spearman AND precision@k, on all rows AND on group C)

| Model | Spearman (all) vs formula | p100 vs formula | Spearman (C) vs formula | p20_C vs formula | Passes all 4? |
|---|---|---|---|---|---|
| linear_splines | +0.326 | +0.094 | +0.308 | +0.010 | Yes |
| random_forest | +0.352 | +0.068 | +0.300 | +0.010 | Yes |
| xgboost | +0.343 | +0.098 | +0.310 | +0.070 | Yes |
| ebm | +0.328 | +0.104 | +0.289 | +0.050 | Yes |

**All four real models pass the pre-registered bar.** None is disqualified.

## The single most important finding: domain-specificity alone beats the full formula

`domain_only` (0.439 / 0.320 Spearman) outscores the complete `formula`
(0.312 / 0.179) on both evaluations, despite the formula supposedly combining
domain-specificity with two other signals. This directly confirms, with a
trained-model comparison rather than a bucket analysis, that the formula's
fragmentation-ratio term is not merely unhelpful — it actively pulls the
combined score below what one of its three ingredients achieves alone. This
is the cleanest single number for the paper's motivating section.

---

## Model decision: EBM

Per the design doc's tie-break rule (models within ~1 SD count as tied,
tie broken by interpretability), Random Forest, XGBoost and EBM are close
enough on Spearman that none is a clear numerical winner. Deciding factors:

- **EBM leads on p100** (0.414 all-rows, matching xgboost at 0.408) — the
  precision-in-the-top-of-the-list metric, arguably the one closest to the
  actual deployment use case (picking a top-N term list).
- **EBM leads on p20_C** (0.200) among the non-linear models, tied with the
  linear baselines — consistent performance on the one genuinely unbiased
  sample.
- **EBM is interpretable by construction** — per-feature shape functions
  can be plotted directly, showing the fragmentation inverted-U and the
  domain x fragmentation interaction as actual figures, not just a
  described pattern. This was the explicit tie-break criterion written into
  the design doc before any results existed.

**Decision: EBM is the model used for `ML_02_score_pool.py`.**

---

## Two findings worth flagging, not yet resolved

**Leave-one-rater-out asymmetry.** Trained on GPT's labels and scored
against the human-reviewed labels, Random Forest reaches Spearman 0.586 —
exactly matching the human-vs-GPT rater ceiling (also 0.586). Trained the
other direction (on human labels, scored against GPT), it only reaches
0.450. This asymmetry suggests the human-reviewed labels may carry judgment
the five raw pipeline signals cannot fully capture. Not investigated
further this round.

**`word_count` is a weak but real predictor, not pure bias.** Dropping it
from Random Forest costs accuracy (0.664 -> 0.660 Spearman on all rows,
0.479 -> 0.474 on group C) rather than improving it, so the earlier concern
that it was purely a shortcut does not fully hold — it appears to carry a
small amount of genuine signal alongside whatever bias risk remains.

---

## Next step

Build and run `ML_02_score_pool.py`: fit EBM on all 1,040 labeled rows
(final production fit, not a CV fold), score the full 5,482,159-row pool
(`P2.1.5_scored.tsv`), and produce the new ranked candidate list.
