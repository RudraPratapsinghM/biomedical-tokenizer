# Evidence and claim boundaries

## Which original output supports each headline?

| Claim or artifact | Original evidence in this repository | Status |
|---|---|---|
| P3 42K model | `models/p3_42k/tokenizer.model`, `build_manifest.json` | Exact file hashes checkable |
| P3 100 protected terms | `models/p3_42k/approved_100_terms.txt`, `evidence/selection/` | SHA-256 checkable; source-list derivation testable |
| Historical main PubMed benchmark | `evidence/main/historical_200621_docs.json` | Saved exploratory result, not a new independent test |
| October frozen retrospective benchmark | `evidence/main/retrospective_v4_results.json`, `frozen_october_manifest.json`, per-document CSV | Saved retrospective result; full original 38 GB contamination not exhaustively excluded |
| RANDOM/FREQUENCY controls | `evidence/ablations/ablation_results.json` | Post-hoc comparisons after P3 result viewed |
| Vocabulary 42K/48K/64K study | `evidence/scaling/scoreboard.csv`, `study_report.json` | Historical scaling, no fresh fit here |
| EBM 1,040 labeled examples | `data/ebm/P2_training_table_v3.tsv`, `ALL_labeling_sample_combined_v2.tsv` | Records present; model refit not rerun |
| EBM model comparison | `evidence/ebm/cv_summary.csv`, `cv_oof_predictions.tsv` | Historical 8-row summary and 1,040 OOF records |
| Unicode reconstruction | `evidence/unicode/normalization_marker_report.json`, `11_unresolved_decoding_cases.json` | Historical 14,985-document audit |
| MeSH and P2 baseline | `evidence/main/historical_200621_docs.json`, `evidence/baselines/` | Original-case and lowercase metrics are different tests |

## Accuracy rules for the README

- **Historical 200,621 documents:** P3=54,916,427 IDs; BioGPT=55,531,643 IDs; P2_v2=55,727,910 IDs. P3 savings vs BioGPT: 615,216 IDs, **1.1079%**. The dataset was repeatedly examined during development.
- **October retrospective cohort, raw text:** P3=675,333; BioGPT=677,170; P2_v2=682,027; FREQUENCY100=676,809; RANDOM100=681,722. P3 savings vs BioGPT: 1,837, **0.2713%**. This is the primary new-cohort protocol.
- **October retrospective cohort, Moses style:** P3=671,817; BioGPT=677,636; P2_v2=678,495; P3 savings vs BioGPT **0.8587%**. A preprocessing sensitivity analysis, **not** the raw-text result.
- **EBM cross-validation:** The saved table reports Spearman 0.642 ± 0.006 for EBM, 0.658 ± 0.007 for Random Forest, and 0.647 ± 0.004 for XGBoost. EBM should **not** be described as universally best; interpretability and top-ranked phrase utility matter to its selection.
- **P3 terminology:** Original-case MeSH P3≈3.8589 and BioGPT≈3.8785 (P3 slightly better); lowercase P3≈3.2792 and BioGPT≈3.1848 (P3 worse).
- **Unchanged decoding is not universal:** NFKC transformations, whitespace and invisible Unicode characters account for mismatches observed in the 14,985-document audit; exact original bytes are not guaranteed.
- **No downstream LM claim:** A tokenizer's lower ID count does not prove higher language-model accuracy, medical reasoning, pretraining loss or downstream benchmark gains.

The historical P2 ~5% advantage was invalid. The corrected 2,000-term P2 result was approximately 3.8% worse than BioGPT. Do not headline the original number as a genuine gain.

## Useful saved metrics

```mermaid
flowchart LR
    A[Historical reports] --> B[Saved aggregate token totals]
    C[Frozen V4 reports] --> D[Per-document raw and Moses counts]
    E[Selection controls] --> F[Post-hoc ablation comparisons]
    B --> G[README tables]
    D --> G
    F --> G
    G --> H[Limitations and audit disclosure]
```

The results charts are **visual presentations of recorded outputs**. They are not evidence of retraining or re-encoding by themselves.
