# Original research code — review map

The previous Stage 6 `src/biomed_tokenizer/` contains the **rewritten portfolio implementation**. This prototype additionally includes selected **original experimental programs** under `research_history/original_scripts/`, organized by research stage. Those historical programs have not been rewritten to the current preferred numbered-variable style; they are preserved as supplied so differences can be audited.

| Research folder | Key original entry points | What to inspect |
|---|---|---|
| `01_corpus_preparation` | `biomedical_preprocess_pipeline.py`, `build_mixed_training_sample.py`, `split_heldout.py` | Dataset normalization, PubMed/Wikipedia combination, training/heldout split |
| `02_candidate_mining_and_features` | `ML_P2.1.0_candidates.py` through `ML_P2.1.5_fragmentation.py`, corrected NPMI and domain patch | Phrase mining, domain and NPMI formula revisions |
| `03_ebm_ranking_and_selection` | `ML_01_cv_compare.py`, `ML_02_score_pool.py`, `train_ml_ranker.py`, STEP5 injection test | EBM label processing, model comparison, ranking methods |
| `04_baseline_and_benchmark_corrections` | `CONTROL_zero_injection_v2.py`, `FINAL_EVALUATION_v2.py`, marker encoding | October 24 counting repair and matched baseline |
| `05_final_P3_selection_and_training` | `colab_HYBRID70_30_FULL_BUILD_AND_COMPARE.py`, P3 build | Exact 42K P3 recipe and final comparison |
| `06_evaluation_and_validation` | V4 retrospective cohort script, normalization audit, final audit | Data selection, validation protocol, Unicode and reconstruction checks |
| `07_ablations_and_controls` | RANDOM/FREQUENCY build, SAVED/EBM experiments, parameter sweeps | Selection sensitivity and matched control build recipes |
| `08_historical_failure_reproduction` | injection sweeps and morphology | Historical negative results; superseded code |
| `09_historical_oct24_controls` | midword matching and standalone boundary attribution | Why early reported gains were invalid |
| `10_p2_final_build_and_test_suite` | P2 final build notebook, `01`–`06` evaluation scripts | Historical full test suite and late P2 builds |

`research_history/colab_notebooks/` includes selected P2 notebooks recovered from the Google Drive master collection, including `P2_FINAL_tokenizer_build_v2.ipynb`. Non-project Colab notebooks were intentionally excluded. Some original names map to **different files**: the alternate versions are retained under `research_history/alternate_versions/`. Review these before selecting an authoritative source for any further rewrite.

## Specific review targets

1. Compare the EBM feature definitions in `src/biomed_tokenizer/ranking/ebm.py` with original `ML_01_cv_compare.py`, `ML_02_score_pool.py` and the recovered 1,040-row v3 training table.
2. Compare `src/biomed_tokenizer/ranking/saved.py` against original `colab_STEP5_multiword_injection_test.py`; preserve the **median EBM-score gate** and tie ordering.
3. Compare `src/biomed_tokenizer/tokenizer/train.py` against `colab_HYBRID70_30_FULL_BUILD_AND_COMPARE.py`, including eight structure markers, byte fallback and symbol protection.
4. Compare `src/biomed_tokenizer/evaluation/benchmark.py` against `FINAL_EVALUATION_v2.py` and the P3 audit to ensure **all emitted IDs are counted**.
5. Compare original V4 retrospective collection and scoring documents against the frozen manifest before claiming independence.

Every historical file brought into the prototype has a member path and content SHA-256 in `reports/PROVENANCE.csv`.
