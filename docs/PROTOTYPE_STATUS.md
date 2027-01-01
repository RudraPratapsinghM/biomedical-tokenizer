# Prototype status, known gaps, and decisions

**Source base:** This prototype preserves the cleaned Stage 6 modules, then copies specific model and evidence artifacts from three uploaded collection ZIPs. It also links to Google Drive directories. It is a development checkpoint, not final publication.

## Previously missing materials now located

- `ALL_labeling_sample_combined_v2.tsv`: 1,040 records. 
- `P2_training_table_v3.tsv`: 1,040 records with aggregate label and agreement features.
- `cv_summary.csv`: eight comparison rows, including EBM, RF and XGBoost.
- `cv_oof_predictions.tsv`: 1,040 out-of-fold prediction rows.
- `P2_FINAL_tokenizer_build_v2.ipynb`: located in collector and Google Drive Colab notebook set.
- `P2_VANILLA_tokenizer_build_LOCAL.py`: recovered in PC source collection.
- V4 retrospective scripts and original full-scale P3 build scripts: recovered.

## Items not established here

- The original entire 43 GB corpus has not been included or rerun.
- An exact standalone `COUNT_wiki_word_freqs.py` file was not identified in the selected source set; `BUILD_word_freqs_mixed.py` and other preprocessing scripts exist.
- A standalone `P2_VANILLA_tokenizer_build.py` without `_LOCAL` was not established in selected sources; the local version is recovered.
- A frozen complete EBM pickle with verified retrain equivalence has **not** been accepted as a production artifact here.
- Full-scale head-to-head SAVED100 and EBM100 benchmarking results are **not** claimed; training artifacts alone do not prove completed scoring.
- Public-redistribution rights for derived labels, MeSH terms, full model and original scripts require review.
- The LM 347M code is present in Drive and the master collector, but intentionally omitted from the public-facing tokenizer project.

## Artifacts intentionally excluded

- Entire PubMed/Wikipedia corpora and multi-gigabyte intermediate TSV files.
- Unrelated Colab notebooks gathered by the broad master collector (such as coursework or other projects).
- Most experimental tokenizer sweeps and duplicate output binaries.
- Intermediate logs or historical reports with little value for a reviewer.
- Serialized unknown Python pickles. Never unpickle untrusted files merely to inspect them.

## Important implementation boundary

Source cleanup tests verify a subset of observed behaviors and archived phrase-list selection. They do not prove that the rewritten `src/` modules are exact end-to-end replacements for every historical Colab script. Use `research_history/` and `reports/PROVENANCE.csv` for cross-checks.
