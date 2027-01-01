# Source recovery — updated after three collection ZIPs

The earlier recovery checklist was **superseded** by the current uploaded PC, evidence and Drive master collections. Previously missing core items are now found and included in the prototype:

- `ALL_labeling_sample_combined_v2.tsv` — 1,040 records, in `data/ebm/`.
- `P2_training_table_v3.tsv` — 1,040 records, in `data/ebm/`.
- `cv_summary.csv` — eight model-comparison rows, in `evidence/ebm/`.
- `cv_oof_predictions.tsv` — 1,040 OOF prediction rows, in `evidence/ebm/`.
- `P2_FINAL_tokenizer_build_v2.ipynb` — in `research_history/original_scripts/10_p2_final_build_and_test_suite/` and `research_history/colab_notebooks/`.
- `P2_VANILLA_tokenizer_build_LOCAL.py` — in the historical P2 final build folder.
- Original P3 training/evaluation scripts, models, manifests and recent benchmark files — included as referenced throughout the README.

Still potentially unavailable as exact stand-alone filenames: `COUNT_wiki_word_freqs.py`, `P2_VANILLA_tokenizer_build.py` without `_LOCAL`, and a frozen original EBM estimator artifact with independently verified equality to a refit. These are **not blockers** for an undergraduate CV-ready tokenizer repository.

See `docs/PROTOTYPE_STATUS.md` for remaining gaps, `docs/ORIGINAL_SOURCES.md` for original code, and `reports/PROVENANCE.csv` for exact source archive member paths.
