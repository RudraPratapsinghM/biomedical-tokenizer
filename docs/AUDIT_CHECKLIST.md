# Audit and remake checklist

This is the primary checklist for converting the prototype into **your** final public GitHub project. There is no expectation to rerun expensive training just to tick these items.

## A. Scope and presentation
- [ ] Confirm the portfolio should cover tokenizer P1→P3 only; keep 347M language model a separately linked future project.
- [ ] Replace citation metadata and license copyright placeholder with your preferred name.
- [ ] Decide which `research_history/` scripts belong in public GitHub and which should remain private in Drive.
- [ ] Confirm numbered-variable coding style and no inline comments/docstrings in newly maintained code; historical originals remain unchanged as records.
- [ ] Review README benchmark figures and wording, particularly historical versus retrospective data.

## B. Actual software
- [ ] Run `python scripts/verify_release_artifacts.py` and inspect output.
- [ ] Run `python scripts/verify_provenance.py` and inspect output.
- [ ] Run `python examples/demo_production.py --text "patients with chronic inflammation"` on your computer.
- [ ] Run `python -m unittest discover -s tests -v` after a clean dependency installation.
- [ ] Review main EBM, SAVED, candidate-mining, tokenizer build and benchmark modules against original scripts.
- [ ] Confirm that `requirements.txt` and optional requirements install in a fresh Windows/Colab environment.

## C. Saved evidence
- [ ] Check the 1,040-row `P2_training_table_v3.tsv` for any private notes/labels before public distribution.
- [ ] Inspect `cv_summary.csv` and `cv_oof_predictions.tsv`; do **not** claim EBM ranked highest on every score.
- [ ] Cross-check the primary P3 historical report with corresponding model files and the original build manifest.
- [ ] Check V4 retrospective selected document collection and token count provenance.
- [ ] Keep post-hoc selection ablation results distinctly identified.
- [ ] Check Unicode normalization interpretation, negative results and known shortcomings.

## D. Rights, privacy, and GitHub readiness
- [ ] Confirm whether you can redistribute the trained SentencePiece binaries and selected phrase lists.
- [ ] Check PubMed, Wikipedia, MeSH and labeled data reuse/attribution separately from the MIT source-code license.
- [ ] Open a sample of Colab notebooks and original `.py` files to check for tokens, email addresses, student details or absolute paths before publication.
- [ ] Confirm Drive sharing permissions. The master TRANSFER folder was observed with link-based Viewer access; do not assume all archived content should be public.
- [ ] Remove code or outputs with secrets and avoid uploading full copyrighted corpora or raw subject metadata unnecessarily.
- [ ] Validate the final repo with `git status`, `git diff --cached --stat` and a public-page preview before pushing.

## E. Known tasks that can be skipped for the CV release
- [ ] **Optional**: rerun original ~43 GB preprocessing and ~1.99 GB tokenizer training.
- [ ] **Optional**: retrain 1,040-record EBM or independent PubMed bootstrap.
- [ ] **Future project**: separately train and evaluate ~347M-parameter language models.

**A completed audit is not a requirement to run the prototype privately. It is a requirement before describing it as an independently reproducible, publicly distributable research release.**
