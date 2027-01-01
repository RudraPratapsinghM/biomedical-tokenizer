# Final portfolio repository checklist

## Implemented and verified here

- [x] Source modules for candidate mining and corrected feature calculations.
- [x] SAVED/EBM ranking interfaces, deterministic 70/30 selection and approved SHA-256 check.
- [x] Fresh SentencePiece training and marker-aware encoding modules.
- [x] Correct all-emitted-ID benchmark, MeSH and Unicode audit modules.
- [x] Small candidate-data example and original STEP5 regression fixture.
- [x] README quick start, methodology, project history, experiment notes and failure log.
- [x] Three historical results figures and a pipeline diagram.
- [x] Run repository unit tests and a local demonstration.

## Required before public GitHub release

- [ ] Choose and add an explicit **source-code LICENSE** (owner decision).
- [ ] Review rights of derived STEP5 candidate table, historical terms, corpus and all linked models.
- [ ] Confirm no personal metadata, private file paths, credentials or unapproved public Drive links appear in tracked files.
- [ ] Fresh-install test of `requirements.txt` on the target machine.
- [ ] Optional: test a real InterpretML EBM fit and pretrained BioGPT download in a suitable environment.
- [ ] Optional: match final production `.model` SHA and manifest from Drive when publishing the model.
- [ ] Push completed files to your GitHub account after review.

## Not required for the CV portfolio

- Retraining the original 42K production model on the complete corpus.
- Recomputing all historical PubMed, MeSH and bootstrap experiments.
- Developing a separate 347M-parameter language model.

**Historical limitations:** The 200,621-document comparison is exploratory and development-informed. The 2,000-document October cohort is frozen but retrospective; its selection-control comparisons are post-hoc. Lowercased MeSH and non-Latin examples remain documented weaknesses. Full-scale SAVED100-vs-EBM100 outcomes are not confirmed.
