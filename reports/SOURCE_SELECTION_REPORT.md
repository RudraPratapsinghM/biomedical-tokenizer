# Collection selection and source report

Source ZIPs inspected:

- `Biomedical_Tokenizer_SOURCE_COLLECTION.zip` (original PC/Drive source collector)
- `Biomedical_Tokenizer_EVIDENCE_COLLECTION.zip` (original research evidence)
- `Biomedical_Tokenizer_MASTER_COLLECTION.zip` (Drive Colab and model artifacts)
- Previous Stage 6 cleaned repository ZIP (module baseline)

**Imported files by archive:** {'stage6_cleaned_repository': 76, 'evidence_collection': 26, 'master_collection': 27, 'source_collection': 116}.

**Included:** verified production P3 model, P2_v2 model, original labels and CV scores, STEP5 candidate rankings, main experiment JSON outputs, 42K/48K/64K study results, decoding and marker reports, historical sources in 10 research phases, selected P2 Colab notebooks, and Stage 6 clean Python API.

**Not imported:** entire corpora, massive candidate-pool TSVs, unrelated notebooks/projects, most training checkpoints, unknown pickles and wholesale raw evidence logs.

**Filename collisions:** 41 distinct alternate historical script versions were retained under `research_history/alternate_versions/`; they must be checked by a human before another code rewrite.

**Missing desired named historical entry points in scanned category:** 0. This is not proof a file is absent from all possible historical sources.

