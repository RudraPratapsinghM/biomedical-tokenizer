# Start here — Audit-first prototype repository

This is a **working prototype and evidence review package**, not a final public release. It combines the previously tested portfolio modules with verified original tokenizer artifacts, historical code, raw scoring reports, and recovered P2 model-development files.

**Five-minute audit**

1. Open [`README.md`](README.md) for the project, results, key distinctions and demo.
2. Open [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the pipeline and evidence-flow diagrams.
3. Run `python scripts/verify_release_artifacts.py` to check hashes, phrase lists and saved-result arithmetic.
4. Run `python examples/demo_production.py --text "patients with chronic inflammation"` for a real-model encoding demonstration (requires `sentencepiece`).
5. Run `python -m unittest discover -s tests -v` for the cleaned implementation's tests.
6. Use [`docs/ORIGINAL_SOURCES.md`](docs/ORIGINAL_SOURCES.md) to inspect the unmodified original programs.
7. Use [`docs/AUDIT_CHECKLIST.md`](docs/AUDIT_CHECKLIST.md) to accept, change or remove files before publishing.

**Status boundary:** File hashes and saved report arithmetic can be checked locally. The original 200,621-document experiment and the 1.95-million-line tokenizer training have **not** been rerun as part of this packaging task. EBM refitting requires InterpretML and has not been independently verified here.

**Source of truth:** `reports/PROVENANCE.csv` records the source archive, member name and SHA-256 of every archived file included here. If a historical script conflicts with cleaned code, treat that as a review item rather than quietly assuming the rewrite is authoritative.
