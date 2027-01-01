# How to run the portfolio implementation

This repository has **two reproducibility levels**:

1. **Locally executable checks**: regenerate selected phrase lists from an archived 28,539-form STEP5 table, run candidate mining on a small example, and execute unit tests. These do not require the original 43 GB corpus.
2. **Historical full-scale experiments**: obtain the correct original corpus, candidate-pool tables, model artifacts and exact manifests separately. The public repository does not claim a fresh full rerun of these computations.

## Python and package requirements

Use a supported CPython version with package wheels for your operating system. The Stage 6 local verification used Python in this environment and the following installed versions: **SentencePiece 0.2.1, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0**. InterpretML was not installed, so a **real EBM refit has not been smoke-tested**. See `requirements.txt` for portable package names; these tested versions are not a promise of universal compatibility across systems.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The automated tests are based on `unittest`. The archived STEP5 candidate table is bundled solely for deterministic selection-regression checks and is small compared with the original source corpora.

## Verified local entry points

From the repository root:

```bash
python scripts/reproduce_selection.py --output examples/approved_100_terms.txt
python scripts/build_candidates.py --corpus examples/sample_corpus.txt --out .artifacts/demo_candidates.tsv
python -m unittest discover -s tests -v
```

The selection reproduction is expected to report **100 phrases**, SHA-256 `788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93`. Its input is the archived `tests/fixtures/eligible_terms.tsv`, not a new EBM inference pass. The candidate extractor produces a small example TSV; its row count is not expected to match historical corpus-scale counts.

## Optional small tokenizer demonstration

The full 100-phrase recipe is at `configs/p3_42k.json`. For a functional smoke test on your own adequately sized text input use `--demo`, which deliberately reduces the vocabulary size and relaxes the hard vocabulary limit. The mini-model is **not the approved production 42K tokenizer**:

```bash
python scripts/train_tokenizer.py --source examples/sample_corpus.txt --terms examples/approved_100_terms.txt --prefix .artifacts/demo_p3 --demo
python scripts/encode_text.py --model .artifacts/demo_p3.model --text 'patients with chronic inflammatory disease'
python scripts/run_evaluation.py --documents examples/sample_corpus.txt --p3 .artifacts/demo_p3.model --output .artifacts/demo_eval.json
```

Small-corpus SentencePiece training may require more variety or repetitions than `examples/sample_corpus.txt`, depending on your platform and trainer settings. A demonstration verifies that modules execute; do not use its metrics in the README benchmark section.

## Full-scale files and caveats

For historical reconstruction, preserve model binaries and exact source hashes, frozen document ordering, structural-marker rules, byte fallback, the original 1,946,904-line P3 training sample, and the equivalent raw/Moses input selection. `run_evaluation.py` accepts `--plain`, `--mesh` and `--biogpt`; the BioGPT flag additionally requires Hugging Face Transformers and may download Microsoft model assets. The CLI emits its own model/file provenance hashes. An EBM model serialized using Python pickle must be loaded only from a trusted local file.

Do not treat a successful unit-test result as equivalent to rerunning 200,621 documents, independently validating the bootstrap procedure, or retraining a 42K production tokenizer. Those are different verification levels.
