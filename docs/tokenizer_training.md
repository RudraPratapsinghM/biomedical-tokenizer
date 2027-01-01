# P3 tokenizer training and encoding

## What this implementation contains

The Stage 4 implementation ports the historical full-build SentencePiece settings and the historical `manual_encode_wrapper.py` structural-marker handling into `src/biomed_tokenizer/tokenizer/`. It does not reproduce the full historical training run or historical benchmark numbers in this repository.

The final P3 model is **42,000-piece SentencePiece Unigram** with **100 approved multiword expressions** protected as user-defined symbols. It was trained afresh rather than extended from a previous tokenizer. Each protected phrase uses the SentencePiece word-boundary symbol `▁` before each constituent word, for example `patients with` becomes `▁patients▁with`. This limits unintended matches inside unrelated words.

The recipe is in [`../configs/p3_42k.json`](../configs/p3_42k.json). It specifies character coverage `0.9995`, byte fallback, initial seed vocabulary size `1,000,000`, shrinking factor `0.75`, the eight document-structure control markers and `<s>`, `</s>`. The eight structural markers are control tokens, not ordinary text pieces.

## Required full-build inputs

- Frozen ~1.99 GB PubMed/Wikipedia mixed source corpus, from the original private archive, not distributed here.
- The exact `approved_100_terms.txt` list in `examples/` or the equivalent approved original.
- Optional frozen source and marker-free SHA-256 checks from the historical run.
- A suitably provisioned machine for the original-scale training.

The approved list has SHA-256 `788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93`, computed over the UTF-8 encoding of terms joined by single newline characters **without a trailing newline**.

## Full-size training command

Run from the repository root after installing dependencies:

```bash
python scripts/train_tokenizer.py \
  --source /path/to/corpus_train_sample_mixed_with_wiki.txt \
  --clean-input /path/to/marker_free_train.txt \
  --terms examples/approved_100_terms.txt \
  --config configs/p3_42k.json \
  --prefix /path/to/output/tokenizer \
  --expected-source-sha256 e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056 \
  --expected-clean-sha256 dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5 \
  --expected-lines 1946904 \
  --expected-terms-sha256 788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93
```

The command rejects an existing output model instead of overwriting it. On success, it writes `tokenizer.model`, `tokenizer.vocab`, and a JSON manifest. The full corpus is not bundled and this command has **not** been executed on the historical full-scale input in the cleaned repository.

## Small local smoke test

The `--demo` flag switches to a reduced vocabulary ceiling (512 pieces) and relaxes the strict vocabulary limit. That mode is for testing program operation, **not** for reproducing the P3 model or its benchmark. Use a permitted sample text and a small multiword phrase list:

```bash
python scripts/train_tokenizer.py --source /path/to/sample.txt --terms /path/to/two_phrases.txt --prefix /tmp/test_tokenizer --demo
python scripts/encode_text.py --model /tmp/test_tokenizer.model --text '<|title|>patients with diabetes<|abstract|>this study was to evaluate disease'
```

## Reserved markers

The original implementation explicitly split text around the following eight markers: `<|title|>`, `<|abstract|>`, `<|translated|>`, `<|background|>`, `<|methods|>`, `<|results|>`, `<|conclusions|>`, `<|endoftext|>`. The `manual_encode` function emits their corresponding reserved IDs directly and runs ordinary SentencePiece encoding only on the surrounding text.

By design, the historical `manual_decode` used plain SentencePiece decoding, which does **not** reconstruct the control markers. The cleaned decoder defaults to that same behavior. An optional `restore_markers=True` mode reinserts the detected reserved marker strings, but it is a convenience representation rather than a guarantee of byte-identical input reconstruction.

For benchmark comparisons, use the separate marker-stripped input protocol and count **all** emitted IDs, including standalone `▁`. Stage 5 will implement this evaluation layer.

## Verification status

The Stage 4 repository includes unit tests for the approved term hash, marker removal, marker-aware encoding, training arguments, corruption checks and overwrite prevention. A separate tiny-corpus SentencePiece Unigram model was actually trained and encoded successfully as a software smoke test. This small smoke test is not evidence of historical full-corpus reproduction or tokenizer performance.
