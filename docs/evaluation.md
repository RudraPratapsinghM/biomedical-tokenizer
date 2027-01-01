# Evaluation pipeline (Stage 5)

This folder contains a compact implementation of the **corrected P3 benchmark accounting** and its diagnostic audits. It follows the original October 2026 benchmark design. It does not claim to have rerun the historical full-corpus experiments.

## What is compared

- `P3`: a SentencePiece HYBRID70_30 model.
- `P2_v2`: optional matched SentencePiece no-injection control.
- `BioGPT`: optional Hugging Face `microsoft/biogpt` tokenizer, loaded using `AutoTokenizer.from_pretrained(..., use_fast=True)`.

Every model receives the **same text** after removing the eight structural markers and collapsing whitespace. SentencePiece is encoded with `encode(texts, out_type=int)`. BioGPT is encoded with `add_special_tokens=False`, `truncation=False`, `padding=False`, and `return_attention_mask=False`.

The token count is **the length of the complete returned ID sequence**. This intentionally includes standalone `▁` pieces, byte-fallback pieces, and other emitted IDs. This rule corrects the historical P2 counting error.

Document fertility = `sum(all emitted document token IDs) / sum(whitespace-delimited words)`. The denominator is calculated from the exact cleaned text fed to all compared tokenizers, not from another preprocessing version. Token reduction relative to a matched baseline = `100 * (1 - P3_total_ids / baseline_total_ids)`.

## CLI

Install dependencies appropriate to your model. SentencePiece is required, and comparing with BioGPT additionally requires `transformers` and its supported runtime dependencies. The provided `requirements.txt` contains the core pipeline dependencies and does not bundle the remote BioGPT model.

For a local small smoke test (model paths are illustrative):

```bash
python scripts/run_evaluation.py \
  --documents examples/sample_corpus.txt \
  --p3 /path/to/tokenizer.model \
  --output /path/to/evaluation_report.json
```

To evaluate the historical three-way design, with the already-trained original model artifacts and original cohort:

```bash
python scripts/run_evaluation.py \
  --documents /path/to/full_corpus_heldout.txt \
  --p3 /path/to/HYBRID70_30_FULL/tokenizer.model \
  --plain /path/to/P2_v2_tokenizer/tokenizer.model \
  --mesh /path/to/mesh_full_descriptors.tsv \
  --biogpt \
  --output /path/to/new_benchmark_report.json
```

A `.tsv` document input is also supported if it has `title_tok` and `abstract_tok` columns. Use `--title-col` and `--abstract-col` for alternate headers. `--limit` may be used for smoke tests; restricted runs must **not** be presented as historical full evaluations.

The output includes input/model SHA-256 values, document counts, fertility, unknown IDs, MeSH scores (if provided), per-model Unicode grouping, matched-document win/tie/loss counts, and an optional short SentencePiece round-trip audit. `--audit-limit 0` disables that audit. A target output file is never silently overwritten.

## MeSH and Unicode details

MeSH fragmentation is `total emitted IDs / number of descriptors`; original-case descriptors and a fully lowercased copy are evaluated separately. This is **not** a whitespace-word fertility measure.

Unicode groups follow the earlier diagnostic heuristic: ASCII-only; non-ASCII without non-Latin letters; non-ASCII with some non-Latin letters; and documents with at least 25% non-Latin alphabetic characters. This is a heuristic diagnostic split, not a universal linguistic classification.

The round-trip classifier distinguishes exact reconstruction, NFKC equivalence, NFKC/whitespace equivalence, removal of invisible Unicode formatting characters, and remaining unclassified changes. It is a diagnostic, not proof of universal losslessness. No-byte-unknown findings do **not** mean all text round-trips exactly.

## Scope and verification status

Stage 5 software tests verify all-ID counting, the external tokenizer's no-special-token settings, common input file formats, MeSH mean accounting, matched comparison percentages, Unicode grouping, and reconstruction classification. A locally trained **tiny demo SentencePiece model** was successfully evaluated with the CLI. These checks are distinct from a historical P3 benchmark reproduction.

The 200,621-document historical collection, 4,985-document exploratory set, and 2,000-document retrospective frozen cohort have **not been rerun in Stage 5**. Their reported measurements remain in `results/benchmark_summary.csv` and the main README, labeled by cohort and protocol. Reproducing them requires their actual original models, data, text preparation rules, and provenance-verified evaluation inputs.

The CLI currently loads all requested documents into memory and evaluates them in batches. Large corpora may require substantial RAM; this is a portfolio reproduction tool, not a streaming distributed benchmark platform. The original benchmark also used signature-checked cached per-document counts; this module deliberately recomputes counts rather than accepting a potentially stale cache.
