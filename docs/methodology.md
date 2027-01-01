# Methodology and software map

The project uses two conceptually separate pipelines: **candidate discovery** determines which biomedical phrases might be useful; **tokenizer training** learns a complete subword vocabulary on a frozen PubMed/Wikipedia text mix. A small repository example does not regenerate the original large-corpus counts.

## 1. Preparing data

Historical corpora were normalized and cleaned before mining and tokenizer training. The original P3 training sample contained **1,946,904 cleaned lines**, approximately **1.99 GB**, and roughly **3.16% Wikipedia** in the mixed text. Final P3 construction required matching provenance hashes and consistent removal of structural markers from tokenizer training input. The complete data preparation is documented historically; the current repository does **not** independently reproduce every cleaning step from the raw original PubMed download.

## 2. Phrase mining

`src/biomed_tokenizer/mining/candidates.py` extracts contiguous one- to four-token sequences, excludes structural markers, rejects unusable candidates, and reconstructs supported hyphen/charge forms. It tracks candidate occurrence frequency and line-level dispersion. The historical counter performed singleton pruning at 200,000-line intervals, so results depend on identical corpus ordering and preprocessing. A simple run is provided in [`../scripts/build_candidates.py`](../scripts/build_candidates.py).

`mining/filters.py` implements support and stopword-edge statistical gates. `mining/features.py` exposes corrected domain-specificity, NPMI and segmentation-fragmentation calculations. Some full-scale quantities depend on original background counts and model outputs that are not stored in this public source tree. See [`ebm_ranker.md`](ebm_ranker.md).

## 3. Supervised phrase quality

P2 trained an **ExplainableBoostingRegressor** using 11 numeric/shape columns derived from occurrence/dispersion, specificity, NPMI, fragmentation and phrase structure. Training used 1,040 labeled examples and gave lower weight to low-agreement examples. The cleaned implementation lives in `ranking/ebm.py`; a complete historical refit and 5.48M-row scoring run have not been repeated in this repository.

## 4. SAVED and hybrid selection

For each eligible variant, the estimated savings proxy is

`SAVED = observed_frequency × (baseline_piece_count − 1)`.

In the historical STEP5 selector, a candidate enters the SAVED ranking only when its EBM score is **at least the median** among the 28,539 eligible forms; sorting is stable for ties. EBM ranking independently sorts all eligible forms by their EBM score. P3 first takes 70 SAVED-ranked variants, then takes 30 not-yet-selected EBM variants. This specific selection order and its hash are regression-tested against the archived STEP5 evidence.

These are **proxies for choosing phrases**, not guarantees of end-to-end token savings.

## 5. Tokenizer construction

`tokenizer/train.py` creates a **fresh SentencePiece Unigram** model with 42,000 vocabulary pieces, `character_coverage=0.9995`, byte fallback, eight structural markers represented by reserved controls, and 100 protected anchored multiword symbols. `tokenizer/encode.py` encodes structure markers explicitly where appropriate. The supplied training script also supports a **small local smoke-test mode**; it must not be treated as a replication of the historical production model.

## 6. Corrected measurement

`evaluation/benchmark.py` uses the exact same marker-stripped source text for each tokenizer, counts **every emitted ID**, and divides the total by whitespace-delimited word counts for *fertility*. MeSH fragmentation instead counts IDs per MeSH descriptor and is not the same denominator. Unicode/round-trip checks categorize reconstruction differences without implying universal losslessness.

## 7. Code, evidence and originality

The core ranking logic is grounded in the uploaded original P2/P3 scripts and saved STEP5 artifacts. These cleaned files are a portfolio presentation, not the only possible implementation of the historical workflow. The authoritative original models, large datasets and full benchmark outputs remain separate archival artifacts.
