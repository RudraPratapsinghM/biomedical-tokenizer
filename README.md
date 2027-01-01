# Biomedical Tokenizer

A 42,000-piece SentencePiece Unigram tokenizer for biomedical English, trained with 100 multiword phrases chosen from PubMed data (for example, `patients with` becomes one token).

On 200,621 PubMed documents it produced **1.108% fewer tokens than BioGPT's tokenizer**. On a separate set of 2,000 October 2026 abstracts the gain was **0.271%** on raw text. These are token-count results only; no language model has been trained to test downstream quality.

The repository contains the trained model, the phrase mining and ranking code, the saved benchmark results, and the original research scripts.

![Project pipeline](assets/diagrams/pipeline.png)

## At a glance

| Component | Verified recorded detail |
|---|---|
| Historical extracted phrase candidates | ~28.78 million |
| Candidate pool after support filtering | ~5.48 million |
| EBM model-comparison labeled records | 1,040 |
| P3 tokenizer | 42,000-piece Unigram, byte fallback |
| Selected phrases | 70 SAVED-ranked + 30 distinct EBM-ranked |
| Final model ID | `HYBRID70_30_FULL` |
| Main historical exploratory test | 200,621 PubMed documents |
| Main exploratory P3 advantage over BioGPT | **1.108% fewer token IDs** |
| Retrospective frozen October cohort | 2,000 PubMed abstracts |
| Raw-text P3 advantage over BioGPT on this cohort | **0.2713% fewer token IDs** |

## Key benchmark results

**Historical development-informed evaluation — 200,621 PubMed documents**

| Tokenizer | Recorded token IDs | Tokens per whitespace-delimited word |
|---|---:|---:|
| **P3 HYBRID70_30** | **54,916,427** | **1.121117** |
| BioGPT | 55,531,643 | 1.133677 |
| Plain P2_v2 | 55,727,910 | 1.137684 |

P3 emitted **615,216 fewer IDs than BioGPT** on this dataset. The dataset was examined during development, so these numbers are **exploratory**, not independent confirmation.

**Retrospective frozen October 20–26, 2026 cohort — primary raw-text protocol**

| Tokenizer / selection | Recorded token IDs |
|---|---:|
| **P3 HYBRID70_30** | **675,333** |
| FREQUENCY100 | 676,809 |
| BioGPT | 677,170 |
| RANDOM100 | 681,722 |
| Plain P2_v2 | 682,027 |

The **0.2713% reduction versus BioGPT** was measured on an independently frozen but **retrospectively collected** cohort. The RANDOM100 and FREQUENCY100 comparisons were evaluated **post hoc**. Raw-text and Moses-style results must not be mixed. See [`docs/EVIDENCE_AND_CLAIMS.md`](docs/EVIDENCE_AND_CLAIMS.md).

![Frozen October cohort token counts](results/figures/october_raw_token_counts.png)

## How it works

1. Prepare PubMed documents and a supplementary Wikipedia component for tokenizer training; mine candidate 1–4-word expressions from the biomedical corpus.
2. Apply frequency, dispersion, phrase-quality and fragmentation filters and construct corrected statistical features.
3. Train an **Explainable Boosting Machine (EBM)** on labeled examples; use its score to identify medically relevant candidates.
4. Rank eligible phrases using **SAVED**, estimated frequency × the number of baseline token boundaries eliminated; select 70 SAVED and 30 distinct EBM candidates.
5. Train a new 42K SentencePiece Unigram model with boundary-anchored multiword phrases, byte fallback and reserved document markers.
6. Evaluate fairly: remove document markers consistently for text benchmarks and count **every emitted token ID**, including standalone `▁` pieces.

The original candidate table and ranked lists used for deterministic selection verification are included under `evidence/selection/`; the approved P3 model is under `models/p3_42k/`.

## Project history and correction

| Phase | Main approach | Outcome |
|---|---|---|
| P1 (June 2026) | Manual protection of 236 medical expressions | Useful prototype; term-preservation benchmark was self-grading and baselines unmatched |
| P2 (September–October 2026) | Large candidate pool, domain and NPMI features, supervised ranking; initial 2,000-term injection | Real automation; early ~5% superiority claim was invalidated by the October 24 counting audit |
| P2_v2 (October 24, 2026) | Matched clean no-injection baseline and repaired benchmark | Demonstrated that the 2,000-term P2 injection was worse than BioGPT by ~3.8% on the corrected test |
| P3 (October 25–26, 2026) | Exactly 100 protected multiword phrases, 70 SAVED + 30 EBM | Selected production tokenizer; modest but measured PubMed token-count gains |

Important limitations: P3 does **not** beat BioGPT for every case. It uses more pieces for lowercased MeSH descriptors and some non-Latin-script text. Zero unknown IDs in selected tests does not mean every input round-trips byte-for-byte, and **no downstream language-model advantage has yet been established**.

## Quick start (local model included)

```bash
python -m pip install -r requirements.txt
python scripts/verify_release_artifacts.py
python examples/demo_production.py --text "patients with chronic inflammatory disease"
python -m unittest discover -s tests -v
```

The normal demo loads the **actual historical 42K P3 tokenizer**, not a toy model. You can also inspect the matched P2_v2 tokenizer under `models/p2_v2_42k/`.

To regenerate the selected phrase list from archived STEP5 evidence:

```bash
python scripts/reproduce_selection.py --output .artifacts/approved_terms_regenerated.txt
```

The original full corpus is deliberately excluded. Training a new 42K model needs the original ~1.99 GB frozen sample, correct input hashes, SentencePiece settings and significant CPU time. Do **not** infer full-scale reproducibility merely from the quick start.

## Repository map

| Directory | Purpose |
|---|---|
| `src/biomed_tokenizer/` | Cleaned reusable code from the earlier portfolio stages |
| `scripts/` | Command-line entry points and release artifact verification |
| `examples/` | Small example and real trained-tokenizer demo |
| `models/p3_42k/` | Approved historical production model, vocabulary, 100 terms, manifest |
| `models/p2_v2_42k/` | Matched no-injection tokenizer |
| `data/ebm/` | Recovered 1,040-record labeled EBM tables |
| `evidence/` | Original JSON/CSV/TSV research outputs and comparisons |
| `research_history/original_scripts/` | Archived original experimental Python and notebook implementations, untouched |
| `research_history/alternate_versions/` | Distinct original files with conflicting names; retained for audit |
| `research_history/colab_notebooks/` | Selected project-specific Colab notebooks |
| `results/figures/` | Historical benchmark visualizations |
| `docs/` | Architecture, claims, data rights, source mapping, limitations |
| `reports/PROVENANCE.csv` | Every archived file's original ZIP member path and SHA-256 |

## Data and licence

The code is under the [MIT License](LICENSE). That licence does not cover PubMed, Wikipedia or MeSH content, or the BioGPT tokenizer, which keep their own terms. The training corpus is not included. See [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).

## Author

Rudra Pratap Singh ([@RudraPratapsinghM](https://github.com/RudraPratapsinghM))
