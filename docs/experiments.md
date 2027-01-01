# Experiments and outcomes

All values in this document are **historical reported results** unless identified as repository tests. Local unit tests and demonstrations establish software behavior, not benchmark generalization. **Lower is better** for fertility and emitted token counts.

## Historical PubMed comparison (development-informed)

The 200,621-document PubMed set was examined during tokenizer development; it should not be called a blind final test.

| Tokenizer | Fertility (tokens / whitespace word) | Reported total emitted IDs |
|---|---:|---:|
| P3 HYBRID70_30 42K | **1.121117** | **54,916,427** |
| BioGPT | 1.133677 | 55,531,643 |
| Plain P2_v2 42K | 1.137684 | 55,727,910 |

The recorded P3 saving against BioGPT was **615,216 IDs**, **1.1079%** (paired document bootstrap 95% CI: **1.0906%–1.1241%**, conditional on this examined collection). The reported plain-baseline saving was 1.456%. The exact counts listed above originate from archived report figures rather than a fresh model run here.

## Other PubMed collections

| Collection | Documents | Protocol | P3 fertility | BioGPT fertility | P3 relative saving |
|---|---:|---|---:|---:|---:|
| Earlier 2026 exploratory | 4,985 | Historical protocol | 1.156460 | 1.169388 | 1.1055% |
| October 20–26 frozen cohort | 2,000 | **Raw-text primary** | 1.398205 | 1.402008 | **0.2713%** |
| Same October cohort | 2,000 | Moses-style sensitivity | 1.167610 | 1.177723 | 0.8587% |

The October sample was **frozen before evaluation**, but assembled retrospectively. Its raw-text totals were P3 **675,333** and BioGPT **677,170** IDs. The reported paired bootstrap 95% CI was **0.1359%–0.4122%**. An exhaustive contamination exclusion against the full original corpus was not established. Changing text preprocessing also changes the fertility denominator; do not compare absolute fertility across raw and Moses-style conditions as if identical inputs were used.

## Terminology, reconstruction and Unicode

The MeSH evaluation used **27,455 descriptors**:

| MeSH condition | P3 tokens/descriptor | BioGPT tokens/descriptor | Outcome |
|---|---:|---:|---|
| Original case | 3.8589 | 3.8785 | P3 slightly fewer IDs |
| Lowercase | 3.2792 | **3.1848** | BioGPT fewer IDs |

The 14,985-document raw-text reconstruction audit found **423** discrepancies: **396** NFKC-equivalent, **16** NFKC plus whitespace changes, and **11** invisible formatting character removal. P3 and plain P2_v2 agreed on decoded output in the audited documents, with no P3-specific reconstruction regressions. This does not prove perfect byte-for-byte text preservation in all Unicode conditions. In the original targeted non-Latin-containing evaluation, BioGPT had lower fertility.

## Vocabulary-size scaling

| Vocabulary | Hybrid fertility | Plain fertility | Reported hybrid reduction |
|---|---:|---:|---:|
| 42K | 1.121117 | 1.137684 | 1.456% |
| 48K | 1.112698 | 1.129487 | 1.486% |
| 64K | 1.098392 | 1.115569 | 1.540% |

These were matched historical variants, not three independent blind evaluations. 42K HYBRID70_30 remains the selected model.

## Selection controls on the October cohort

| Tokenizer | Raw emitted IDs |
|---|---:|
| **P3 HYBRID70_30** | **675,333** |
| FREQUENCY100 | 676,809 |
| BioGPT | 677,170 |
| RANDOM100 | 681,722 |
| Plain P2_v2 | 682,027 |

These RANDOM100/FREQUENCY100 comparisons were conducted **post-hoc** against the already examined frozen cohort. They support the phrase-selection hypothesis but do not constitute a separate prospective result.

## Incomplete comparisons

Full-scale **SAVED100 versus EBM100** 42K ablations had scripts prepared, but final trained-model and benchmark outcomes were not established in the supplied project status. Do not claim the hybrid method outperforms each constituent selection strategy on a complete matched run. Likewise, downstream decoder-only language-model performance has **not** been measured by this repository.

## Tables and figures

[`../results/benchmark_summary.csv`](../results/benchmark_summary.csv) and [`../results/ablation_results.csv`](../results/ablation_results.csv) summarize selected historical outcomes. [`../results/figures/`](../results/figures/) contains visualization files generated from those tables and the reported scaling results; they are not new experiment outputs.
