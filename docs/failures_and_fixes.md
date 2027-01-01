# Important failures and corrections

Failures are retained here because they materially changed the engineering decisions. Numbers from invalidated comparisons should not be cited as final improvements.

| Stage | Issue | Effect | Correction / decision |
|---|---|---|---|
| P1 | Injected phrases were also the terms in the preservation test | Circular evidence of term preservation | Use independent external MeSH terminology and broader text tests |
| P1 | Comparison corpus formats were not matched | Cannot attribute a difference solely to phrase injection | Adopt matched training and evaluation controls |
| P2 ranking | Rare-domain features rewarded extreme rarity | High-ranked lists could contain phrases too uncommon to save many tokens | Correct specificity calculations, apply support filters and combine with SAVED ranking |
| P2 ranking | Earlier feature formulas, including domain specificity and NPMI, had errors | Superseded ML ranking versions were not authoritative | Use the corrected domain-specificity and NPMI implementations |
| P2 injection | 2,000 bare single words occupied useful vocabulary and sometimes matched mid-word | Worse general segmentation and displacement of common pieces | Switch to a smaller protected set of anchored multiword expressions |
| P2 benchmark | Structural document markers were not compared fairly | Artificially favored the experimental tokenizer | Remove markers consistently for all models |
| P2 benchmark | Real emitted IDs, including standalone `▁`, were omitted | Token count and reported improvement were understated | Count every emitted ID without exception |
| P2 corrected result | Original ~5% improvement vanished on 24 October 2026 | Old result could not support the claimed win | Report corrected P2 as ~3.8% worse than BioGPT; use plain P2_v2 as control |
| Coverage experiment | A promising configuration emitted 130,000+ unknowns in its evaluation | Efficient average segmentation did not mean adequate coverage | Require 256-way byte fallback in accepted models |
| Unicode audit | 423 raw-text round-trip mismatches | Text normalization and whitespace remain relevant to reconstruction | Categorize NFKC/whitespace/invisible-character differences; avoid absolute losslessness claims |
| P3 comparative analysis | Gains differed across corpus conditions and MeSH case transforms | No uniform winner | Disclose lowercased MeSH and non-Latin limitations |

For the broader historical failure log, see the original private project archive. This curated table is sufficient to interpret the final published benchmark numbers.
