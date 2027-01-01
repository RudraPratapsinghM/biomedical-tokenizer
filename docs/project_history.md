# Project history: P1 → P2 → P3

This document describes the historical project, not a new end-to-end reproduction. The accompanying source code is a cleaned portfolio implementation; recorded numeric findings come from the original experiment archive and project reports.

## P1: manual medical terms (June 2026)

The first approach supplied **236 manually chosen biomedical terms** as protected SentencePiece vocabulary additions. It showed how special treatment of domain expressions could change segmentation, but its favorable term-preservation result was not a meaningful out-of-sample test: the evaluated list reused the injected terms. The comparison tokenizer also used an unmatched training format. P1 is presented as the motivating exploration, **not** a validated superior model.

## P2: automatic candidate discovery (September–October 2026)

P2 replaced manual selection with a corpus-driven pipeline: extract up to four-token combinations, filter low-quality/low-support items, compute statistical and biomedical features, train an Explainable Boosting Machine on **1,040** labeled records (LLM-assisted annotation with corrections), and rank a large candidate pool. Approximately **28.8 million** candidates were extracted and about **5.48 million** remained after support filtering.

The original version injected **2,000** high-ranked expressions. Early reporting suggested an advantage of approximately **5%** over BioGPT. On **24 October 2026**, an accounting audit found two material comparison errors: inconsistent inclusion of structural document markers, and excluded real emitted token IDs (including a standalone SentencePiece word-boundary piece). When corrected, the 2,000-term P2 tokenizer was **approximately 3.8% less token-efficient than BioGPT**. These superseded claims are not represented as valid results.

The corrected plain **P2_v2** 42K Unigram model became the matched no-injection baseline. Investigation also highlighted harms from injecting bare single words, including mid-word matches and vocabulary displacement.

## P3: hybrid ranking and fresh 42K training (25–26 October 2026)

The final strategy reduced injection to **100 distinct multiword phrases**: the first 70 selected by estimated SAVED token reductions (after EBM-median eligibility gating), plus 30 distinct candidates from an EBM biomedical-quality ranking. Each protected phrase was encoded as a word-boundary-anchored SentencePiece `user_defined_symbol`. A new 42K Unigram tokenizer was trained with byte fallback and the documented structural marker scheme. The model was not a fine-tuned BioGPT tokenizer.

The selected 100-item term list has an archived SHA-256 of `788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93`, calculated over UTF-8 terms joined by `\n` **without a trailing newline**. The current repository reproduces this list using the saved STEP5 candidate table.

On the development-examined 200,621-document PubMed collection, the final P3 reportedly used **1.1079% fewer IDs than BioGPT**. A subsequently frozen but retrospectively assembled 2,000-document October cohort yielded a smaller **0.2713%** reduction on the primary raw-text protocol. The later study reduces some development-test reuse concerns but is not a prospective blind evaluation.

## Scope boundary

This repository packages the **tokenizer and phrase selection**, not the later proposed 347M-parameter biomedical language model. No downstream clinical performance, inference accuracy, or general reasoning gain is established by these tokenizer measurements.
