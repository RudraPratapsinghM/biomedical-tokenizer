# P3 HYBRID70_30 42K — model card (prototype)

**Artifact name:** HYBRID70_30_FULL, original `tokenizer.model` and `tokenizer.vocab`.  
**Tokenizer:** SentencePiece Unigram; 42,000 pieces; byte fallback enabled.  
**Protected phrases:** exactly 100, selected as 70 SAVED-ranked and 30 additional distinct EBM-ranked phrases.  
**Structural markers:** eight reserved document markers; use marker-aware encoding for marked corpus text.  
**Training source:** original fixed PubMed-plus-Wikipedia tokenization sample, 1,946,904 lines, about 1.99 GB. The full corpus and separate LM are not included in this repository.

## Intended use

Inspecting biomedical text tokenization, counting emitted token IDs, reproducing the approved phrase selection from the saved STEP5 table and evaluating tokenizer compression against a matched plain baseline. **Not a clinical model** and not an independent prediction or reasoning system.

## Minimal example

```bash
python -m pip install sentencepiece
python examples/demo_production.py --text "patients with chronic inflammatory disease"
```

This command uses the actual approved P3 `.model`; it encodes plain text. For documents with `<|title|>` / `<|abstract|>` markers, see `src/biomed_tokenizer/tokenizer/encode.py` for explicit reserved-marker handling.

## Recorded performance

- Historical 200,621-document PubMed test: P3 54,916,427 IDs; published BioGPT 55,531,643 IDs. The ~1.108% savings were measured on a development-informed exploratory benchmark.
- Retrospective frozen October 20–26, 2026 raw-text evaluation: P3 675,333 IDs; BioGPT 677,170 IDs; 0.2713% fewer emitted IDs.
- P3 slightly improves original-case MeSH fragmentation versus BioGPT, but **worsens** lowercase MeSH fragmentation.
- Byte fallback prevents unknown IDs on the reported tests, but normalization may alter exact string reconstruction. More tokens can be needed for some non-Latin-script inputs.

## Risks and limitations

The tokenizer does not diagnose disease, predict biological entities, or establish improved LLM accuracy. Full-scale SAVED100/EBM100 ablation conclusions are not confirmed. Retrospective and post-hoc evidence must be described appropriately. Unicode and text normalization may change byte identity even when there are no `<unk>` IDs.

## Provenance

The original `build_manifest.json` gives the production `.model` SHA-256 `2d9f9bebe27fc812cb2f22fb576ce23d9576e2c70512274c9dd035f132cd12c5` and phrase-list SHA-256 `788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93`. Verify with `python scripts/verify_release_artifacts.py`.
