# Data access, redistribution and licensing

The public GitHub repository should contain **source code, selected result summaries, a small demonstration, and reproducibility instructions**. Do not upload entire original corpora, large checkpoint directories or private Drive archives.

## Sources with potentially different permissions

| Artifact | Recommended publication approach |
|---|---|
| Biomedical PubMed text and other downloaded corpora | Document source, dataset/version and transformations; **do not assume permission to redistribute bulk text** |
| Wikipedia contribution within tokenizer-training mix | Document provenance and relevant licensing/attribution conditions before distributing derived large text |
| MeSH descriptor data | Cite the originating source, terms of use and version; avoid uploading full external data without review |
| Microsoft BioGPT pretrained tokenizer/assets | Use official download location and license rather than copying its assets into this repository |
| Saved P3 SentencePiece model | Share only after reviewing the rights to the training data and any redistribution restrictions |
| 28,539-row STEP5 candidate fixture | Included as a derived test artifact; review source-data provenance before a public release |
| EBM-labeled dataset | Review LLM-assistance disclosure, any human annotation permissions and data provenance |

## Code license

The source code is released under the MIT License (see `LICENSE`). It does not extend to third-party datasets, corpora or the BioGPT tokenizer.
