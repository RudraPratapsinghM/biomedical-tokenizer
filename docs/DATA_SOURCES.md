# Data sources, size and redistribution notes

| Input / derived artifact | Role | Recorded size / count | Distribution policy for this prototype |
|---|---|---|---|
| PubMed abstracts / source corpus | Biomedical candidate mining and text input | Approx. 43 GB original processed corpus; individual frozen build manifests reference specific input SHA-256s | **Do not bundle full corpus**; document download and cleaning approach |
| Frozen mixed tokenizer training sample | P3 SentencePiece training | 1,946,904 text lines, approximately 1.99 GB; reported ~3.16% Wikipedia contribution | Do not include; preserve provenance manifest and rules |
| Wikipedia text | General-language balancing and word-frequency reference | Supplementary component | Do not bundle; document attribution and license terms |
| STEP5 eligible terms | Selection audit | 28,539 candidate **forms**, not the full P2 candidate pool | Small original table included for private review; check redistribution before publication |
| P2 EBM label table | Supervised ML training / analysis | 1,040 records in `P2_training_table_v3.tsv` | Included only for owner audit; label provenance and permissions require review |
| MeSH descriptors | Terminology fragmentation evaluation | 27,455 descriptors historically used | Check current NLM/MeSH terms and credit before public redistribution |
| Frozen October retrospective collection | P3 evaluation | 2,000 PubMed abstracts | Full original abstracts intentionally excluded; selected per-document count CSV/manifest included for audit |

## Frozen production input IDs

The P3 build manifest records the training source SHA-256 as `e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056` and marker-free SHA-256 as `dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5`. They identify historical experiment inputs; this prototype **does not include those huge files for recomputation**.

Separate licenses apply to code, curated terms, PubMed content, Wikipedia text, MeSH descriptors and the pretrained BioGPT tokenizer. MIT applies to project code only where the code contributors have the rights to offer that license. Resolve all rights before public GitHub publication.
