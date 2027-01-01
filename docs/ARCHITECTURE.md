# Architecture and provenance diagrams

## A. Engineering and experiment pipeline

```mermaid
flowchart TD
    A[PubMed source and cleaning] --> B[1–4 word candidate mining]
    C[Wikipedia reference and language mix] --> D[Domain statistics and tokenizer training sample]
    B --> E[Frequency and dispersion filtering]
    E --> F[Corrected NPMI, domain specificity and fragmentation]
    D --> F
    F --> G[EBM biomedical quality ranking]
    F --> H[SAVED estimated token efficiency ranking]
    G --> I[Select 30 distinct EBM phrases]
    H --> J[Select 70 SAVED phrases after EBM median gate]
    I --> K[HYBRID70_30: exactly 100 phrases]
    J --> K
    D --> L[Fresh 42K SentencePiece Unigram training]
    K --> L
    L --> M[P3 model and 8 reserved section markers]
    M --> N[Matched P2_v2 and BioGPT token-count comparison]
    N --> O[PubMed, MeSH, Unicode and ablation reports]
```

The SAVED median EBM-score gate is part of the recovered historical STEP5 ranking; simply sorting all rows by SAVED would **not** reproduce the approved phrase list. Label names and direction in this diagram describe historical work, not a fresh pipeline run.

## B. What is original versus rewritten?

```mermaid
flowchart LR
    A[Original P1/P2/P3 scripts] --> B[research_history]
    C[Previous cleaned portfolio modules] --> D[src/biomed_tokenizer]
    E[Original ZIP research artifacts] --> F[evidence and data]
    G[Saved P3/P2_v2 model binaries] --> H[models]
    B --> I[User audit]
    D --> I
    F --> I
    H --> I
    I --> J[Reviewed GitHub release]
```

Original research scripts are **references**, not claimed drop-in replacements for the cleaned modules. Their runtime paths, library versions and experimental assumptions may differ from those used in the simplified portfolio code.

## C. Evaluation accounting correction

```mermaid
flowchart TD
    A[Early P2 apparent improvement] --> B{Accounting audit}
    B --> C[Structural document marker treatment inconsistent]
    B --> D[Some real emitted IDs excluded]
    C --> E[Apply same marker-stripped evaluation text]
    D --> F[Count all emitted IDs including standalone boundary pieces]
    E --> G[Corrected matched comparison]
    F --> G
    G --> H[P2 2,000-term injection loses to BioGPT]
    H --> I[Clean P2_v2 baseline]
    I --> J[100 boundary-anchored P3 hybrid phrases]
```

This case is an engineering lesson: input parity and token-count correctness were more important than the initially impressive headline number.

## D. File provenance

`reports/PROVENANCE.csv` maps every included artifact copied from the Stage 6 ZIP or the three new collections to its original ZIP member and SHA-256. `scripts/verify_provenance.py` checks that the included files still match that manifest. This is a **packaging integrity** check, not an independent proof that the historical experiment ran correctly.
