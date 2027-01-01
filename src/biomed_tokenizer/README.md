# Package modules to implement

- `preprocessing.py`: normalization and structural marker cleaning.
- `candidates.py`: candidate extraction and basic filters.
- `features.py`: statistical and fragmentation features.
- `ranking.py`: trained EBM scoring.
- `saved.py`: verified SAVED scoring and ranking.
- `hybrid.py`: 70/30 phrase selection and hash checks.
- `training.py`: tokenizer training configuration.
- `encoding.py`: marker-aware encode/decode.
- `evaluation.py`: document/MeSH evaluation.
- `audit.py`: Unicode and round-trip checks.

Only create the .py files as actual implementations are ported and tested. Intended internal style: no comments or docstrings, numbered local variables; keep stable public APIs and serialized keys.
