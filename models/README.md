# Historical trained tokenizer artifacts

`p3_42k/` is the approved 42K HYBRID70_30 model and its original vocabulary, protected phrase list, and build manifest. `p2_v2_42k/` is the original matched plain/no-injection model and build information.

The model files are copied **unaltered** from the uploaded evidence or master collection. Use `python scripts/verify_release_artifacts.py` to compare their SHA-256 digests to the original build and evaluation manifests.

Model redistribution and data licensing require review before publishing this prototype. In particular, the MIT source-code license does not automatically cover training data or third-party components.
