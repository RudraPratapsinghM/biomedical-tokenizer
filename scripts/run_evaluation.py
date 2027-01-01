import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomed_tokenizer.evaluation import audit_roundtrips, evaluate_models, load_documents, load_mesh, sha256_file, unicode_summary
from biomed_tokenizer.tokenizer import load_tokenizer


def main():
    A1 = argparse.ArgumentParser()
    A1.add_argument("--documents", type=Path, required=True)
    A1.add_argument("--p3", type=Path, required=True)
    A1.add_argument("--plain", type=Path)
    A1.add_argument("--biogpt", action="store_true")
    A1.add_argument("--mesh", type=Path)
    A1.add_argument("--output", type=Path, required=True)
    A1.add_argument("--title-col", default="title_tok")
    A1.add_argument("--abstract-col", default="abstract_tok")
    A1.add_argument("--limit", type=int)
    A1.add_argument("--audit-limit", type=int, default=1000)
    A2 = A1.parse_args()
    if A2.limit is not None and A2.limit <= 0:
        A1.error("--limit must be positive")
    if A2.audit_limit < 0:
        A1.error("--audit-limit cannot be negative")
    A3 = load_documents(A2.documents, A2.title_col, A2.abstract_col, A2.limit)
    A4 = {"P3": (load_tokenizer(A2.p3), "sentencepiece")}
    if A2.plain:
        A4["P2_v2"] = (load_tokenizer(A2.plain), "sentencepiece")
    if A2.biogpt:
        from transformers import AutoTokenizer
        A4["BioGPT"] = (AutoTokenizer.from_pretrained("microsoft/biogpt", use_fast=True), "huggingface")
    A5 = load_mesh(A2.mesh) if A2.mesh else None
    A6, A7 = evaluate_models(A3, A4, A5)
    A6["source"] = {"document_sha256": sha256_file(A2.documents), "mesh_sha256": sha256_file(A2.mesh) if A2.mesh else None,
                    "p3_model_sha256": sha256_file(A2.p3), "plain_model_sha256": sha256_file(A2.plain) if A2.plain else None,
                    "limited_to": A2.limit}
    A6["unicode"] = {A8: unicode_summary(A3, A7[A8]) for A8 in A7}
    if A2.audit_limit:
        A6["roundtrip"] = {A8: audit_roundtrips(A9, A3, A2.audit_limit) for A8, (A9, B1) in A4.items() if B1 == "sentencepiece"}
    A2.output.parent.mkdir(parents=True, exist_ok=True)
    if A2.output.exists():
        raise FileExistsError(A2.output)
    A2.output.write_text(json.dumps(A6, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved_to": str(A2.output), "documents": len(A3), "models": A6["models"], "comparisons": A6["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
