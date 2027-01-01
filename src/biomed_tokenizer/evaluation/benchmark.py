import csv
import hashlib
from pathlib import Path

from biomed_tokenizer.tokenizer.encode import clean_markers


def load_documents(A1, title_col="title_tok", abstract_col="abstract_tok", limit=None):
    A2 = Path(A1)
    A3 = []
    if A2.suffix.lower() == ".tsv":
        with A2.open("r", encoding="utf-8-sig", newline="") as A4:
            A5 = csv.DictReader(A4, delimiter="\t")
            if not {title_col, abstract_col}.issubset(A5.fieldnames or []):
                raise ValueError("TSV is missing requested title/abstract columns")
            for A6 in A5:
                A7 = clean_markers((A6.get(title_col) or "") + " " + (A6.get(abstract_col) or ""))
                if A7:
                    A3.append(A7)
                if limit is not None and len(A3) >= limit:
                    break
    else:
        with A2.open("r", encoding="utf-8-sig", errors="replace") as A4:
            for A6 in A4:
                A7 = clean_markers(A6)
                if A7:
                    A3.append(A7)
                if limit is not None and len(A3) >= limit:
                    break
    if not A3:
        raise ValueError("No nonempty documents found")
    return A3


def load_mesh(A1):
    with Path(A1).open("r", encoding="utf-8-sig", newline="") as A2:
        A3 = csv.DictReader(A2, delimiter="\t")
        if not {"deinverted_variant", "original_term"}.intersection(A3.fieldnames or []):
            raise ValueError("Unexpected MeSH columns")
        A4 = [(A5.get("deinverted_variant") or A5.get("original_term") or "").strip() for A5 in A3]
    A4 = [A5 for A5 in A4 if A5]
    if not A4:
        raise ValueError("No MeSH descriptors found")
    return A4


def encode_counts(A1, A2, kind="sentencepiece", batch_size=256):
    if kind not in {"sentencepiece", "huggingface"}:
        raise ValueError("Unknown tokenizer kind")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    A3 = []
    A4 = []
    A5 = A1.unk_id() if kind == "sentencepiece" else A1.unk_token_id
    for A6 in range(0, len(A2), batch_size):
        A7 = A2[A6:A6 + batch_size]
        if kind == "sentencepiece":
            A8 = A1.encode(A7, out_type=int)
        else:
            A8 = A1(A7, add_special_tokens=False, truncation=False, padding=False, return_attention_mask=False)["input_ids"]
        if len(A8) != len(A7):
            raise ValueError("Tokenizer returned the wrong number of sequences")
        for A9 in A8:
            A10 = list(A9)
            A3.append(len(A10))
            A4.append(0 if A5 is None else A10.count(A5))
    return {"tokens": A3, "unknown": A4}


def summarize_counts(A1, A2, A3=None, A4=None):
    if len(A1) != len(A2) or not A1:
        raise ValueError("Document token/word arrays have incompatible lengths")
    A5 = sum(A2)
    if A5 <= 0:
        raise ValueError("Cannot evaluate zero words")
    A6 = {"documents": len(A1), "words": A5, "total_tokens": sum(A1), "fertility": sum(A1) / A5}
    if A3 is not None:
        if len(A3) != len(A1):
            raise ValueError("Unknown counts have incompatible lengths")
        A6["unknown_tokens"] = sum(A3)
    if A4 is not None:
        if len(A4) != len(A1):
            raise ValueError("Document flag array has incompatible lengths")
        for A7, A8 in (("ascii", True), ("nonascii", False)):
            A9 = [A10 for A10, A11 in enumerate(A4) if A11 is A8]
            B1 = sum(A2[A10] for A10 in A9)
            A6[A7 + "_fertility"] = sum(A1[A10] for A10 in A9) / B1 if B1 else None
            A6[A7 + "_documents"] = len(A9)
    return A6


def compare_counts(A1, A2):
    if len(A1) != len(A2) or not A1:
        raise ValueError("Matched document counts required")
    A3 = sum(A1)
    A4 = sum(A2)
    if not A4:
        raise ValueError("Reference total must be positive")
    return {"token_reduction_pct": (1 - A3 / A4) * 100, "tokens_saved": A4 - A3,
            "wins": sum(A5 < A6 for A5, A6 in zip(A1, A2)),
            "ties": sum(A5 == A6 for A5, A6 in zip(A1, A2)),
            "losses": sum(A5 > A6 for A5, A6 in zip(A1, A2))}


def evaluate_models(A1, A2, A3=None):
    if not A2:
        raise ValueError("At least one model is required")
    A4 = [len(A5.split()) for A5 in A1]
    A5 = [A6.isascii() for A6 in A1]
    A6 = {"protocol": "marker removal + whitespace collapse v1; all emitted IDs counted", "documents": len(A1), "models": {}, "comparisons": {}}
    A7 = {}
    for A8, (A9, A10) in A2.items():
        B1 = encode_counts(A9, A1, kind=A10)
        A7[A8] = B1["tokens"]
        B2 = summarize_counts(B1["tokens"], A4, B1["unknown"], A5)
        if A3 is not None:
            B3 = encode_counts(A9, A3, kind=A10)
            B4 = encode_counts(A9, [B5.lower() for B5 in A3], kind=A10)
            B2["mesh_descriptors"] = len(A3)
            B2["mesh_tokens_per_descriptor"] = sum(B3["tokens"]) / len(A3)
            B2["mesh_lowercase_tokens_per_descriptor"] = sum(B4["tokens"]) / len(A3)
        A6["models"][A8] = B2
    if "P3" in A7:
        for A8 in A7:
            if A8 != "P3":
                A6["comparisons"]["P3_vs_" + A8] = compare_counts(A7["P3"], A7[A8])
    return A6, A7


def sha256_file(A1):
    A2 = hashlib.sha256()
    with Path(A1).open("rb") as A3:
        for A4 in iter(lambda: A3.read(4 * 1024 * 1024), b""):
            A2.update(A4)
    return A2.hexdigest()
