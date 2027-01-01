import hashlib
import json
import os
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

from .encode import STRUCTURE_TOKENS, clean_markers


DEFAULT_CONFIG = {
    "vocab_size": 42000,
    "model_type": "unigram",
    "character_coverage": 0.9995,
    "byte_fallback": True,
    "input_sentence_size": 5000000,
    "seed_sentencepiece_size": 1000000,
    "shrinking_factor": 0.75,
    "shuffle_input_sentence": True,
    "train_extremely_large_corpus": True,
    "pad_id": 0,
    "unk_id": 1,
    "bos_id": -1,
    "eos_id": -1,
    "pad_piece": "<pad>",
    "unk_piece": "<unk>",
    "control_symbols": ["<s>", "</s>", *STRUCTURE_TOKENS],
}


def file_sha256(A1):
    A2 = hashlib.sha256()
    with open(A1, "rb") as A3:
        for A4 in iter(lambda: A3.read(4 * 1024 * 1024), b""):
            A2.update(A4)
    return A2.hexdigest()


def terms_sha256(A1):
    return hashlib.sha256("\n".join(A1).encode("utf-8")).hexdigest()


def load_terms(A1, expected_count=100):
    A2 = [A3.strip() for A3 in Path(A1).read_text(encoding="utf-8-sig").splitlines() if A3.strip()]
    if len(A2) != expected_count or len(set(A2)) != len(A2) or any(len(A3.split()) < 2 for A3 in A2):
        raise ValueError("Expected the specified number of distinct multiword phrases")
    return A2


def anchored_symbols(A1):
    return ["▁" + A2.replace(" ", "▁") for A2 in A1]


def prepare_corpus(A1, A2, expected_source_sha256=None, expected_clean_sha256=None, expected_lines=None):
    A3 = hashlib.sha256()
    A4 = hashlib.sha256()
    A5 = 0
    A6 = Path(A2)
    if Path(A1).resolve() == A6.resolve():
        raise ValueError("Input and output corpus paths must differ")
    A6.parent.mkdir(parents=True, exist_ok=True)
    with open(A1, "rb") as A7, A6.open("wb") as A8:
        for A9 in A7:
            A3.update(A9)
            B1 = clean_markers(A9.decode("utf-8", errors="replace"))
            if B1:
                B2 = (B1 + "\n").encode("utf-8")
                A8.write(B2)
                A4.update(B2)
                A5 += 1
    A10 = {"source_sha256": A3.hexdigest(), "marker_free_sha256": A4.hexdigest(), "lines": A5}
    for B3, B4 in (("source_sha256", expected_source_sha256), ("marker_free_sha256", expected_clean_sha256), ("lines", expected_lines)):
        if B4 is not None and A10[B3] != B4:
            A6.unlink(missing_ok=True)
            raise ValueError("Corpus provenance mismatch: " + B3)
    return A10


def validate_model(A1, A2, A3=None, require_bytes=True):
    A4 = pb.ModelProto()
    A4.ParseFromString(Path(A1).read_bytes())
    A5 = A4.trainer_spec
    A6 = DEFAULT_CONFIG if A3 is None else {**DEFAULT_CONFIG, **A3}
    if A5.model_type != 1:
        raise ValueError("Model must use SentencePiece Unigram")
    if A6.get("hard_vocab_limit", True):
        if A5.vocab_size != int(A6["vocab_size"]) or len(A4.pieces) != int(A6["vocab_size"]):
            raise ValueError("Model vocabulary does not match recipe")
    elif not (0 < len(A4.pieces) <= int(A6["vocab_size"])):
        raise ValueError("Demo model exceeded vocabulary limit")
    if bool(A5.byte_fallback) != bool(A6["byte_fallback"]) or abs(A5.character_coverage - float(A6["character_coverage"])) > 0.00001:
        raise ValueError("Model character coverage or byte fallback differs")
    if A5.seed_sentencepiece_size != int(A6["seed_sentencepiece_size"]) or abs(A5.shrinking_factor - float(A6["shrinking_factor"])) > 0.0001:
        raise ValueError("Model seed or shrinking settings differ")
    if list(A5.user_defined_symbols) != anchored_symbols(A2):
        raise ValueError("Model's protected phrases do not match approved list")
    if not set(A6["control_symbols"]).issubset(set(A5.control_symbols)):
        raise ValueError("Required structural control symbols missing")
    A7 = spm.SentencePieceProcessor(model_file=str(A1))
    if require_bytes:
        A8 = sum(1 for A9 in range(A7.get_piece_size()) if A7.id_to_piece(A9).startswith("<0x") and A7.id_to_piece(A9).endswith(">"))
        if A8 != 256:
            raise ValueError("Expected all 256 byte fallback pieces")
    return {"model_sha256": file_sha256(A1), "terms_sha256": terms_sha256(A2), "vocab_size": A7.get_piece_size()}


def train_tokenizer(A1, A2, A3, A4=None, expected_terms_sha256=None):
    A5 = {**DEFAULT_CONFIG, **({} if A4 is None else A4)}
    A6 = list(A3)
    if len(A6) != len(set(A6)) or any(len(A7.split()) < 2 for A7 in A6):
        raise ValueError("Protected phrases must be distinct multiword expressions")
    A7 = terms_sha256(A6)
    if expected_terms_sha256 is not None and A7 != expected_terms_sha256:
        raise ValueError("Selected phrase hash mismatch")
    A8 = Path(A2)
    A8.parent.mkdir(parents=True, exist_ok=True)
    for A9 in (A8.with_suffix(".model"), A8.with_suffix(".vocab")):
        if A9.exists():
            raise FileExistsError("Refusing to overwrite existing tokenizer: " + str(A9))
    A10 = {**A5, "input": str(A1), "model_prefix": str(A8), "user_defined_symbols": anchored_symbols(A6), "num_threads": os.cpu_count() or 4}
    spm.SentencePieceTrainer.train(**A10)
    B1 = validate_model(A8.with_suffix(".model"), A6, A5)
    B1["training_input_sha256"] = file_sha256(A1)
    return B1


def save_manifest(A1, A2):
    A3 = Path(A1)
    A3.parent.mkdir(parents=True, exist_ok=True)
    if A3.exists():
        raise FileExistsError(str(A3))
    A3.write_text(json.dumps(A2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
