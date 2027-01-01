"""
common.py -- shared helpers for every script in P2/test/code/. Not run
directly; imported by the numbered test scripts and by run_all.py.

Covers the two things every test script needs and that are easy to get
subtly wrong (both are documented pitfalls already hit earlier in this
project -- see learnings.md):
  1. Counting tokenizer "pieces" correctly -- SentencePiece inserts a
     standalone boundary marker ("▁", looks like an underscore) before
     injected user_defined_symbols. Naively counting all pieces charges
     this as a real fragment and inflates fertility -- this exact bug once
     fully reversed a measured conclusion in this project. Every piece
     count in these tests excludes standalone boundary-marker pieces.
  2. Encoding text that CONTAINS structure tokens (<|title|>, <|abstract|>,
     etc.) safely -- raw sp.encode() on text with these markers in it is
     unsafe. Structure tokens must be regex-split out first.

Also provides: extracting the actual list of injected medical terms
directly from the tokenizer's own model file (no separate term-list file
needed), and a safe way to load a SentencePiece model with a clear error
if the path is wrong.
"""

import json
import re
import sys
from pathlib import Path

try:
    import sentencepiece as spm
except ImportError:
    raise SystemExit("Missing dependency. Run:\n    pip install sentencepiece\nthen re-run.")

STRUCTURE_TOKENS = [
    "<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
    "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>",
]
assert len(STRUCTURE_TOKENS) == 8

_STRUCT_RE = re.compile("(" + "|".join(re.escape(t) for t in STRUCTURE_TOKENS) + ")")
BOUNDARY_PIECE = "▁"  # "▁" -- SentencePiece's word-boundary marker


def load_tokenizer(model_path):
    """Load a SentencePiece model, with a clear error if the path is wrong."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise SystemExit(
            f"Tokenizer not found at: {model_path}\n"
            "Check the --tokenizer_model / --p2_tokenizer argument, or edit the "
            "default path at the top of this script's argparse block."
        )
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_path))
    return sp


def strip_structure_tokens(text):
    """Remove the 8 structure-token markers from text, leaving plain prose.

    Used when comparing P2's tokenizer against a tokenizer that has no
    concept of these markers (BioGPT, PubMedBERT, SciBERT) -- both sides
    need to see exactly the same plain text for the comparison to be fair.
    """
    return _STRUCT_RE.sub(" ", text)


def content_pieces(sp, text, out_type=str):
    """Encode text and return pieces with standalone boundary markers removed.

    This is THE fertility/fragmentation counting primitive used throughout
    this project -- see the module docstring for why the exclusion matters.
    `text` must not contain structure-token markers (strip them first if
    it might).
    """
    pieces = sp.encode(text, out_type=out_type)
    if out_type is str:
        return [p for p in pieces if p != BOUNDARY_PIECE]
    # out_type=int: filter by looking up the boundary piece's id once
    boundary_id = sp.piece_to_id(BOUNDARY_PIECE)
    return [p for p in pieces if p != boundary_id]


def safe_encode_with_structure_tokens(sp, text, out_type=str):
    """Encode text that MAY contain structure-token markers, splitting them
    out first and resolving each via piece_to_id so they stay atomic.
    Mirrors the manual_encode_wrapper used elsewhere in this project.
    """
    out = []
    for chunk in _STRUCT_RE.split(text):
        if not chunk:
            continue
        if chunk in STRUCTURE_TOKENS:
            out.append(chunk if out_type is str else sp.piece_to_id(chunk))
        else:
            out.extend(content_pieces(sp, chunk, out_type=out_type))
    return out


def _read_varint(data, pos):
    result, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _iter_protobuf_fields(data):
    """Minimal protobuf wire-format reader -- yields (field_number,
    wire_type, raw_value) for a flat pass over `data`. Handles the three
    wire types SentencePiece's model proto actually uses (varint,
    length-delimited, 32-bit); good enough for this one read-only job,
    not a general protobuf parser.
    """
    pos, n = 0, len(data)
    while pos < n:
        tag, pos = _read_varint(data, pos)
        field_no, wire_type = tag >> 3, tag & 0x7
        if wire_type == 0:
            value, pos = _read_varint(data, pos)
        elif wire_type == 1:
            value, pos = data[pos:pos + 8], pos + 8
        elif wire_type == 2:
            length, pos = _read_varint(data, pos)
            value, pos = data[pos:pos + length], pos + length
        elif wire_type == 5:
            value, pos = data[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        yield field_no, wire_type, value


def get_injected_terms_from_model(model_path):
    """Return the list of injected medical terms directly from the
    tokenizer's own .model file -- no separate term-list file needed.

    How: SentencePiece stores each vocab piece's TYPE in the model's
    protobuf (NORMAL / UNKNOWN / CONTROL / USER_DEFINED / BYTE / UNUSED).
    The 2,000 injected terms were registered as `user_defined_symbols`, so
    they are exactly the USER_DEFINED (type 4) pieces in the model, minus
    the 8 structure tokens (registered the same way).

    This parses the model's protobuf bytes directly with a ~20-line hand
    rolled reader (_iter_protobuf_fields above) instead of importing
    `sentencepiece.sentencepiece_model_pb2`, which depends on the
    `protobuf` package being installed separately -- on a real run this
    import failed with "Could not import sentencepiece_model_pb2" because
    `pip install sentencepiece` doesn't always pull in `protobuf` as a
    dependency on every platform. Rather than add protobuf as another
    thing that can be missing, this avoids needing it at all: SentencePiece
    piece entries are just `{string piece = 1; float score = 2; enum type
    = 3;}` at the wire level, a stable, simple enough layout to read
    without the generated schema.
    """
    with open(model_path, "rb") as f:
        data = f.read()
    USER_DEFINED = 4
    terms = []
    for field_no, wire_type, value in _iter_protobuf_fields(data):
        if field_no != 1 or wire_type != 2:
            continue  # not a top-level `pieces` entry
        piece_str, piece_type = None, 1  # type defaults to NORMAL if unset
        for sub_field_no, sub_wire_type, sub_value in _iter_protobuf_fields(value):
            if sub_field_no == 1 and sub_wire_type == 2:
                piece_str = sub_value.decode("utf-8", errors="replace")
            elif sub_field_no == 3 and sub_wire_type == 0:
                piece_type = sub_value
        if piece_str is not None and piece_type == USER_DEFINED and piece_str not in STRUCTURE_TOKENS:
            terms.append(piece_str)
    return terms


def read_lines_sample(path, max_lines, seed=1337):
    """Reservoir-sample up to max_lines non-empty lines from a (possibly
    huge) text file, without loading the whole file into memory.
    Deterministic given the same seed and file.
    """
    import random
    rng = random.Random(seed)
    sample = []
    n_seen = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            n_seen += 1
            if len(sample) < max_lines:
                sample.append(line)
            else:
                j = rng.randint(0, n_seen - 1)
                if j < max_lines:
                    sample[j] = line
    return sample


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"Wrote: {path}")


def append_log(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text.rstrip("\n") + "\n")
