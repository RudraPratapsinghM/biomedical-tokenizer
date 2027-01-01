"""
manual_encode_wrapper.py -- required for any tokenizer built with P2's 8
structure tokens. NEVER call sp.encode() directly on text that may contain
these markers -- use manual_encode() instead. See the self-test in
P2_FINAL_tokenizer_build_v2.ipynb for why.
"""
import re

STRUCTURE_TOKENS = [
    "<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
    "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>",
]
_STRUCT_RE = re.compile("(" + "|".join(re.escape(t) for t in STRUCTURE_TOKENS) + ")")
_STRUCT_SET = set(STRUCTURE_TOKENS)

def manual_encode(sp, text):
    ids = []
    for piece in _STRUCT_RE.split(text):
        if not piece:
            continue
        if piece in _STRUCT_SET:
            ids.append(sp.piece_to_id(piece))
        else:
            ids.extend(sp.encode(piece, out_type=int))
    return ids

def manual_decode(sp, ids):
    return sp.decode(ids)
