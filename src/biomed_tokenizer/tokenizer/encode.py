import re

import sentencepiece as spm


STRUCTURE_TOKENS = (
    "<|title|>", "<|abstract|>", "<|translated|>", "<|background|>",
    "<|methods|>", "<|results|>", "<|conclusions|>", "<|endoftext|>",
)
A1 = re.compile("(" + "|".join(map(re.escape, STRUCTURE_TOKENS)) + ")")
A2 = set(STRUCTURE_TOKENS)


def load_tokenizer(A1):
    return spm.SentencePieceProcessor(model_file=str(A1))


def manual_encode(A1, A2):
    A3 = []
    for A4 in globals()["A1"].split(A2):
        if not A4:
            continue
        if A4 in globals()["A2"]:
            A5 = A1.piece_to_id(A4)
            if A5 == A1.unk_id():
                raise ValueError("Reserved structural marker is missing: " + A4)
            A3.append(A5)
        else:
            A3.extend(A1.encode(A4, out_type=int))
    return A3


def manual_decode(A1, A2, restore_markers=False):
    if not restore_markers:
        return A1.decode(A2)
    A3 = []
    A4 = []
    A5 = {A1.piece_to_id(A6): A6 for A6 in STRUCTURE_TOKENS if A1.piece_to_id(A6) != A1.unk_id()}
    for A6 in A2:
        if A6 in A5:
            if A4:
                A3.append(A1.decode(A4))
                A4 = []
            A3.append(A5[A6])
        else:
            A4.append(A6)
    if A4:
        A3.append(A1.decode(A4))
    return "".join(A3)


def clean_markers(A1):
    return " ".join(globals()["A1"].sub(" ", A1).split())
