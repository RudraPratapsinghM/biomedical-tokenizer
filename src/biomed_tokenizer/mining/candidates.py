import csv
import re
from collections import Counter
from pathlib import Path

STOPWORDS = frozenset("a an the of in on at to for and or but is are was were be been being by with as that this these those it its from which not no so if than then also can may could would will shall has have had do does did we our".split())
STRUCTURE_TOKENS = frozenset(("<|title|>", "<|abstract|>", "<|translated|>", "<|background|>", "<|methods|>", "<|results|>", "<|conclusions|>"))
A3 = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
A4_PATTERN = re.compile(r"^[A-Za-z]{1,4}\d{0,3}$")


def is_junk(A1):
    if re.fullmatch(r"[\W\d_]+", "".join(A1)):
        return True
    if len(A1) == 1 and len(A1[0]) <= 1:
        return True
    if all(A2.lower() in STOPWORDS for A2 in A1):
        return True
    if len(A1) > 1 and (re.fullmatch(r"[^\w\s]+", A1[0]) or re.fullmatch(r"[^\w\s]+", A1[-1])):
        return True
    return False


def extract_candidates(A1, max_ngram=4):
    A2 = [A3 for A3 in A1 if A3 not in STRUCTURE_TOKENS]
    A4 = []
    for B1 in range(1, max_ngram + 1):
        for B2 in range(len(A2) - B1 + 1):
            B3 = A2[B2:B2 + B1]
            if not is_junk(B3):
                A4.append((" ".join(B4.lower() for B4 in B3), "glued"))
    for B1 in range(len(A2) - 2):
        if A2[B1 + 1] == "-" and A3.fullmatch(A2[B1]) and A3.fullmatch(A2[B1 + 2]):
            A4.append((f"{A2[B1].lower()}-{A2[B1 + 2].lower()}", "reconstructed_hyphen"))
    for B1 in range(len(A2) - 1):
        if A2[B1 + 1] == "+" and A4_PATTERN.fullmatch(A2[B1]):
            A4.append((A2[B1].lower() + "+", "reconstructed_charge"))
    return A4


A4_PATTERN = re.compile(r"^[A-Za-z]{1,4}\d{0,3}$")


def prune_singletons(A1, A2, A3):
    A4 = [B1 for B1, B2 in A1.items() if B2 == 1 and A3.get(B1) == "glued" and " " in B1]
    for B1 in A4:
        del A1[B1]
        A2.pop(B1, None)
        A3.pop(B1, None)
    return len(A4)


def count_candidates(A1, prune_every=200000, max_lines=None):
    A2, A3, A4 = Counter(), Counter(), {}
    for B1, B2 in enumerate(A1):
        if max_lines is not None and B1 >= max_lines:
            break
        B3 = extract_candidates(B2.split())
        for B4, B5 in B3:
            A2[B4] += 1
            A4.setdefault(B4, B5)
        for B4 in {B5 for B5, _ in B3}:
            A3[B4] += 1
        if prune_every and (B1 + 1) % prune_every == 0:
            prune_singletons(A2, A3, A4)
    prune_singletons(A2, A3, A4)
    return A2, A3, A4


def save_candidates(A1, A2, A3, A4):
    A5 = Path(A1)
    A5.parent.mkdir(parents=True, exist_ok=True)
    with A5.open("w", encoding="utf-8", newline="") as B1:
        B2 = csv.writer(B1, delimiter="\t")
        B2.writerow(("term", "frequency", "dispersion", "shape"))
        for B3, B4 in A2.most_common():
            B2.writerow((B3, B4, A3.get(B3, 0), A4.get(B3, "glued")))
    return A5
