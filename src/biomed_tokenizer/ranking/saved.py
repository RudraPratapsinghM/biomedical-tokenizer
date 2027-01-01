import csv
from pathlib import Path


def load_candidates(A1):
    with Path(A1).open("r", encoding="utf-8-sig", newline="") as A2:
        return list(csv.DictReader(A2, delimiter="\t"))


def validate_candidates(A1):
    A2 = {"form", "term", "ebm", "freq", "pieces_without", "saved"}
    if not A1 or not A2.issubset(A1[0]):
        raise ValueError("Missing candidate rows or columns")
    for A3 in A1:
        A4 = int(A3["freq"])
        A5 = int(A3["pieces_without"])
        if A4 * (A5 - 1) != int(A3["saved"]):
            raise ValueError("Invalid SAVED score")
    return A1


def rank_candidates(A1, A2="saved", A3=100):
    if A2 not in ("saved", "ebm") or A3 < 1:
        raise ValueError("Invalid ranking options")
    A4 = validate_candidates(A1)
    if A2 == "saved":
        A5 = sorted(float(A6["ebm"]) for A6 in A4)
        A7 = A5[len(A5) // 2]
        A4 = [A6 for A6 in A4 if float(A6["ebm"]) >= A7]
    A8 = sorted(A4, key=lambda A9: -float(A9[A2]))
    if len(A8) < A3:
        raise ValueError("Not enough eligible candidates")
    return [A9["form"] for A9 in A8[:A3]]


def write_terms(A1, A2):
    Path(A2).write_text("\n".join(A1) + "\n", encoding="utf-8")
