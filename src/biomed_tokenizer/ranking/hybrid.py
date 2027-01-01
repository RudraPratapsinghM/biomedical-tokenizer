import hashlib
from pathlib import Path


def read_terms(A1):
    A2 = [A3.strip() for A3 in Path(A1).read_text(encoding="utf-8-sig").splitlines() if A3.strip()]
    if len(A2) != len(set(A2)):
        raise ValueError("Duplicate phrase")
    return A2


def select_hybrid(A1, A2, A3=70, A4=30):
    if A3 < 0 or A4 < 0 or len(A1) < A3:
        raise ValueError("Invalid selection size")
    A5 = list(A1[:A3])
    A6 = set(A5)
    for A7 in A2:
        if A7 not in A6:
            A5.append(A7)
            A6.add(A7)
            if len(A5) == A3 + A4:
                break
    if len(A5) != A3 + A4:
        raise ValueError("Insufficient distinct phrases")
    if any(len(A7.split()) < 2 for A7 in A5):
        raise ValueError("Expected multiword phrases")
    return A5


def phrase_hash(A1):
    return hashlib.sha256("\n".join(A1).encode("utf-8")).hexdigest()


def protected_symbols(A1):
    return ["▁" + A2.replace(" ", "▁") for A2 in A1]
