import math
import re
from .candidates import STOPWORDS
from .filters import npmi_pair


def component_words(A1, A2):
    if A2 == "reconstructed_hyphen":
        return A1.split("-")
    if A2 == "reconstructed_charge":
        return [A1.rstrip("+")]
    return A1.split(" ")


def domain_specificity(A1, A2, A3, A4, A5, floor=1e-10):
    B2 = component_words(A1, A2)
    if not B2 or A3 <= 0 or A4 <= 0:
        raise ValueError("Term, corpus frequency and total token count must be positive")
    B1 = math.exp(sum(math.log(max(float(A5.get(B3, 0.0)), floor)) for B3 in B2) / len(B2))
    return math.log10((A3 / A4) / B1)


def score_npmi(A1, A2, A3, A4, A5):
    if A2 == "reconstructed_charge":
        return float("nan")
    B1 = A1.split("-") if A2 == "reconstructed_hyphen" else [B2 for B2 in re.split(r"[\s-]+", A1) if B2]
    if len(B1) < 2:
        return float("nan")
    B3 = list(zip(B1[:-1], B1[1:]))
    B4 = [(B5, B6) for B5, B6 in B3 if B5.lower() not in STOPWORDS and B6.lower() not in STOPWORDS]
    if B4:
        return min(npmi_pair(B5, B6, A3, A4, A5) for B5, B6 in B4)
    B7 = []
    if B1[0].lower() in STOPWORDS:
        B7.append(npmi_pair(B1[0], B1[1], A3, A4, A5))
    if B1[-1].lower() in STOPWORDS:
        B7.append(npmi_pair(B1[-2], B1[-1], A3, A4, A5))
    return max(B7) if B7 else float("nan")


def fragmentation(A1, A2, A3):
    A4 = len(A3.encode(" " + A1, out_type=str))
    A5 = max(len([B1 for B1 in re.split(r"[\s-]+", A1) if B1]), 1)
    if A2 == "reconstructed_charge":
        A5 = 1
    return {"fragmentation_pieces": A4, "word_count": A5, "fragmentation_ratio": A4 / A5}
