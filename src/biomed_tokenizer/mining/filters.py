import math
import re
from .candidates import STOPWORDS

COMPARISON_WORDS = frozenset("less greater more fewer than least most equal to at approximately approx or up down over under".split())

def is_numeric_token(A1):
    return bool(re.fullmatch(r"\d+(\.\d+)?%?", A1) or re.fullmatch(r"[\d,]+(\.\d+)?", A1))


def fails_numeric_comparison_filter(A1):
    if not any(is_numeric_token(A2) for A2 in A1):
        return False
    A3 = [A2 for A2 in A1 if not is_numeric_token(A2)]
    return not A3 or all(A2.lower() in COMPARISON_WORDS for A2 in A3)


def build_lookups(A1, A2=None):
    A3, A4, A5 = {}, {}, 0
    for B1 in A1:
        B2, B3, B4 = B1["term"], B1["shape"], int(B1["frequency"])
        if B3 == "glued" and B2.count(" ") == 0:
            A3[B2] = B4
            A5 += B4
        elif B3 == "glued" and B2.count(" ") == 1:
            A4[tuple(B2.split(" ", 1))] = B4
    if A2:
        for B1, B2 in A2.items():
            A3[B1] = B2
            A5 += B2
    return A3, A4, A5


def npmi_pair(A1, A2, A3, A4, A5, missing_pair=0.5):
    B1, B2 = A3.get(A1, 0), A3.get(A2, 0)
    if not B1 or not B2:
        return -1.0
    if A5 <= 0:
        raise ValueError("Corpus token count must be positive")
    B3 = A4.get((A1, A2), missing_pair)
    B4, B5, B6 = B1 / A5, B2 / A5, B3 / A5
    return math.log(B6 / (B4 * B5)) / (-math.log(B6))


def passes_edge_filter(A1, A2, A3, A4, A5, threshold=0.263):
    if A2 != "glued" or " " not in A1:
        return True
    B1 = A1.split(" ")
    if B1[0].lower() not in STOPWORDS and B1[-1].lower() not in STOPWORDS:
        return True
    B2 = npmi_pair(B1[0], B1[1], A3, A4, A5)
    if B1[-1].lower() in STOPWORDS:
        B2 = max(B2, npmi_pair(B1[-2], B1[-1], A3, A4, A5))
    return B2 >= threshold


def filter_candidates(A1, A2, A3, A4, freq_floor=5, disp_floor=3, threshold=0.263):
    A5 = []
    for B1 in A1:
        B2, B3 = B1["term"], B1["shape"]
        if B3 == "glued" and (fails_numeric_comparison_filter(B2.split(" ")) or not passes_edge_filter(B2, B3, A2, A3, A4, threshold)):
            continue
        if int(B1["frequency"]) >= freq_floor and int(B1["dispersion"]) >= disp_floor:
            A5.append(B1)
    return A5
