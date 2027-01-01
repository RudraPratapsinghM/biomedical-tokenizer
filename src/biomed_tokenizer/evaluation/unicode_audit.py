import unicodedata


def unicode_group(A1):
    if A1.isascii():
        return "A_ASCII_only"
    A2 = [A3 for A3 in A1 if unicodedata.category(A3).startswith("L")]
    A3 = sum("LATIN" not in unicodedata.name(A4, "") for A4 in A2)
    if not A3:
        return "B_nonASCII_no_nonLatin_letters"
    if A3 / len(A2) >= 0.25:
        return "D_substantial_nonLatin_script"
    return "C_nonASCII_with_some_nonLatin_letters"


def classify_roundtrip(A1, A2):
    if A1 == A2:
        return "exact"
    A3 = unicodedata.normalize("NFKC", A1)
    if A3 == A2:
        return "nfkc_equivalent"
    if " ".join(A3.split()) == " ".join(A2.split()):
        return "nfkc_or_whitespace_equivalent"
    A4 = "".join(A5 for A5 in A3 if unicodedata.category(A5) != "Cf")
    if " ".join(A4.split()) == " ".join(A2.split()):
        return "invisible_formatting_removed"
    return "unclassified"


def audit_roundtrips(A1, A2, sample_limit=None):
    if not hasattr(A1, "encode") or not hasattr(A1, "decode"):
        raise TypeError("SentencePiece-like encode/decode processor required")
    A3 = {"tested": 0, "mismatches": 0, "unknown_tokens": 0, "classes": {}, "examples": []}
    A4 = A1.unk_id()
    for A5 in A2:
        if sample_limit is not None and A3["tested"] >= sample_limit:
            break
        A6 = list(A1.encode(A5, out_type=int))
        A7 = A1.decode(A6)
        A8 = classify_roundtrip(A5, A7)
        A3["tested"] += 1
        A3["unknown_tokens"] += A6.count(A4) if A4 is not None else 0
        A3["classes"][A8] = A3["classes"].get(A8, 0) + 1
        if A8 != "exact":
            A3["mismatches"] += 1
            if len(A3["examples"]) < 5:
                A3["examples"].append({"original": A5[:200], "decoded": A7[:200], "class": A8})
    return A3


def unicode_summary(A1, A2):
    if len(A1) != len(A2):
        raise ValueError("Matched text/token arrays required")
    A3 = {}
    for A4, A5 in zip(A1, A2):
        A6 = unicode_group(A4)
        if A6 not in A3:
            A3[A6] = {"documents": 0, "words": 0, "tokens": 0}
        A3[A6]["documents"] += 1
        A3[A6]["words"] += len(A4.split())
        A3[A6]["tokens"] += A5
    for A4 in A3.values():
        A4["fertility"] = A4["tokens"] / A4["words"] if A4["words"] else None
    return A3
