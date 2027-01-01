# =============================================================================
# STEP 1 - where do P2's 2.3 million lone "▁" tokens come from?
# (single Colab cell, CPU, ~3 min)
#
# The fix we plan (injecting terms as "▁term" so they only match at the start of
# a word) only removes lone "▁" tokens that sit right in front of an injected
# term. This checks how many of them that is, BEFORE we rebuild anything.
# =============================================================================
!pip -q install sentencepiece
import re, random
from collections import Counter
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")

BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
P2   = BASE / "P2_FINAL_tokenizer_with_wiki" / "tokenizer.model"
ZERO = BASE / "mixed_sample_models" / "tokenizer_0" / "tokenizer.model"
HELDOUT = BASE / "full_corpus_heldout.txt"
N_LINES = 20_000

import sentencepiece as spm
B = "▁"
MARK = re.compile(r"<\|(title|abstract|translated|background|methods|results|conclusions|endoftext)\|>")
sp = spm.SentencePieceProcessor(model_file=str(P2))
sz = spm.SentencePieceProcessor(model_file=str(ZERO))

# injected terms read straight from the model file (piece type 4 = USER_DEFINED)
def _varint(b, i):
    r = s_ = 0
    while True:
        x = b[i]; i += 1; r |= (x & 0x7F) << s_
        if not x & 0x80: return r, i
        s_ += 7
def _fields(b):
    i = 0
    while i < len(b):
        tag, i = _varint(b, i); f, wt = tag >> 3, tag & 7
        if wt == 0: v, i = _varint(b, i)
        elif wt == 1: v, i = b[i:i+8], i + 8
        elif wt == 2: L, i = _varint(b, i); v, i = b[i:i+L], i + L
        elif wt == 5: v, i = b[i:i+4], i + 4
        else: raise ValueError(wt)
        yield f, wt, v
user_defined = set()
for f, wt, v in _fields(P2.read_bytes()):
    if f != 1 or wt != 2: continue
    piece, ptype = None, 1
    for sf, swt, sv in _fields(v):
        if sf == 1 and swt == 2: piece = sv.decode("utf-8", "replace")
        elif sf == 3 and swt == 0: ptype = sv
    if piece and ptype == 4 and not piece.startswith("<|"): user_defined.add(piece)
print(f"user-defined (injected) pieces detected: {len(user_defined):,}  (expected 2,000)")

lines = [l.strip() for l in open(HELDOUT, encoding="utf-8", errors="replace") if l.strip()]
lines = random.Random(1337).sample(lines, min(N_LINES, len(lines)))
lines = [" ".join(MARK.sub(" ", l).split()) for l in lines]
words = sum(len(l.split()) for l in lines)

def scan(proc, inj):
    nxt = Counter(); lone = before_inj = 0; inj_start = inj_mid = 0
    for ps in proc.encode(lines, out_type=str):
        for k, p in enumerate(ps):
            if p == B:
                lone += 1
                q = ps[k + 1] if k + 1 < len(ps) else "<end>"
                nxt[q] += 1
                if q in inj: before_inj += 1
            elif p in inj:
                if k > 0 and ps[k - 1] == B: inj_start += 1
                else: inj_mid += 1
    return lone, before_inj, nxt, inj_start, inj_mid

lone, before, nxt, i_start, i_mid = scan(sp, user_defined)
lone0, _, nxt0, _, _ = scan(sz, set())
print(f"\n{len(lines):,} lines, {words:,} words")
print(f"P2 lone ▁ tokens: {lone:,} ({100*lone/words:.2f} per 100 words) | 0-injection: {lone0:,} ({100*lone0/words:.2f})")
print(f"  ...of P2's, directly in front of an injected term: {before:,} ({100*before/max(lone,1):.1f}%)  <- fixable by anchoring")
print(f"  ...in front of something else:                     {lone-before:,} ({100*(lone-before)/max(lone,1):.1f}%)")
print(f"Injected-term hits: at a word start {i_start:,} | inside a word {i_mid:,}")
extra = sum(max(0, c - nxt0.get(q, 0)) for q, c in nxt.items())
print(f"Lone ▁ tokens P2 has that the 0-injection tokenizer does not: {extra:,} "
      f"({100*extra/max(lone-lone0,1):.0f}% of the gap) - these are the ones injection causes")
print("\nTop 30 pieces that follow a lone ▁ in P2 (* = injected term):")
for q, c in nxt.most_common(30):
    print(f"  {'*' if q in user_defined else ' '} {q!r:28s} {c:8,}   (0-injection: {nxt0.get(q, 0):,})")
