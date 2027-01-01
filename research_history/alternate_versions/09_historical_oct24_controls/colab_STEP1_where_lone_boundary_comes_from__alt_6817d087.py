!pip -q install sentencepiece
import re, random
from collections import Counter
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
b1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
g1 = b1 / 'P2_FINAL_tokenizer_with_wiki' / 'tokenizer.model'
h1 = b1 / 'mixed_sample_models' / 'tokenizer_0' / 'tokenizer.model'
c1 = b1 / 'full_corpus_heldout.txt'
f1 = 20000
import sentencepiece as spm
a1 = '▁'
e1 = re.compile('<\\|(title|abstract|translated|background|methods|results|conclusions|endoftext)\\|>')
n2 = spm.SentencePieceProcessor(model_file=str(g1))
q2 = spm.SentencePieceProcessor(model_file=str(h1))

def j1(k1, q1):
    j2 = k2 = 0
    while True:
        w2 = k1[q1]
        q1 += 1
        j2 |= (w2 & 127) << k2
        if not w2 & 128:
            return (j2, q1)
        k2 += 7


def i1(k1):
    q1 = 0
    while q1 < len(k1):
        r2, q1 = j1(k1, q1)
        p1, v2 = (r2 >> 3, r2 & 7)
        if v2 == 0:
            t2, q1 = j1(k1, q1)
        elif v2 == 1:
            t2, q1 = (k1[q1:q1 + 8], q1 + 8)
        elif v2 == 2:
            d1, q1 = j1(k1, q1)
            t2, q1 = (k1[q1:q1 + d1], q1 + d1)
        elif v2 == 5:
            t2, q1 = (k1[q1:q1 + 4], q1 + 4)
        else:
            raise ValueError(v2)
        yield (p1, v2, t2)

s2 = set()
for p1, v2, t2 in i1(g1.read_bytes()):
    if p1 != 1 or v2 != 2:
        continue
    e2, h2 = (None, 1)
    for m2, p2, o2 in i1(t2):
        if m2 == 1 and p2 == 2:
            e2 = o2.decode('utf-8', 'replace')
        elif m2 == 3 and p2 == 0:
            h2 = o2
    if e2 and h2 == 4 and (not e2.startswith('<|')):
        s2.add(e2)
print(f'user-defined (injected) pieces detected: {len(s2):,}  (expected 2,000)')
y1 = [x1.strip() for x1 in open(c1, encoding='utf-8', errors='replace') if x1.strip()]
y1 = random.Random(1337).sample(y1, min(f1, len(y1)))
y1 = [' '.join(e1.sub(' ', x1).split()) for x1 in y1]
u2 = sum((len(x1.split()) for x1 in y1))

def l2(f2, t1):
    b2 = Counter()
    z1 = m1 = 0
    v1 = u1 = 0
    for g2 in f2.encode(y1, out_type=str):
        for w1, d2 in enumerate(g2):
            if d2 == a1:
                z1 += 1
                i2 = g2[w1 + 1] if w1 + 1 < len(g2) else '<end>'
                b2[i2] += 1
                if i2 in t1:
                    m1 += 1
            elif d2 in t1:
                if w1 > 0 and g2[w1 - 1] == a1:
                    v1 += 1
                else:
                    u1 += 1
    return (z1, m1, b2, v1, u1)

z1, l1, b2, s1, r1 = l2(n2, s2)
a2, _, c2, _, _ = l2(q2, set())
print(f'\n{len(y1):,} lines, {u2:,} words')
print(f'P2 lone ▁ tokens: {z1:,} ({100 * z1 / u2:.2f} per 100 words) | 0-injection: {a2:,} ({100 * a2 / u2:.2f})')
print(f"  ...of P2's, directly in front of an injected term: {l1:,} ({100 * l1 / max(z1, 1):.1f}%)  <- fixable by anchoring")
print(f'  ...in front of something else:                     {z1 - l1:,} ({100 * (z1 - l1) / max(z1, 1):.1f}%)')
print(f'Injected-term hits: at a word start {s1:,} | inside a word {r1:,}')
o1 = sum((max(0, n1 - c2.get(i2, 0)) for i2, n1 in b2.items()))
print(f'Lone ▁ tokens P2 has that the 0-injection tokenizer does not: {o1:,} ({100 * o1 / max(z1 - a2, 1):.0f}% of the gap) - these are the ones injection causes')
print('\nTop 30 pieces that follow a lone ▁ in P2 (* = injected term):')
for i2, n1 in b2.most_common(30):
    print(f"  {('*' if i2 in s2 else ' ')} {i2!r:28s} {n1:8,}   (0-injection: {c2.get(i2, 0):,})")
