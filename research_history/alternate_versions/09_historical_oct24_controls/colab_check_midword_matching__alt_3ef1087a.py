!pip -q install sentencepiece
import re, csv, json, random
from collections import Counter, defaultdict
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
b1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
g1 = b1 / 'P2_FINAL_tokenizer_with_wiki' / 'tokenizer.model'
k1 = b1 / 'mixed_sample_models' / 'tokenizer_0' / 'tokenizer.model'
d1 = b1 / 'full_corpus_heldout.txt'
f1 = b1 / 'injected_terms_vs_biogpt'
h1 = 20000
i1 = 1337
import sentencepiece as spm
f1.mkdir(parents=True, exist_ok=True)
for m2 in (g1, k1, d1):
    assert m2.exists(), f'missing: {m2}'
STRUCTURE_TOKENS = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
j1 = re.compile('|'.join((re.escape(h3) for h3 in STRUCTURE_TOKENS)))
a1 = '▁'

def m1(p1, b2):
    v2 = y2 = 0
    while True:
        s3 = p1[b2]
        b2 += 1
        v2 |= (s3 & 127) << y2
        if not s3 & 128:
            return (v2, b2)
        y2 += 7


def l1(p1):
    b2 = 0
    while b2 < len(p1):
        i3, b2 = m1(p1, b2)
        u1, r3 = (i3 >> 3, i3 & 7)
        if r3 == 0:
            m3, b2 = m1(p1, b2)
        elif r3 == 1:
            m3, b2 = (p1[b2:b2 + 8], b2 + 8)
        elif r3 == 2:
            e1, b2 = m1(p1, b2)
            m3, b2 = (p1[b2:b2 + e1], b2 + e1)
        elif r3 == 5:
            m3, b2 = (p1[b2:b2 + 4], b2 + 4)
        else:
            raise ValueError(r3)
        yield (u1, r3, m3)


def d2(p2):
    l2 = []
    for u1, r3, m3 in l1(Path(p2).read_bytes()):
        if u1 != 1 or r3 != 2:
            continue
        q2, u2 = (None, 1)
        for b3, g3, f3 in l1(m3):
            if b3 == 1 and g3 == 2:
                q2 = f3.decode('utf-8', 'replace')
            elif b3 == 3 and g3 == 0:
                u2 = f3
        if q2 is not None and u2 == 4 and (q2 not in STRUCTURE_TOKENS):
            l2.append(q2)
    return l2

d3 = spm.SentencePieceProcessor()
d3.load(str(g1))
e3 = spm.SentencePieceProcessor()
e3.load(str(k1))
r2 = d2(g1)
c2 = set(r2)
c3 = {m2 for m2 in r2 if a1 not in m2}
print(f'Injected terms: {len(r2)}  (single-word: {len(c3)}, multi-word: {len(r2) - len(c3)})')

def k3(s2, j3):
    return [m2 for m2 in s2.encode(j3, out_type=str) if m2 != a1]

print('\n1) How common words are split (P2 vs 0-injection):')
for n3 in ['bovine', 'substantial', 'investigating', 'proteolytic', 'absorption', 'translation', 'translational', 'epithelial', 'morphological', 'pharmacological', 'infarction', 'axonal', 'navigating', 'analytic', 'postoperatively']:
    print(f'   {n3:16s} P2 {d3.encode(n3, out_type=str)!s:40s} 0-inj {e3.encode(n3, out_type=str)}')
w2 = random.Random(i1)
z2 = []
k2 = 0
with open(d1, encoding='utf-8', errors='replace') as u1:
    for i2 in u1:
        i2 = i2.strip()
        if not i2:
            continue
        k2 += 1
        if len(z2) < h1:
            z2.append(i2)
        else:
            g2 = w2.randint(0, k2 - 1)
            if g2 < h1:
                z2[g2] = i2
z2 = [' '.join(j1.sub(' ', h2).split()) for h2 in z2]
o3 = Counter((n3 for h2 in z2 for n3 in h2.split()))
l3 = sum(o3.values())
print(f'\nSample: {len(z2):,} lines, {l3:,} words, {len(o3):,} distinct words')
f2 = Counter()
y1 = defaultdict(Counter)
for n3, s1 in o3.items():
    e1 = len(n3)
    a3 = set()
    for b2 in range(e1):
        for g2 in range(b2 + 2, e1 + 1):
            y2 = n3[b2:g2]
            if y2 != n3 and y2 in c3 and (y2 not in a3):
                a3.add(y2)
                f2[y2] += s1
                y1[y2][n3] += s1
x2 = []
for h3 in c3:
    p3, e2 = (o3[h3], f2[h3])
    x2.append({'term': h3, 'as_whole_word': p3, 'inside_other_words': e2, 'inside_share': e2 / (p3 + e2) if p3 + e2 else 0.0, 'top_host_words': '; '.join((f'{v1} x{s1}' for v1, s1 in y1[h3].most_common(5)))})
x2.sort(key=lambda v2: v2['inside_other_words'], reverse=True)
r1 = [v2 for v2 in x2 if v2['inside_other_words'] > v2['as_whole_word']]
print('\n2) Single-word injected terms that occur more often INSIDE other words than on their own:')
print(f'   {len(r1)} of {len(c3)} terms')
print(f"   occurrences inside other words: {sum((v2['inside_other_words'] for v2 in x2)):,}   as whole words: {sum((v2['as_whole_word'] for v2 in x2)):,}")
print('   Worst 20:')
for v2 in x2[:20]:
    print(f"   {v2['term']:18s} whole x{v2['as_whole_word']:<6,} inside x{v2['inside_other_words']:<7,} e.g. {v2['top_host_words'][:70]}")
z1 = Counter()
x1 = Counter()
for n3, s1 in o3.items():
    n1, q1 = (d3.encode(n3, out_type=str), e3.encode(n3, out_type=str))
    if len(n1) > len(q1) and any((m2 in c2 for m2 in n1)) and (n3 not in c2):
        z1[n3] = s1
    elif len(n1) < len(q1):
        x1[n3] = s1
a2, w1 = (sum(z1.values()), sum(x1.values()))
print('\n3) Word occurrences in the sample:')
print(f'   made WORSE by an injected term (P2 splits more than 0-injection): {a2:,} = {100 * a2 / l3:.2f}% of all words, {len(z1):,} distinct words')
print(f'   made better (P2 needs fewer pieces than 0-injection):           {w1:,} = {100 * w1 / l3:.2f}% of all words, {len(x1):,} distinct words')
print('   Most frequent words made worse:')
for n3, s1 in z1.most_common(20):
    print(f'   {n3:22s} x{s1:<6,} P2 {d3.encode(n3, out_type=str)}  vs 0-inj {e3.encode(n3, out_type=str)}')
c1 = 5543418

def t1(s2):
    o1 = j2 = 0
    for h2 in z2:
        t2 = s2.encode(h2, out_type=str)
        o1 += len(t2)
        j2 += sum((1 for m2 in t2 if m2 == a1))
    return (o1, j2)

n2, o2 = t1(d3)
t3, u3 = t1(e3)
print('\n4) Total tokens on the sample (markers stripped):')
print(f"   {'':34s}{'every id':>12s}{'lone ▁ dropped':>16s}{'lone ▁ ids':>12s}")
print(f"   {'P2 (with wiki)':34s}{n2:12,}{n2 - o2:16,}{o2:12,}")
print(f"   {'0-injection':34s}{t3:12,}{t3 - u3:16,}{u3:12,}")
print(f"   {'BioGPT (previous cell)':34s}{c1:12,}")
print(f'   Fertility, every id:      P2 {n2 / l3:.4f}   0-inj {t3 / l3:.4f}   BioGPT {c1 / l3:.4f}')
print(f'   Fertility, lone ▁ dropped: P2 {(n2 - o2) / l3:.4f}   0-inj {(t3 - u3) / l3:.4f}')
print("   (Check: the 'lone ▁ dropped' P2 number should match the previous cell's 1.1293.)")
with open(f1 / 'midword_matching_by_term.csv', 'w', newline='', encoding='utf-8') as u1:
    q3 = csv.DictWriter(u1, fieldnames=list(x2[0].keys()))
    q3.writeheader()
    q3.writerows(x2)
with open(f1 / 'words_made_worse.csv', 'w', newline='', encoding='utf-8') as u1:
    q3 = csv.writer(u1)
    q3.writerow(['word', 'count', 'p2_pieces', 'zero_inj_pieces'])
    for n3, s1 in z1.most_common():
        q3.writerow([n3, s1, ' '.join(d3.encode(n3, out_type=str)), ' '.join(e3.encode(n3, out_type=str))])
(f1 / 'midword_summary.json').write_text(json.dumps({'sample_lines': len(z2), 'words': l3, 'terms_mostly_inside_other_words': len(r1), 'single_word_terms': len(c3), 'word_occurrences_made_worse': a2, 'pct_words_made_worse': 100 * a2 / l3, 'word_occurrences_made_better': w1, 'pct_words_made_better': 100 * w1 / l3, 'p2_tokens_every_id': n2, 'p2_lone_boundary_ids': o2, 'zero_inj_tokens_every_id': t3, 'zero_inj_lone_boundary_ids': u3, 'biogpt_tokens_same_sample': c1}, indent=2))
print(f'\nSaved to {f1}: midword_matching_by_term.csv, words_made_worse.csv, midword_summary.json')
