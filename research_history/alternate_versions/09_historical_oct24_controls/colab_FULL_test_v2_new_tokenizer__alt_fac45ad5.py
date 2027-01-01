!pip -q install sentencepiece sacremoses transformers
import re, os, csv, json, time, random, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from google.colab import drive
drive.mount('/content/drive')
b1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
i2 = {'P2_v2 (NEW, fixed)': b1 / 'P2_v2_tokenizer' / 'tokenizer.model', 'P2_with_wiki (old)': b1 / 'P2_FINAL_tokenizer_with_wiki' / 'tokenizer.model', 'P2_pre_wiki': b1 / 'P2_FINAL_tokenizer' / 'tokenizer.model', 'zero_injection (tok_0)': b1 / 'mixed_sample_models' / 'tokenizer_0' / 'tokenizer.model', 'floor200_N2000 (sweep)': b1 / 'floor_grid_models' / 'tokenizer_floor200_N2000' / 'tokenizer.model', 'vanilla_with_wiki': b1 / 'P2_VANILLA_tokenizer_with_wiki' / 'tokenizer.model'}
o1 = 'P2_v2 (NEW, fixed)'
u1 = 'P2_with_wiki (old)'
q2 = 'zero_injection (tok_0)'
k1 = {'BioGPT': 'microsoft/biogpt', 'PubMedBERT': 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext', 'SciBERT': 'allenai/scibert_scivocab_uncased'}
j1 = b1 / 'full_corpus_heldout.txt'
s1 = b1 / 'mesh_full_descriptors.tsv'
i1 = b1 / 'pubmed_2026_eval_sample.tsv'
w1 = b1 / 'FULL_TEST_RESULTS_v2'
e2 = False
g2 = 20000 if e2 else None
c1 = 1000
h2 = 1337
import sentencepiece as spm
from transformers import AutoTokenizer
w1.mkdir(parents=True, exist_ok=True)
j2 = time.time()

def y6():
    return f'[{(time.time() - j2) / 60:5.1f} min]'

a1 = '▁'
p1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
q1 = re.compile('(' + '|'.join((re.escape(k5) for k5 in p1)) + ')')

def z6(q6):
    return ' '.join(q1.sub(' ', q6).split())

print('=' * 78)
print('0) TOKENIZERS')
print('=' * 78)

class SPTok:

    def __init__(self, name, path):
        self.name, self.kind = (name, 'sp')
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(path))
        self.unk = self.sp.unk_id()
        self.marker_ids = {k5: self.sp.piece_to_id(k5) for k5 in p1}
        self.has_markers = all((n4 != self.unk for n4 in self.marker_ids.values()))
        self.vocab = self.sp.get_piece_size()

    def pieces(self, text):
        if not self.has_markers:
            return self.sp.encode(text, out_type=str)
        z5 = []
        for o3 in q1.split(text):
            if not o3:
                continue
            if o3 in self.marker_ids:
                z5.append(o3)
            elif o3.strip():
                z5.extend(self.sp.encode(o3, out_type=str))
        return z5

    def pieces_batch(self, texts):
        if not self.has_markers or not any(('<|' in c7 for c7 in texts)):
            return self.sp.encode(list(texts), out_type=str)
        return [self.pieces(c7) if '<|' in c7 else self.sp.encode(c7, out_type=str) for c7 in texts]

    def is_unk(self, p):
        return self.sp.piece_to_id(p) == self.unk


class HFTok:

    def __init__(self, name, repo):
        self.name, self.kind = (name, 'hf')
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.unk_str = self.tok.unk_token
        self.vocab = len(self.tok)
        self.has_markers = False

    def pieces(self, text):
        return self.tok.tokenize(text)

    def pieces_batch(self, texts):
        return [self.tok.tokenize(c7) for c7 in texts]

    def is_unk(self, p):
        return p == self.unk_str

k2 = {}
for name, path in i2.items():
    if path.exists():
        k2[name] = SPTok(name, path)
        print(f'  OK   {name:28s} vocab {k2[name].vocab:,}  markers as single tokens: {k2[name].has_markers}')
    else:
        print(f'  --   {name:28s} not found ({path}) - skipped')
for name, repo in k1.items():
    try:
        k2[name] = HFTok(name, repo)
        print(f'  OK   {name:28s} vocab {k2[name].vocab:,}  ({repo})')
    except Exception as v3:
        print(f'  --   {name:28s} could not load ({v3}) - skipped')
assert o1 in k2 and 'BioGPT' in k2, 'Need at least the current P2 tokenizer and BioGPT.'

def s5(h6):
    return len(h6)


def r5(h6):
    return sum((1 for p in h6 if p != a1))


def i5(h6):
    return sum((1 for p in h6 if p == a1))


def s2(z2, n4):
    k6 = q6 = 0
    while True:
        y7 = z2[n4]
        n4 += 1
        k6 |= (y7 & 127) << q6
        if not y7 & 128:
            return (k6, n4)
        q6 += 7


def r2(z2):
    n4 = 0
    while n4 < len(z2):
        d7, n4 = s2(z2, n4)
        y3, w7 = (d7 >> 3, d7 & 7)
        if w7 == 0:
            k7, n4 = s2(z2, n4)
        elif w7 == 1:
            k7, n4 = (z2[n4:n4 + 8], n4 + 8)
        elif w7 == 2:
            n1, n4 = s2(z2, n4)
            k7, n4 = (z2[n4:n4 + n1], n4 + n1)
        elif w7 == 5:
            k7, n4 = (z2[n4:n4 + 4], n4 + 4)
        else:
            raise ValueError(w7)
        yield (y3, w7, k7)


def r4(path):
    z5 = []
    for y3, w7, k7 in r2(Path(path).read_bytes()):
        if y3 != 1 or w7 != 2:
            continue
        f6, i6 = (None, 1)
        for t6, b7, a7 in r2(k7):
            if t6 == 1 and b7 == 2:
                f6 = a7.decode('utf-8', 'replace')
            elif t6 == 3 and b7 == 0:
                i6 = a7
        if f6 is not None and i6 == 4 and (f6 not in p1):
            z5.append(f6)
    return z5

l1 = r4(i2[u1])
m1 = set(l1)
print(f'\n  Old injected list (from {u1}): {len(l1):,} terms - P2_v2 injects none')
f2 = {'settings': {'quick': e2, 'sample_lines': g2, 'boot': c1, 'seed': h2}}
print('\n' + '=' * 78)
print('1) HELD-OUT PUBMED FERTILITY')
print('=' * 78)
l6 = []
with open(j1, encoding='utf-8', errors='replace') as y3:
    for g5 in y3:
        g5 = g5.strip()
        if g5:
            l6.append(g5)
if g2 and len(l6) > g2:
    l6 = random.Random(h2).sample(l6, g2)
clean = [z6(e5) for e5 in l6]
p2 = np.array([len(e5.split()) for e5 in l6], dtype=np.int64)
o2 = np.array([len(e5.split()) for e5 in clean], dtype=np.int64)
d1 = np.array([len(e5.encode('utf-8')) for e5 in clean], dtype=np.int64)
print(f'  {len(l6):,} lines | words incl. markers {p2.sum():,} | words {o2.sum():,} | marker words {p2.sum() - o2.sum():,}')
y1 = {}
m2 = {}
l2 = {}
b4 = {}
g1 = 5000
for name, g7 in k2.items():
    c7 = time.time()
    f5 = np.zeros(len(l6), np.int64)
    x6 = np.zeros(len(l6), np.int64)
    k4 = np.zeros(len(l6), np.int64)
    j5 = 0
    i7 = 0
    j7 = Counter() if g7.kind == 'sp' else None
    for q6 in range(0, len(l6), g1):
        a2 = g7.pieces_batch(l6[q6:q6 + g1])
        z1 = g7.pieces_batch(clean[q6:q6 + g1])
        for c5, (g6, b6) in enumerate(zip(a2, z1)):
            f5[q6 + c5] = r5(g6) if g7.kind == 'sp' else len(g6)
            x6[q6 + c5] = r5(b6) if g7.kind == 'sp' else len(b6)
            k4[q6 + c5] = len(b6)
            j5 += i5(b6) if g7.kind == 'sp' else 0
            i7 += sum((1 for p in b6 if g7.is_unk(p)))
            if j7 is not None:
                j7.update(b6)
        if q6 // g1 % 10 == 0:
            print(f'    {y6()} {name}: {min(q6 + g1, len(l6)):,}/{len(l6):,}')
    y1[name] = k4
    m2[name] = j7
    l2[name] = i7
    b4[name] = {'LEGACY': f5.sum() / p2.sum(), 'STRIP': x6.sum() / o2.sum(), 'HONEST': k4.sum() / o2.sum(), 'bytes_per_token': d1.sum() / k4.sum(), 'tokens_honest': int(k4.sum()), 'lone_boundary_tokens': int(j5), 'unk_tokens': int(i7)}
    print(f'  {y6()} {name} done in {(time.time() - c7) / 60:.1f} min')
print(f"\n  {'tokenizer':28s}{'LEGACY':>9s}{'STRIP':>9s}{'HONEST':>9s}{'bytes/tok':>10s}{'lone ▁':>10s}{'<unk>':>8s}")
for name, k6 in b4.items():
    print(f"  {name:28s}{k6['LEGACY']:9.4f}{k6['STRIP']:9.4f}{k6['HONEST']:9.4f}{k6['bytes_per_token']:10.3f}{k6['lone_boundary_tokens']:10,}{k6['unk_tokens']:8,}")

def i3(t2, z2, q7, y4=c1, r6=h2):
    n6 = np.random.default_rng(r6)
    q5 = len(q7)
    r3 = np.empty(y4)
    for n4 in range(y4):
        p4 = n6.integers(0, q5, q5)
        x7 = q7[p4].sum()
        r3[n4] = t2[p4].sum() / x7 - z2[p4].sum() / x7
    return (float(np.percentile(r3, 2.5)), float(np.percentile(r3, 97.5)))


def q3(u2, c3):
    t2, z2 = (y1[u2], y1[c3])
    z3, a4 = (t2.sum() / o2.sum(), z2.sum() / o2.sum())
    h5, j4 = i3(t2, z2, o2)
    c6 = 100 * (z3 / a4 - 1)
    return {'a': u2, 'b': c3, 'fert_a': z3, 'fert_b': a4, 'diff': z3 - a4, 'ci95': [h5, j4], 'pct': c6, 'significant': not h5 <= 0 <= j4}

h1 = {}
for y5 in ['BioGPT', q2, u1, 'PubMedBERT', 'SciBERT', 'vanilla_with_wiki']:
    if y5 in y1 and y5 != o1:
        h1[y5] = q3(o1, y5)
print(f'\n  HONEST fertility, {o1} vs others (negative = P2 needs fewer tokens):')
for c5, j3 in h1.items():
    print(f"   vs {c5:24s} P2 {j3['fert_a']:.4f} vs {j3['fert_b']:.4f}  diff {j3['diff']:+.4f} [{j3['ci95'][0]:+.4f}, {j3['ci95'][1]:+.4f}]  = {j3['pct']:+.2f}%  {('significant' if j3['significant'] else 'NOT significant')}")
f2['heldout'] = {'lines': len(l6), 'words': int(o2.sum()), 'fertility': b4, 'comparisons': h1}
print('\n' + '=' * 78)
print('2) FRESH 2026 PUBMED CORPUS')
print('=' * 78)
if i1.exists():
    t3 = []
    with open(i1, encoding='utf-8', errors='replace') as y3:
        m6 = csv.DictReader(y3, delimiter='\t')
        for k6 in m6:
            c7 = f"{(k6.get('title_tok') or '').strip()} {(k6.get('abstract_tok') or '').strip()}".strip()
            if c7:
                t3.append(' '.join(c7.split()))
    r7 = np.array([len(r3.split()) for r3 in t3])
    a3 = np.array([len(r3.encode('utf-8')) for r3 in t3])
    g4 = {}
    for name, g7 in k2.items():
        h4 = np.array([len(p) for p in g7.pieces_batch(t3)])
        g4[name] = {'HONEST': h4.sum() / r7.sum(), 'bytes_per_token': a3.sum() / h4.sum(), 'per_doc': h4}
        print(f"  {name:28s} HONEST fertility {g4[name]['HONEST']:.4f}   bytes/token {g4[name]['bytes_per_token']:.3f}")
    t2, z2 = (g4[o1]['per_doc'], g4['BioGPT']['per_doc'])
    h5, j4 = i3(t2, z2, r7)
    c6 = 100 * (g4[o1]['HONEST'] / g4['BioGPT']['HONEST'] - 1)
    print(f'  P2 vs BioGPT on 2026 text: {c6:+.2f}%  diff CI [{h5:+.4f}, {j4:+.4f}]')
    f2['fresh_2026'] = {'docs': len(t3), 'words': int(r7.sum()), 'fertility': {c5: {d5: p7 for d5, p7 in k7.items() if d5 != 'per_doc'} for c5, k7 in g4.items()}, 'p2_vs_biogpt_pct': c6, 'ci95_diff': [h5, j4]}
else:
    print(f'  Not found: {i1} - copy pubmed_2026_eval_sample.tsv there to include this section.')
print('\n' + '=' * 78)
print('3) MeSH - all descriptor terms')
print('=' * 78)
l5 = []
with open(s1, encoding='utf-8', errors='replace') as y3:
    m6 = csv.DictReader(y3, delimiter='\t')
    for k6 in m6:
        c7 = (k6.get('deinverted_variant') or k6.get('original_term') or '').strip()
        if c7:
            l5.append(c7)
print(f'  Loaded {len(l5):,} MeSH terms (expected 27,455)')
t1 = {}
m5 = {}
for l3 in ['lowercase (legacy)', 'original case']:
    e7 = [c7.lower() for c7 in l5] if l3.startswith('lower') else l5
    e6 = {}
    for name, g7 in k2.items():
        x1 = g7.pieces_batch(e7)
        k4 = np.array([len(p) for p in x1])
        u3 = np.array([r5(p) if g7.kind == 'sp' else len(p) for p in x1])
        e6[name] = (k4, u3)
        if l3 == 'original case':
            m5[name] = k4
    print(f"\n  [{l3}]  {'tokenizer':28s}{'HONEST':>9s}{'lone▁ dropped':>15s}{'% 1 token':>11s}")
    t1[l3] = {}
    for name, (k4, u3) in e6.items():
        t1[l3][name] = {'HONEST': float(k4.mean()), 'lone_dropped': float(u3.mean()), 'pct_single': float(100 * (k4 == 1).mean())}
        print(f"  {'':22s}{name:28s}{k4.mean():9.3f}{u3.mean():15.3f}{100 * (k4 == 1).mean():10.1f}%")
    for y5 in ['BioGPT', q2, u1]:
        if y5 in e6:
            t2, z2 = (e6[o1][0].astype(float), e6[y5][0].astype(float))
            n6 = np.random.default_rng(h2)
            q5 = len(t2)
            r3 = np.empty(c1)
            for n4 in range(c1):
                p4 = n6.integers(0, q5, q5)
                r3[n4] = t2[p4].mean() - z2[p4].mean()
            h5, j4 = np.percentile(r3, [2.5, 97.5])
            c6 = 100 * (t2.mean() / z2.mean() - 1)
            e3 = int((t2 < z2).sum())
            u7 = int((t2 > z2).sum())
            print(f'   HONEST P2 vs {y5}: {t2.mean():.3f} vs {z2.mean():.3f}  ({c6:+.2f}%)  CI [{h5:+.3f}, {j4:+.3f}]  terms better {e3:,} / worse {u7:,} / same {q5 - e3 - u7:,}')
            t1[l3][f'P2_vs_{y5}'] = {'pct': c6, 'ci95': [float(h5), float(j4)], 'terms_better': e3, 'terms_worse': u7}
f2['mesh'] = t1
print('\n' + '=' * 78)
print("4) P1's CATEGORY LISTS + numeric/dosage strings (HONEST pieces per item)")
print('=' * 78)
e1 = {'A long single words': ['phosphodiesterase', 'dehydrogenase', 'immunodeficiency', 'glucuronidase', 'aminotransferase', 'acetyltransferase', 'phosphatidylethanolamine', 'hydroxymethylglutaryl', 'cyclophosphamide', 'dexamethasone', 'methylprednisolone', 'carboxypeptidase', 'acetylcholinesterase', 'phosphofructokinase', 'immunoglobulin', 'cardiomyopathy', 'atherosclerosis', 'glomerulonephritis', 'encephalopathy', 'thrombocytopenia'], 'B hyphenated (Moses form)': ['beta - adrenergic', 'alpha - fetoprotein', 'gamma - aminobutyric', 'beta - galactosidase', 'beta - lactamase', 'alpha - tocopherol', 'dose - dependent', 'double - blind', 'placebo - controlled', 'receptor - mediated', 'cell - mediated', 'single - stranded', 'double - stranded', 'enzyme - linked', 'membrane - bound', 'dose - response', 'cross - reactivity', 'antigen - specific', 'amino - terminal', 'cell - surface'], 'B hyphenated (raw form)': ['beta-adrenergic', 'alpha-fetoprotein', 'gamma-aminobutyric', 'beta-galactosidase', 'beta-lactamase', 'dose-dependent', 'double-blind', 'placebo-controlled', 'receptor-mediated', 'single-stranded'], 'C abbreviations': ['DNA', 'RNA', 'mRNA', 'tRNA', 'ATP', 'ADP', 'AMP', 'GTP', 'NADPH', 'NADH', 'NAD', 'CoA', 'EDTA', 'NaCl', 'cAMP', 'IL-6', 'IL-2', 'IL-1', 'IL-4', 'CD4', 'CD8', 'CD3', 'CD45', 'p53', 'IGF-1', 'AP-1', 'P450', 'LDL', 'HDL', 'CO2', 'O2'], 'D multi-word phrases': ['polymerase chain reaction', 'central nervous system', 'acute myocardial infarction', 'magnetic resonance imaging', 'systemic lupus erythematosus', 'polyacrylamide gel electrophoresis', 'enzyme - linked immunosorbent assay', 'randomized controlled trial', 'blood brain barrier', 'tumor necrosis factor', 'epidermal growth factor', 'coronary artery disease', 'congestive heart failure', 'squamous cell carcinoma', 'cerebrospinal fluid', 'bone marrow transplantation', 'computed tomography scan', 'in situ hybridization', 'high performance liquid chromatography', 'peripheral blood mononuclear cells'], 'numeric / dosage': ['5mg/kg', '200mcg', '2.5mg', '10mg/day', '500mg twice daily', '0.9% NaCl', '150mEq/L', '1.5 mL', 'IV 20mg/hr', '40 units/mL', 'q.i.d.', 'b.i.d.', '100,000 IU', '3.2 g/dL']}
n3 = []
f1 = {}
for m3, x4 in e1.items():
    f1[m3] = {}
    for m7 in ['as written', 'lowercase']:
        z4 = x4 if m7 == 'as written' else [n4.lower() for n4 in x4]
        g5 = f'  {m3:26s} {m7:10s}'
        for name, g7 in k2.items():
            x1 = g7.pieces_batch(z4)
            h4 = [len(p) for p in x1]
            f1[m3][f'{name} | {m7}'] = sum(h4) / len(h4)
            for w4, p in zip(z4, x1):
                n3.append([m3, m7, w4, name, len(p), r5(p) if g7.kind == 'sp' else len(p), ' '.join(p)])
            g5 += f" {name.split(' ')[0][:10]:>10s} {sum(h4) / len(h4):5.2f}"
        print(g5)
print('  (Old Category D numbers for reference, LEGACY counting: control 3.150, the wrong-list 6,000 build 2.200.)')
f2['categories'] = f1
print('\n' + '=' * 78)
print('5) INJECTED-TERM AUDIT')
print('=' * 78)
f7 = [p.replace(a1, ' ').strip() for p in l1]
f3 = k2['BioGPT']
g3 = [len(p) for p in f3.pieces_batch(f7)]
c8 = [len(p) for p in k2[q2].pieces_batch(f7)] if q2 in k2 else [None] * len(l1)
a6 = [len(p) for p in k2[o1].pieces_batch(f7)]

def u6(c7):
    y3 = []
    if re.search('[()\\[\\]{}]', c7):
        y3.append('bracket')
    if re.search('[,;:]|\\s/\\s', c7):
        y3.append('punctuation , ; : /')
    if re.search('www\\.|https?:|\\.(org|com|net|gov|edu|uk|ac)\\b', c7):
        y3.append('url')
    if len(c7.split()) >= 4:
        y3.append('4+ words')
    if re.fullmatch('[\\d\\W_]+', c7):
        y3.append('digits/punct only')
    return y3

s7 = Counter((q7 for e5 in clean for q7 in e5.split()))
v4 = Counter()
u4 = Counter()
l4 = defaultdict(Counter)
v6 = {p for p in l1 if a1 not in p}
r1 = max((len(p) for p in v6), default=0)
for q7, j3 in s7.items():
    n1 = len(q7)
    s6 = set()
    for n4 in range(n1):
        for a5 in range(n4 + 2, min(n1, n4 + r1) + 1):
            q6 = q7[n4:a5]
            if q6 != q7 and q6 in v6 and (q6 not in s6):
                s6.add(q6)
                l4[q6][q7] += j3
                (v4 if n4 == 0 else u4)[q6] += j3
y2 = []
for p, c7, b3, b8, j6 in zip(l1, f7, g3, c8, a6):
    t7 = s7[p] if p in v6 else None
    t4, s4 = (v4[p], u4[p])
    d4 = u6(c7)
    if p in v6 and t4 + s4 > (t7 or 0):
        d4.append('mostly inside other words')
    y2.append({'term': c7, 'words': len(c7.split()), 'p2_pieces': j6, 'zero_inj_pieces': b8, 'biogpt_pieces': b3, 'as_whole_word': t7 if t7 is not None else '', 'inside_at_word_start': t4 if p in v6 else '', 'inside_mid_word': s4 if p in v6 else '', 'flags': '; '.join(d4), 'top_hosts': '; '.join((f'{h4} x{j3}' for h4, j3 in l4[p].most_common(4)))})
q5 = len(y2)
e4 = Counter((y3 for t2 in y2 for y3 in t2['flags'].split('; ') if y3))
v2 = sum((1 for t2 in y2 if t2['biogpt_pieces'] <= 1))
x2 = sum((1 for t2 in y2 if t2['zero_inj_pieces'] == 1))
print(f'  Terms: {q5:,}')
print(f'  BioGPT already keeps as 1 token: {v2:,} ({100 * v2 / max(q5, 1):.1f}%)   0-injection already 1 token: {x2:,}')
print(f'  Shape / behaviour flags:')
for c5, k7 in e4.most_common():
    print(f'    {c5:28s} {k7:5,}')
p3 = sum((1 for t2 in y2 if not t2['flags']))
print(f'  Terms with no flag at all: {p3:,} of {q5:,}')
print('  Examples by flag:')
for c5 in e4:
    w3 = [t2['term'] for t2 in y2 if c5 in t2['flags']][:6]
    print(f'    {c5:28s} {w3}')
m4 = Counter()
i4 = Counter()
if q2 in k2:
    o7 = list(s7)
    c2 = k2[o1].pieces_batch(o7)
    d2 = k2[q2].pieces_batch(o7)
    for q7, t2, a8 in zip(o7, c2, d2):
        if len(t2) > len(a8) and any((y7 in m1 for y7 in t2)) and (q7 not in m1):
            m4[q7] = s7[q7]
        elif len(t2) < len(a8):
            i4[q7] = s7[q7]
    h7 = sum(s7.values())
    print(f'\n  Word occurrences made WORSE by an injected term (vs 0-injection): {sum(m4.values()):,} ({100 * sum(m4.values()) / h7:.2f}% of words, {len(m4):,} distinct words)')
    print(f'  Word occurrences made BETTER (fewer pieces than 0-injection):     {sum(i4.values()):,} ({100 * sum(i4.values()) / h7:.2f}% of words, {len(i4):,} distinct words)')
    print('  Most frequent words made worse:')
    for q7, j3 in m4.most_common(25):
        print(f'    {q7:24s} x{j3:<7,} P2 {k2[o1].pieces(q7)}   0-inj {k2[q2].pieces(q7)}')
f2['injected_audit'] = {'terms': q5, 'biogpt_already_single': v2, 'zero_inj_already_single': x2, 'flags': dict(e4), 'no_flag': p3, 'word_occ_made_worse': int(sum(m4.values())), 'word_occ_made_better': int(sum(i4.values())), 'lone_boundary_tokens_heldout': b4[o1]['lone_boundary_tokens']}
print('\n' + '=' * 78)
print('6) ROUND-TRIP encode -> decode (P2, first 20,000 lines, markers removed)')
print('=' * 78)
w6 = k2[o1].sp
o6 = clean[:20000]
x3 = v5 = 0
y5 = []
for e5 in o6:
    r3 = ' '.join(w6.decode(w6.encode(e5)).split())
    if r3 == e5:
        x3 += 1
    elif r3 == ' '.join(unicodedata.normalize('NFKC', e5).split()):
        v5 += 1
    else:
        y5.append((e5, r3))
print(f'  exact: {100 * x3 / len(o6):.2f}%   differs only by Unicode NFKC normalisation: {100 * v5 / len(o6):.2f}%   other differences: {100 * len(y5) / len(o6):.2f}%')

def c4(t2, z2):
    n4 = next((c5 for c5 in range(min(len(t2), len(z2))) if t2[c5] != z2[c5]), min(len(t2), len(z2)))
    return (t2[max(0, n4 - 25):n4 + 25], z2[max(0, n4 - 25):n4 + 25])

for t2, r3 in y5[:8]:
    y7, z7 = c4(t2, r3)
    print(f'    original: ...{y7}...\n    decoded : ...{z7}...')
f2['round_trip'] = {'lines': len(o6), 'exact_pct': 100 * x3 / len(o6), 'nfkc_only_pct': 100 * v5 / len(o6), 'other_pct': 100 * len(y5) / len(o6)}
print('\n' + '=' * 78)
print('7) VOCABULARY USAGE on the held-out text')
print('=' * 78)
n2 = {}
for name, g7 in k2.items():
    if g7.kind != 'sp':
        continue
    j7 = m2[name]
    n7 = [g7.sp.id_to_piece(n4) for n4 in range(g7.vocab)]
    u5 = [p for p in n7 if j7[p] == 0]
    q4 = sum((1 for p in l1 if j7[p] == 0)) if name == o1 else None
    n2[name] = {'vocab': g7.vocab, 'never_used': len(u5), 'pct_never_used': 100 * len(u5) / g7.vocab}
    o5 = f'  {name:28s} never used: {len(u5):6,} of {g7.vocab:,} ({100 * len(u5) / g7.vocab:.2f}%)'
    if q4 is not None:
        o5 += f'   injected terms never matched: {q4:,} of {len(l1):,}'
        n2[name]['injected_never_matched'] = q4
    print(o5)
f2['vocab_usage'] = n2
print('\n' + '=' * 78)
print('8) SCOREBOARD - plain language')
print('=' * 78)
a4 = b4['BioGPT']
f4 = b4[o1]
print(f"  Where the old '1.12 vs 1.18' came from (held-out PubMed, {o1} vs BioGPT):")
for p6 in ['LEGACY', 'STRIP', 'HONEST']:
    print(f'    {p6:7s} P2 {f4[p6]:.4f}  BioGPT {a4[p6]:.4f}  -> P2 {100 * (f4[p6] / a4[p6] - 1):+.2f}%')
j3 = h1['BioGPT']
l7 = 'P2 needs FEWER tokens than BioGPT' if j3['diff'] < 0 else 'P2 needs MORE tokens than BioGPT'
print(f"\n  FERTILITY (HONEST): {l7}: {j3['pct']:+.2f}%  ({('statistically significant' if j3['significant'] else 'not significant')})")
if q2 in h1:
    a8 = h1[q2]
    print(f"  P2_v2 vs the old no-injection tokenizer tok_0 (HONEST): {a8['pct']:+.2f}% ({('significant' if a8['significant'] else 'not significant')})")
    if u1 in h1:
        x5 = h1[u1]
        print(f"  P2_v2 vs the OLD P2 tokenizer (HONEST): {x5['pct']:+.2f}% ({('significant' if x5['significant'] else 'not significant')}) - negative means the fix helped")
k5 = t1['original case'].get('P2_vs_BioGPT')
n5 = t1['lowercase (legacy)'].get('P2_vs_BioGPT')
if k5:
    print(f"  MeSH (HONEST, original case): P2 vs BioGPT {k5['pct']:+.2f}%  CI {['%+.3f' % y7 for y7 in k5['ci95']]}")
if n5:
    print(f"  MeSH (HONEST, lowercase):     P2 vs BioGPT {n5['pct']:+.2f}%  CI {['%+.3f' % y7 for y7 in n5['ci95']]}")
p5 = t1['original case'].get(f'P2_vs_{q2}')
if p5:
    print(f"  MeSH, P2_v2 vs tok_0 (original case): {p5['pct']:+.2f}%")
s3 = [c5 for c5 in f1['D multi-word phrases'] if c5.startswith(o1) and 'lowercase' in c5]
h3 = [c5 for c5 in f1['D multi-word phrases'] if c5.startswith('BioGPT') and 'lowercase' in c5]
if s3 and h3:
    d6, d3 = (f1['D multi-word phrases'][s3[0]], f1['D multi-word phrases'][h3[0]])
    print(f'  Category D (lowercase, HONEST): P2 {d6:.2f} vs BioGPT {d3:.2f} pieces/phrase ({100 * (d6 / d3 - 1):+.1f}%)')
o4 = f2['injected_audit']
print(f"  Injected list: {o4['biogpt_already_single']:,} of {o4['terms']:,} already single tokens in BioGPT; {o4['terms'] - o4['no_flag']:,} carry a warning flag; words made worse {o4['word_occ_made_worse']:,} vs made better {o4['word_occ_made_better']:,}")
print(f"  Lone '▁' tokens P2 adds on held-out text: {f4['lone_boundary_tokens']:,} ({100 * f4['lone_boundary_tokens'] / o2.sum():.2f} per 100 words)")
print(f"  Round-trip exact {f2['round_trip']['exact_pct']:.1f}%, NFKC-only {f2['round_trip']['nfkc_only_pct']:.1f}%, other {f2['round_trip']['other_pct']:.1f}%")

def b5(x5):
    if isinstance(x5, (np.integer,)):
        return int(x5)
    if isinstance(x5, (np.floating,)):
        return float(x5)
    if isinstance(x5, np.ndarray):
        return x5.tolist()
    return str(x5)

(w1 / 'FULL_TEST_summary.json').write_text(json.dumps(f2, indent=2, default=b5))
with open(w1 / 'injected_terms_audit.csv', 'w', newline='', encoding='utf-8') as y3:
    v7 = csv.DictWriter(y3, fieldnames=list(y2[0].keys()))
    v7.writeheader()
    v7.writerows(y2)
with open(w1 / 'category_items.csv', 'w', newline='', encoding='utf-8') as y3:
    v7 = csv.writer(y3)
    v7.writerow(['category', 'variant', 'item', 'tokenizer', 'pieces_honest', 'pieces_lone_dropped', 'pieces'])
    v7.writerows(n3)
if m4:
    with open(w1 / 'words_made_worse.csv', 'w', newline='', encoding='utf-8') as y3:
        v7 = csv.writer(y3)
        v7.writerow(['word', 'count', 'p2_pieces', 'zero_inj_pieces'])
        for q7, k3 in m4.most_common():
            v7.writerow([q7, k3, ' '.join(k2[o1].pieces(q7)), ' '.join(k2[q2].pieces(q7))])
with open(w1 / 'mesh_per_term.csv', 'w', newline='', encoding='utf-8') as y3:
    t5 = list(m5)
    v7 = csv.writer(y3)
    v7.writerow(['term'] + t5)
    for n4, c7 in enumerate(l5):
        v7.writerow([c7] + [int(m5[w5][n4]) for w5 in t5])
print(f'\n{y6()} DONE. Everything saved in {w1}')
print('Paste this whole output back to Claude.')
