!pip -q install sentencepiece sacremoses transformers
import re, os, csv, json, time, random, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from google.colab import drive
drive.mount('/content/drive')
b1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
h2 = {'P2_with_wiki (CURRENT)': b1 / 'P2_FINAL_tokenizer_with_wiki' / 'tokenizer.model', 'P2_pre_wiki': b1 / 'P2_FINAL_tokenizer' / 'tokenizer.model', 'zero_injection (tok_0)': b1 / 'mixed_sample_models' / 'tokenizer_0' / 'tokenizer.model', 'floor200_N2000 (sweep)': b1 / 'floor_grid_models' / 'tokenizer_floor200_N2000' / 'tokenizer.model', 'vanilla_with_wiki': b1 / 'P2_VANILLA_tokenizer_with_wiki' / 'tokenizer.model'}
o1 = 'P2_with_wiki (CURRENT)'
p2 = 'zero_injection (tok_0)'
k1 = {'BioGPT': 'microsoft/biogpt', 'PubMedBERT': 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext', 'SciBERT': 'allenai/scibert_scivocab_uncased'}
j1 = b1 / 'full_corpus_heldout.txt'
s1 = b1 / 'mesh_full_descriptors.tsv'
i1 = b1 / 'pubmed_2026_eval_sample.tsv'
u1 = b1 / 'FULL_TEST_RESULTS'
d2 = False
f2 = 20000 if d2 else None
c1 = 1000
g2 = 1337
import sentencepiece as spm
from transformers import AutoTokenizer
u1.mkdir(parents=True, exist_ok=True)
i2 = time.time()

def x6():
    return f'[{(time.time() - i2) / 60:5.1f} min]'

a1 = '▁'
p1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
q1 = re.compile('(' + '|'.join((re.escape(j5) for j5 in p1)) + ')')

def y6(p6):
    return ' '.join(q1.sub(' ', p6).split())

print('=' * 78)
print('0) TOKENIZERS')
print('=' * 78)

class SPTok:

    def __init__(self, name, path):
        self.name, self.kind = (name, 'sp')
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(path))
        self.unk = self.sp.unk_id()
        self.marker_ids = {j5: self.sp.piece_to_id(j5) for j5 in p1}
        self.has_markers = all((m4 != self.unk for m4 in self.marker_ids.values()))
        self.vocab = self.sp.get_piece_size()

    def pieces(self, text):
        if not self.has_markers:
            return self.sp.encode(text, out_type=str)
        y5 = []
        for n3 in q1.split(text):
            if not n3:
                continue
            if n3 in self.marker_ids:
                y5.append(n3)
            elif n3.strip():
                y5.extend(self.sp.encode(n3, out_type=str))
        return y5

    def pieces_batch(self, texts):
        if not self.has_markers or not any(('<|' in b7 for b7 in texts)):
            return self.sp.encode(list(texts), out_type=str)
        return [self.pieces(b7) if '<|' in b7 else self.sp.encode(b7, out_type=str) for b7 in texts]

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
        return [self.tok.tokenize(b7) for b7 in texts]

    def is_unk(self, p):
        return p == self.unk_str

j2 = {}
for name, path in h2.items():
    if path.exists():
        j2[name] = SPTok(name, path)
        print(f'  OK   {name:28s} vocab {j2[name].vocab:,}  markers as single tokens: {j2[name].has_markers}')
    else:
        print(f'  --   {name:28s} not found ({path}) - skipped')
for name, repo in k1.items():
    try:
        j2[name] = HFTok(name, repo)
        print(f'  OK   {name:28s} vocab {j2[name].vocab:,}  ({repo})')
    except Exception as u3:
        print(f'  --   {name:28s} could not load ({u3}) - skipped')
assert o1 in j2 and 'BioGPT' in j2, 'Need at least the current P2 tokenizer and BioGPT.'

def r5(g6):
    return len(g6)


def q5(g6):
    return sum((1 for p in g6 if p != a1))


def h5(g6):
    return sum((1 for p in g6 if p == a1))


def r2(y2, m4):
    j6 = p6 = 0
    while True:
        x7 = y2[m4]
        m4 += 1
        j6 |= (x7 & 127) << p6
        if not x7 & 128:
            return (j6, m4)
        p6 += 7


def q2(y2):
    m4 = 0
    while m4 < len(y2):
        c7, m4 = r2(y2, m4)
        x3, v7 = (c7 >> 3, c7 & 7)
        if v7 == 0:
            j7, m4 = r2(y2, m4)
        elif v7 == 1:
            j7, m4 = (y2[m4:m4 + 8], m4 + 8)
        elif v7 == 2:
            n1, m4 = r2(y2, m4)
            j7, m4 = (y2[m4:m4 + n1], m4 + n1)
        elif v7 == 5:
            j7, m4 = (y2[m4:m4 + 4], m4 + 4)
        else:
            raise ValueError(v7)
        yield (x3, v7, j7)


def q4(path):
    y5 = []
    for x3, v7, j7 in q2(Path(path).read_bytes()):
        if x3 != 1 or v7 != 2:
            continue
        e6, h6 = (None, 1)
        for s6, a7, z6 in q2(j7):
            if s6 == 1 and a7 == 2:
                e6 = z6.decode('utf-8', 'replace')
            elif s6 == 3 and a7 == 0:
                h6 = z6
        if e6 is not None and h6 == 4 and (e6 not in p1):
            y5.append(e6)
    return y5

l1 = q4(h2[o1])
m1 = set(l1)
print(f'\n  Injected terms in {o1}: {len(l1):,}')
e2 = {'settings': {'quick': d2, 'sample_lines': f2, 'boot': c1, 'seed': g2}}
print('\n' + '=' * 78)
print('1) HELD-OUT PUBMED FERTILITY')
print('=' * 78)
k6 = []
with open(j1, encoding='utf-8', errors='replace') as x3:
    for f5 in x3:
        f5 = f5.strip()
        if f5:
            k6.append(f5)
if f2 and len(k6) > f2:
    k6 = random.Random(g2).sample(k6, f2)
clean = [y6(d5) for d5 in k6]
o2 = np.array([len(d5.split()) for d5 in k6], dtype=np.int64)
n2 = np.array([len(d5.split()) for d5 in clean], dtype=np.int64)
d1 = np.array([len(d5.encode('utf-8')) for d5 in clean], dtype=np.int64)
print(f'  {len(k6):,} lines | words incl. markers {o2.sum():,} | words {n2.sum():,} | marker words {o2.sum() - n2.sum():,}')
x1 = {}
l2 = {}
k2 = {}
a4 = {}
g1 = 5000
for name, f7 in j2.items():
    b7 = time.time()
    e5 = np.zeros(len(k6), np.int64)
    w6 = np.zeros(len(k6), np.int64)
    j4 = np.zeros(len(k6), np.int64)
    i5 = 0
    h7 = 0
    i7 = Counter() if f7.kind == 'sp' else None
    for p6 in range(0, len(k6), g1):
        z1 = f7.pieces_batch(k6[p6:p6 + g1])
        y1 = f7.pieces_batch(clean[p6:p6 + g1])
        for b5, (f6, a6) in enumerate(zip(z1, y1)):
            e5[p6 + b5] = q5(f6) if f7.kind == 'sp' else len(f6)
            w6[p6 + b5] = q5(a6) if f7.kind == 'sp' else len(a6)
            j4[p6 + b5] = len(a6)
            i5 += h5(a6) if f7.kind == 'sp' else 0
            h7 += sum((1 for p in a6 if f7.is_unk(p)))
            if i7 is not None:
                i7.update(a6)
        if p6 // g1 % 10 == 0:
            print(f'    {x6()} {name}: {min(p6 + g1, len(k6)):,}/{len(k6):,}')
    x1[name] = j4
    l2[name] = i7
    k2[name] = h7
    a4[name] = {'LEGACY': e5.sum() / o2.sum(), 'STRIP': w6.sum() / n2.sum(), 'HONEST': j4.sum() / n2.sum(), 'bytes_per_token': d1.sum() / j4.sum(), 'tokens_honest': int(j4.sum()), 'lone_boundary_tokens': int(i5), 'unk_tokens': int(h7)}
    print(f'  {x6()} {name} done in {(time.time() - b7) / 60:.1f} min')
print(f"\n  {'tokenizer':28s}{'LEGACY':>9s}{'STRIP':>9s}{'HONEST':>9s}{'bytes/tok':>10s}{'lone ▁':>10s}{'<unk>':>8s}")
for name, j6 in a4.items():
    print(f"  {name:28s}{j6['LEGACY']:9.4f}{j6['STRIP']:9.4f}{j6['HONEST']:9.4f}{j6['bytes_per_token']:10.3f}{j6['lone_boundary_tokens']:10,}{j6['unk_tokens']:8,}")

def h3(s2, y2, p7, x4=c1, q6=g2):
    m6 = np.random.default_rng(q6)
    p5 = len(p7)
    q3 = np.empty(x4)
    for m4 in range(x4):
        o4 = m6.integers(0, p5, p5)
        w7 = p7[o4].sum()
        q3[m4] = s2[o4].sum() / w7 - y2[o4].sum() / w7
    return (float(np.percentile(q3, 2.5)), float(np.percentile(q3, 97.5)))


def p3(t2, b3):
    s2, y2 = (x1[t2], x1[b3])
    y3, z3 = (s2.sum() / n2.sum(), y2.sum() / n2.sum())
    g5, i4 = h3(s2, y2, n2)
    b6 = 100 * (y3 / z3 - 1)
    return {'a': t2, 'b': b3, 'fert_a': y3, 'fert_b': z3, 'diff': y3 - z3, 'ci95': [g5, i4], 'pct': b6, 'significant': not g5 <= 0 <= i4}

h1 = {}
for x5 in ['BioGPT', p2, 'PubMedBERT', 'SciBERT', 'vanilla_with_wiki']:
    if x5 in x1 and x5 != o1:
        h1[x5] = p3(o1, x5)
print(f'\n  HONEST fertility, {o1} vs others (negative = P2 needs fewer tokens):')
for b5, i3 in h1.items():
    print(f"   vs {b5:24s} P2 {i3['fert_a']:.4f} vs {i3['fert_b']:.4f}  diff {i3['diff']:+.4f} [{i3['ci95'][0]:+.4f}, {i3['ci95'][1]:+.4f}]  = {i3['pct']:+.2f}%  {('significant' if i3['significant'] else 'NOT significant')}")
e2['heldout'] = {'lines': len(k6), 'words': int(n2.sum()), 'fertility': a4, 'comparisons': h1}
print('\n' + '=' * 78)
print('2) FRESH 2026 PUBMED CORPUS')
print('=' * 78)
if i1.exists():
    s3 = []
    with open(i1, encoding='utf-8', errors='replace') as x3:
        l6 = csv.DictReader(x3, delimiter='\t')
        for j6 in l6:
            b7 = f"{(j6.get('title_tok') or '').strip()} {(j6.get('abstract_tok') or '').strip()}".strip()
            if b7:
                s3.append(' '.join(b7.split()))
    q7 = np.array([len(q3.split()) for q3 in s3])
    z2 = np.array([len(q3.encode('utf-8')) for q3 in s3])
    f4 = {}
    for name, f7 in j2.items():
        g4 = np.array([len(p) for p in f7.pieces_batch(s3)])
        f4[name] = {'HONEST': g4.sum() / q7.sum(), 'bytes_per_token': z2.sum() / g4.sum(), 'per_doc': g4}
        print(f"  {name:28s} HONEST fertility {f4[name]['HONEST']:.4f}   bytes/token {f4[name]['bytes_per_token']:.3f}")
    s2, y2 = (f4[o1]['per_doc'], f4['BioGPT']['per_doc'])
    g5, i4 = h3(s2, y2, q7)
    b6 = 100 * (f4[o1]['HONEST'] / f4['BioGPT']['HONEST'] - 1)
    print(f'  P2 vs BioGPT on 2026 text: {b6:+.2f}%  diff CI [{g5:+.4f}, {i4:+.4f}]')
    e2['fresh_2026'] = {'docs': len(s3), 'words': int(q7.sum()), 'fertility': {b5: {c5: o7 for c5, o7 in j7.items() if c5 != 'per_doc'} for b5, j7 in f4.items()}, 'p2_vs_biogpt_pct': b6, 'ci95_diff': [g5, i4]}
else:
    print(f'  Not found: {i1} - copy pubmed_2026_eval_sample.tsv there to include this section.')
print('\n' + '=' * 78)
print('3) MeSH - all descriptor terms')
print('=' * 78)
k5 = []
with open(s1, encoding='utf-8', errors='replace') as x3:
    l6 = csv.DictReader(x3, delimiter='\t')
    for j6 in l6:
        b7 = (j6.get('deinverted_variant') or j6.get('original_term') or '').strip()
        if b7:
            k5.append(b7)
print(f'  Loaded {len(k5):,} MeSH terms (expected 27,455)')
t1 = {}
l5 = {}
for k3 in ['lowercase (legacy)', 'original case']:
    d7 = [b7.lower() for b7 in k5] if k3.startswith('lower') else k5
    d6 = {}
    for name, f7 in j2.items():
        w1 = f7.pieces_batch(d7)
        j4 = np.array([len(p) for p in w1])
        t3 = np.array([q5(p) if f7.kind == 'sp' else len(p) for p in w1])
        d6[name] = (j4, t3)
        if k3 == 'original case':
            l5[name] = j4
    print(f"\n  [{k3}]  {'tokenizer':28s}{'HONEST':>9s}{'lone▁ dropped':>15s}{'% 1 token':>11s}")
    t1[k3] = {}
    for name, (j4, t3) in d6.items():
        t1[k3][name] = {'HONEST': float(j4.mean()), 'lone_dropped': float(t3.mean()), 'pct_single': float(100 * (j4 == 1).mean())}
        print(f"  {'':22s}{name:28s}{j4.mean():9.3f}{t3.mean():15.3f}{100 * (j4 == 1).mean():10.1f}%")
    for x5 in ['BioGPT', p2]:
        if x5 in d6:
            s2, y2 = (d6[o1][0].astype(float), d6[x5][0].astype(float))
            m6 = np.random.default_rng(g2)
            p5 = len(s2)
            q3 = np.empty(c1)
            for m4 in range(c1):
                o4 = m6.integers(0, p5, p5)
                q3[m4] = s2[o4].mean() - y2[o4].mean()
            g5, i4 = np.percentile(q3, [2.5, 97.5])
            b6 = 100 * (s2.mean() / y2.mean() - 1)
            d3 = int((s2 < y2).sum())
            t7 = int((s2 > y2).sum())
            print(f'   HONEST P2 vs {x5}: {s2.mean():.3f} vs {y2.mean():.3f}  ({b6:+.2f}%)  CI [{g5:+.3f}, {i4:+.3f}]  terms better {d3:,} / worse {t7:,} / same {p5 - d3 - t7:,}')
            t1[k3][f'P2_vs_{x5}'] = {'pct': b6, 'ci95': [float(g5), float(i4)], 'terms_better': d3, 'terms_worse': t7}
e2['mesh'] = t1
print('\n' + '=' * 78)
print("4) P1's CATEGORY LISTS + numeric/dosage strings (HONEST pieces per item)")
print('=' * 78)
e1 = {'A long single words': ['phosphodiesterase', 'dehydrogenase', 'immunodeficiency', 'glucuronidase', 'aminotransferase', 'acetyltransferase', 'phosphatidylethanolamine', 'hydroxymethylglutaryl', 'cyclophosphamide', 'dexamethasone', 'methylprednisolone', 'carboxypeptidase', 'acetylcholinesterase', 'phosphofructokinase', 'immunoglobulin', 'cardiomyopathy', 'atherosclerosis', 'glomerulonephritis', 'encephalopathy', 'thrombocytopenia'], 'B hyphenated (Moses form)': ['beta - adrenergic', 'alpha - fetoprotein', 'gamma - aminobutyric', 'beta - galactosidase', 'beta - lactamase', 'alpha - tocopherol', 'dose - dependent', 'double - blind', 'placebo - controlled', 'receptor - mediated', 'cell - mediated', 'single - stranded', 'double - stranded', 'enzyme - linked', 'membrane - bound', 'dose - response', 'cross - reactivity', 'antigen - specific', 'amino - terminal', 'cell - surface'], 'B hyphenated (raw form)': ['beta-adrenergic', 'alpha-fetoprotein', 'gamma-aminobutyric', 'beta-galactosidase', 'beta-lactamase', 'dose-dependent', 'double-blind', 'placebo-controlled', 'receptor-mediated', 'single-stranded'], 'C abbreviations': ['DNA', 'RNA', 'mRNA', 'tRNA', 'ATP', 'ADP', 'AMP', 'GTP', 'NADPH', 'NADH', 'NAD', 'CoA', 'EDTA', 'NaCl', 'cAMP', 'IL-6', 'IL-2', 'IL-1', 'IL-4', 'CD4', 'CD8', 'CD3', 'CD45', 'p53', 'IGF-1', 'AP-1', 'P450', 'LDL', 'HDL', 'CO2', 'O2'], 'D multi-word phrases': ['polymerase chain reaction', 'central nervous system', 'acute myocardial infarction', 'magnetic resonance imaging', 'systemic lupus erythematosus', 'polyacrylamide gel electrophoresis', 'enzyme - linked immunosorbent assay', 'randomized controlled trial', 'blood brain barrier', 'tumor necrosis factor', 'epidermal growth factor', 'coronary artery disease', 'congestive heart failure', 'squamous cell carcinoma', 'cerebrospinal fluid', 'bone marrow transplantation', 'computed tomography scan', 'in situ hybridization', 'high performance liquid chromatography', 'peripheral blood mononuclear cells'], 'numeric / dosage': ['5mg/kg', '200mcg', '2.5mg', '10mg/day', '500mg twice daily', '0.9% NaCl', '150mEq/L', '1.5 mL', 'IV 20mg/hr', '40 units/mL', 'q.i.d.', 'b.i.d.', '100,000 IU', '3.2 g/dL']}
m3 = []
f1 = {}
for l3, w4 in e1.items():
    f1[l3] = {}
    for l7 in ['as written', 'lowercase']:
        y4 = w4 if l7 == 'as written' else [m4.lower() for m4 in w4]
        f5 = f'  {l3:26s} {l7:10s}'
        for name, f7 in j2.items():
            w1 = f7.pieces_batch(y4)
            g4 = [len(p) for p in w1]
            f1[l3][f'{name} | {l7}'] = sum(g4) / len(g4)
            for v4, p in zip(y4, w1):
                m3.append([l3, l7, v4, name, len(p), q5(p) if f7.kind == 'sp' else len(p), ' '.join(p)])
            f5 += f" {name.split(' ')[0][:10]:>10s} {sum(g4) / len(g4):5.2f}"
        print(f5)
print('  (Old Category D numbers for reference, LEGACY counting: control 3.150, the wrong-list 6,000 build 2.200.)')
e2['categories'] = f1
print('\n' + '=' * 78)
print('5) INJECTED-TERM AUDIT')
print('=' * 78)
e7 = [p.replace(a1, ' ').strip() for p in l1]
e3 = j2['BioGPT']
f3 = [len(p) for p in e3.pieces_batch(e7)]
b8 = [len(p) for p in j2[p2].pieces_batch(e7)] if p2 in j2 else [None] * len(l1)
z5 = [len(p) for p in j2[o1].pieces_batch(e7)]

def t6(b7):
    x3 = []
    if re.search('[()\\[\\]{}]', b7):
        x3.append('bracket')
    if re.search('[,;:]|\\s/\\s', b7):
        x3.append('punctuation , ; : /')
    if re.search('www\\.|https?:|\\.(org|com|net|gov|edu|uk|ac)\\b', b7):
        x3.append('url')
    if len(b7.split()) >= 4:
        x3.append('4+ words')
    if re.fullmatch('[\\d\\W_]+', b7):
        x3.append('digits/punct only')
    return x3

r7 = Counter((p7 for d5 in clean for p7 in d5.split()))
u4 = Counter()
t4 = Counter()
k4 = defaultdict(Counter)
u6 = {p for p in l1 if a1 not in p}
r1 = max((len(p) for p in u6), default=0)
for p7, i3 in r7.items():
    n1 = len(p7)
    r6 = set()
    for m4 in range(n1):
        for z4 in range(m4 + 2, min(n1, m4 + r1) + 1):
            p6 = p7[m4:z4]
            if p6 != p7 and p6 in u6 and (p6 not in r6):
                r6.add(p6)
                k4[p6][p7] += i3
                (u4 if m4 == 0 else t4)[p6] += i3
x2 = []
for p, b7, a3, a8, i6 in zip(l1, e7, f3, b8, z5):
    s7 = r7[p] if p in u6 else None
    s4, r4 = (u4[p], t4[p])
    c4 = t6(b7)
    if p in u6 and s4 + r4 > (s7 or 0):
        c4.append('mostly inside other words')
    x2.append({'term': b7, 'words': len(b7.split()), 'p2_pieces': i6, 'zero_inj_pieces': a8, 'biogpt_pieces': a3, 'as_whole_word': s7 if s7 is not None else '', 'inside_at_word_start': s4 if p in u6 else '', 'inside_mid_word': r4 if p in u6 else '', 'flags': '; '.join(c4), 'top_hosts': '; '.join((f'{g4} x{i3}' for g4, i3 in k4[p].most_common(4)))})
p5 = len(x2)
d4 = Counter((x3 for s2 in x2 for x3 in s2['flags'].split('; ') if x3))
u2 = sum((1 for s2 in x2 if s2['biogpt_pieces'] <= 1))
v2 = sum((1 for s2 in x2 if s2['zero_inj_pieces'] == 1))
print(f'  Terms: {p5:,}')
print(f'  BioGPT already keeps as 1 token: {u2:,} ({100 * u2 / p5:.1f}%)   0-injection already 1 token: {v2:,}')
print(f'  Shape / behaviour flags:')
for b5, j7 in d4.most_common():
    print(f'    {b5:28s} {j7:5,}')
o3 = sum((1 for s2 in x2 if not s2['flags']))
print(f'  Terms with no flag at all: {o3:,} of {p5:,}')
print('  Examples by flag:')
for b5 in d4:
    v3 = [s2['term'] for s2 in x2 if b5 in s2['flags']][:6]
    print(f'    {b5:28s} {v3}')
l4 = Counter()
h4 = Counter()
if p2 in j2:
    n7 = list(r7)
    a2 = j2[o1].pieces_batch(n7)
    c2 = j2[p2].pieces_batch(n7)
    for p7, s2, z7 in zip(n7, a2, c2):
        if len(s2) > len(z7) and any((x7 in m1 for x7 in s2)) and (p7 not in m1):
            l4[p7] = r7[p7]
        elif len(s2) < len(z7):
            h4[p7] = r7[p7]
    g7 = sum(r7.values())
    print(f'\n  Word occurrences made WORSE by an injected term (vs 0-injection): {sum(l4.values()):,} ({100 * sum(l4.values()) / g7:.2f}% of words, {len(l4):,} distinct words)')
    print(f'  Word occurrences made BETTER (fewer pieces than 0-injection):     {sum(h4.values()):,} ({100 * sum(h4.values()) / g7:.2f}% of words, {len(h4):,} distinct words)')
    print('  Most frequent words made worse:')
    for p7, i3 in l4.most_common(25):
        print(f'    {p7:24s} x{i3:<7,} P2 {j2[o1].pieces(p7)}   0-inj {j2[p2].pieces(p7)}')
e2['injected_audit'] = {'terms': p5, 'biogpt_already_single': u2, 'zero_inj_already_single': v2, 'flags': dict(d4), 'no_flag': o3, 'word_occ_made_worse': int(sum(l4.values())), 'word_occ_made_better': int(sum(h4.values())), 'lone_boundary_tokens_heldout': a4[o1]['lone_boundary_tokens']}
print('\n' + '=' * 78)
print('6) ROUND-TRIP encode -> decode (P2, first 20,000 lines, markers removed)')
print('=' * 78)
v6 = j2[o1].sp
n6 = clean[:20000]
w3 = u5 = 0
x5 = []
for d5 in n6:
    q3 = ' '.join(v6.decode(v6.encode(d5)).split())
    if q3 == d5:
        w3 += 1
    elif q3 == ' '.join(unicodedata.normalize('NFKC', d5).split()):
        u5 += 1
    else:
        x5.append((d5, q3))
print(f'  exact: {100 * w3 / len(n6):.2f}%   differs only by Unicode NFKC normalisation: {100 * u5 / len(n6):.2f}%   other differences: {100 * len(x5) / len(n6):.2f}%')

def b4(s2, y2):
    m4 = next((b5 for b5 in range(min(len(s2), len(y2))) if s2[b5] != y2[b5]), min(len(s2), len(y2)))
    return (s2[max(0, m4 - 25):m4 + 25], y2[max(0, m4 - 25):m4 + 25])

for s2, q3 in x5[:8]:
    x7, y7 = b4(s2, q3)
    print(f'    original: ...{x7}...\n    decoded : ...{y7}...')
e2['round_trip'] = {'lines': len(n6), 'exact_pct': 100 * w3 / len(n6), 'nfkc_only_pct': 100 * u5 / len(n6), 'other_pct': 100 * len(x5) / len(n6)}
print('\n' + '=' * 78)
print('7) VOCABULARY USAGE on the held-out text')
print('=' * 78)
m2 = {}
for name, f7 in j2.items():
    if f7.kind != 'sp':
        continue
    i7 = l2[name]
    m7 = [f7.sp.id_to_piece(m4) for m4 in range(f7.vocab)]
    t5 = [p for p in m7 if i7[p] == 0]
    p4 = sum((1 for p in l1 if i7[p] == 0)) if name == o1 else None
    m2[name] = {'vocab': f7.vocab, 'never_used': len(t5), 'pct_never_used': 100 * len(t5) / f7.vocab}
    n5 = f'  {name:28s} never used: {len(t5):6,} of {f7.vocab:,} ({100 * len(t5) / f7.vocab:.2f}%)'
    if p4 is not None:
        n5 += f'   injected terms never matched: {p4:,} of {len(l1):,}'
        m2[name]['injected_never_matched'] = p4
    print(n5)
e2['vocab_usage'] = m2
print('\n' + '=' * 78)
print('8) SCOREBOARD - plain language')
print('=' * 78)
z3 = a4['BioGPT']
e4 = a4[o1]
print(f"  Where the old '1.12 vs 1.18' came from (held-out PubMed, {o1} vs BioGPT):")
for o6 in ['LEGACY', 'STRIP', 'HONEST']:
    print(f'    {o6:7s} P2 {e4[o6]:.4f}  BioGPT {z3[o6]:.4f}  -> P2 {100 * (e4[o6] / z3[o6] - 1):+.2f}%')
i3 = h1['BioGPT']
k7 = 'P2 needs FEWER tokens than BioGPT' if i3['diff'] < 0 else 'P2 needs MORE tokens than BioGPT'
print(f"\n  FERTILITY (HONEST): {k7}: {i3['pct']:+.2f}%  ({('statistically significant' if i3['significant'] else 'not significant')})")
if p2 in h1:
    z7 = h1[p2]
    print(f"  Effect of the 2,000 injected terms (P2 vs 0-injection, HONEST): {z7['pct']:+.2f}% ({('significant' if z7['significant'] else 'not significant')}) - negative means injection helps")
j5 = t1['original case'].get('P2_vs_BioGPT')
m5 = t1['lowercase (legacy)'].get('P2_vs_BioGPT')
if j5:
    print(f"  MeSH (HONEST, original case): P2 vs BioGPT {j5['pct']:+.2f}%  CI {['%+.3f' % x7 for x7 in j5['ci95']]}")
if m5:
    print(f"  MeSH (HONEST, lowercase):     P2 vs BioGPT {m5['pct']:+.2f}%  CI {['%+.3f' % x7 for x7 in m5['ci95']]}")
o5 = t1['original case'].get(f'P2_vs_{p2}')
if o5:
    print(f"  MeSH effect of injection (P2 vs 0-injection, original case): {o5['pct']:+.2f}%")
r3 = [b5 for b5 in f1['D multi-word phrases'] if b5.startswith(o1) and 'lowercase' in b5]
g3 = [b5 for b5 in f1['D multi-word phrases'] if b5.startswith('BioGPT') and 'lowercase' in b5]
if r3 and g3:
    c6, c3 = (f1['D multi-word phrases'][r3[0]], f1['D multi-word phrases'][g3[0]])
    print(f'  Category D (lowercase, HONEST): P2 {c6:.2f} vs BioGPT {c3:.2f} pieces/phrase ({100 * (c6 / c3 - 1):+.1f}%)')
n4 = e2['injected_audit']
print(f"  Injected list: {n4['biogpt_already_single']:,} of {n4['terms']:,} already single tokens in BioGPT; {n4['terms'] - n4['no_flag']:,} carry a warning flag; words made worse {n4['word_occ_made_worse']:,} vs made better {n4['word_occ_made_better']:,}")
print(f"  Lone '▁' tokens P2 adds on held-out text: {e4['lone_boundary_tokens']:,} ({100 * e4['lone_boundary_tokens'] / n2.sum():.2f} per 100 words)")
print(f"  Round-trip exact {e2['round_trip']['exact_pct']:.1f}%, NFKC-only {e2['round_trip']['nfkc_only_pct']:.1f}%, other {e2['round_trip']['other_pct']:.1f}%")

def a5(w5):
    if isinstance(w5, (np.integer,)):
        return int(w5)
    if isinstance(w5, (np.floating,)):
        return float(w5)
    if isinstance(w5, np.ndarray):
        return w5.tolist()
    return str(w5)

(u1 / 'FULL_TEST_summary.json').write_text(json.dumps(e2, indent=2, default=a5))
with open(u1 / 'injected_terms_audit.csv', 'w', newline='', encoding='utf-8') as x3:
    u7 = csv.DictWriter(x3, fieldnames=list(x2[0].keys()))
    u7.writeheader()
    u7.writerows(x2)
with open(u1 / 'category_items.csv', 'w', newline='', encoding='utf-8') as x3:
    u7 = csv.writer(x3)
    u7.writerow(['category', 'variant', 'item', 'tokenizer', 'pieces_honest', 'pieces_lone_dropped', 'pieces'])
    u7.writerows(m3)
if l4:
    with open(u1 / 'words_made_worse.csv', 'w', newline='', encoding='utf-8') as x3:
        u7 = csv.writer(x3)
        u7.writerow(['word', 'count', 'p2_pieces', 'zero_inj_pieces'])
        for p7, j3 in l4.most_common():
            u7.writerow([p7, j3, ' '.join(j2[o1].pieces(p7)), ' '.join(j2[p2].pieces(p7))])
with open(u1 / 'mesh_per_term.csv', 'w', newline='', encoding='utf-8') as x3:
    s5 = list(l5)
    u7 = csv.writer(x3)
    u7.writerow(['term'] + s5)
    for m4, b7 in enumerate(k5):
        u7.writerow([b7] + [int(l5[v5][m4]) for v5 in s5])
print(f'\n{x6()} DONE. Everything saved in {u1}')
print('Paste this whole output back to Claude.')
