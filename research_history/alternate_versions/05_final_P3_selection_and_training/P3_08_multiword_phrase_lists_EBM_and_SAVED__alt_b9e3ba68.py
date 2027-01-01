!pip -q install sentencepiece
import re, os, csv, json, time, random
from collections import Counter
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
import sentencepiece as spm
b1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
s1 = b1 / 'STEP3_fixed_recipe'
y1 = s1 / 'train_sample_no_markers.txt'
j1 = s1 / 'L_I_byte_fallback.model'
q1 = b1 / 'P2_ML_ranked_pool.tsv'
h1 = b1 / 'full_corpus_heldout.txt'
n1 = b1 / 'mesh_full_descriptors.tsv'
p1 = b1 / 'STEP5_multiword_injection'
x1 = t1 = g1 = None
r1 = 200
m1 = 30000
o1 = 30
v1 = [100, 250, 500]
f1, z1, u1 = (5000, 42000, 1337)
p1.mkdir(parents=True, exist_ok=True)
for k3 in (y1, j1, q1, h1, n1):
    assert k3.exists(), f'missing {k3}'
a1 = '▁'
k1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
l1 = re.compile('(' + '|'.join((re.escape(f3) for f3 in k1)) + ')')

def w3(r3):
    return ' '.join(l1.sub(' ', r3).split())


def y2(x3):
    return bool(re.search('[()\\[\\]{},;:]|\\s/\\s|www\\.|https?:|\\s-\\s', x3))

with open(q1, encoding='utf-8', errors='replace') as k2:
    s2 = k2.readline().rstrip('\n').split('\t')
print('pool columns:', s2)
e3 = [r2.lower() for r2 in s2]
z3 = s2.index(x1) if x1 else next((v2 for v2, r2 in enumerate(e3) if r2 in ('term', 'candidate', 'ngram', 'phrase', 'text')), None)
s3 = s2.index(t1) if t1 else next((v2 for v2, r2 in enumerate(e3) if 'ebm' in r2 or 'pred' in r2), None)
if s3 is None:
    s3 = next((v2 for v2, r2 in enumerate(e3) if 'score' in r2), None)
m2 = s2.index(g1) if g1 else next((v2 for v2, r2 in enumerate(e3) if r2 in ('frequency', 'freq', 'count')), None)
assert z3 is not None and s3 is not None and (m2 is not None), 'Set TERM_COL, SCORE_COL and FREQ_COL at the top.'
print(f"using term '{s2[z3]}', score '{s2[s3]}', frequency '{s2[m2]}' (floor {r1})")
e2 = []
with open(q1, encoding='utf-8', errors='replace') as k2:
    k2.readline()
    for c3 in k2:
        l3 = c3.rstrip('\n').split('\t')
        if len(l3) <= max(z3, s3, m2):
            continue
        x3 = ' '.join(l3[z3].split())
        h3 = len(x3.split())
        if 2 <= h3 <= 4 and (not y2(x3)):
            try:
                if float(l3[m2]) >= r1:
                    e2.append((float(l3[s3]), x3))
            except ValueError:
                pass
e2.sort(reverse=True)
u3 = set()
c4 = []
for r3, x3 in e2:
    if x3 not in u3:
        u3.add(x3)
        c4.append((r3, x3))
    if len(c4) >= m1:
        break
del e2
print(f'multi-word candidates with pool frequency >= {r1}, top by EBM: {len(c4):,}')
o2 = {}
for r3, x3 in c4:
    o2[x3] = (r3, x3)
    f2 = x3[0].upper() + x3[1:]
    if f2 != x3:
        o2[f2] = (r3, x3)
p2 = Counter()
b3 = sorted({len(k2.split()) for k2 in o2})
y3 = time.time()
with open(y1, encoding='utf-8') as n2:
    for z2, c3 in enumerate(n2):
        e4 = c3.split()
        for h3 in b3:
            for v2 in range(len(e4) - h3 + 1):
                q2 = ' '.join(e4[v2:v2 + h3])
                if q2 in o2:
                    p2[q2] += 1
        if z2 % 50000 == 0 and z2:
            print(f'  counted {z2:,} lines ({time.time() - y3:.0f}s)')
a2 = spm.SentencePieceProcessor(model_file=str(j1))
q3 = []
for l2, (r3, x3) in o2.items():
    d2 = p2[l2]
    if d2 < o1:
        continue
    m3 = len(a2.encode(l2))
    if m3 < 2:
        continue
    q3.append({'form': l2, 'term': x3, 'ebm': r3, 'freq': d2, 'pieces_without': m3, 'saved': d2 * (m3 - 1)})
print(f'forms passing frequency >= {o1} in the sample and split by the base tokenizer: {len(q3):,}')
if not q3:
    raise SystemExit('No eligible terms - lower POOL_MIN_FREQ / MIN_FREQ.')
print(f'  sizes that can be built: {[h3 for h3 in v1 if h3 <= len(q3)]}')
with open(p1 / 'eligible_terms.tsv', 'w', newline='', encoding='utf-8') as q2:
    g4 = csv.DictWriter(q2, fieldnames=list(q3[0].keys()), delimiter='\t')
    g4.writeheader()
    g4.writerows(sorted(q3, key=lambda o3: -o3['ebm']))
b2 = [o3['form'] for o3 in sorted(q3, key=lambda o3: -o3['ebm'])]
g2 = sorted((o3['ebm'] for o3 in q3))[len(q3) // 2] if q3 else 0
c2 = [o3['form'] for o3 in sorted([o3 for o3 in q3 if o3['ebm'] >= g2], key=lambda o3: -o3['saved'])]
d1 = {}
for h3 in v1:
    if len(b2) >= h3:
        d1[f'EBM_top{h3}'] = b2[:h3]
    if len(c2) >= h3:
        d1[f'SAVED_top{h3}'] = c2[:h3]
for z2, d4 in d1.items():
    (p1 / f'{z2}_terms.txt').write_text('\n'.join(d4), encoding='utf-8')
    print(f'  {z2:14s} {len(d4)} terms, e.g. {d4[:6]}')
t2 = [a3.strip() for a3 in open(h1, encoding='utf-8', errors='replace') if a3.strip()]
t2 = [w3(a3) for a3 in random.Random(u1).sample(t2, f1)]
f4 = sum((len(a3.split()) for a3 in t2))
g3 = []
with open(n1, encoding='utf-8', errors='replace') as k2:
    for o3 in csv.DictReader(k2, delimiter='\t'):
        x3 = (o3.get('deinverted_variant') or o3.get('original_term') or '').strip()
        if x3:
            g3.append(x3)
c1 = ['polymerase chain reaction', 'central nervous system', 'acute myocardial infarction', 'magnetic resonance imaging', 'systemic lupus erythematosus', 'polyacrylamide gel electrophoresis', 'enzyme - linked immunosorbent assay', 'randomized controlled trial', 'blood brain barrier', 'tumor necrosis factor', 'epidermal growth factor', 'coronary artery disease', 'congestive heart failure', 'squamous cell carcinoma', 'cerebrospinal fluid', 'bone marrow transplantation', 'computed tomography scan', 'in situ hybridization', 'high performance liquid chromatography', 'peripheral blood mononuclear cells']
w1 = ['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']

def t3(i3, v3, x2=()):
    j2 = v3.encode(t2, out_type=str)
    b4 = sum((len(h4) for h4 in j2))
    d3 = sum((h4.count(a1) for h4 in j2))
    w2 = set((a1 + x3.replace(' ', a1) for x3 in x2))
    u2 = sum((1 for h4 in j2 for k3 in h4 if k3 in w2))
    return {'config': i3, 'n': len(x2), 'fertility': b4 / f4, 'lone_per_100w': 100 * d3 / f4, 'mesh': sum((len(h4) for h4 in v3.encode(g3))) / len(g3), 'mesh_lower': sum((len(h4) for h4 in v3.encode([f3.lower() for f3 in g3]))) / len(g3), 'cat_d': sum((len(h4) for h4 in v3.encode(c1))) / len(c1), 'sym_kept': sum((1 for r3 in w1 if v3.piece_to_id(a1 + r3) != v3.unk_id())), 'term_hits_per_1000w': 1000 * u2 / f4}

p3 = [t3('L (no injection)', a2)]
e1 = '<s>,</s>,' + ','.join(k1)
for i3, a4 in d1.items():
    n3 = p1 / i3
    if not Path(str(n3) + '.model').exists():
        x3 = time.time()
        spm.SentencePieceTrainer.train(input=str(y1), model_prefix=str(n3), model_type='unigram', vocab_size=z1, character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, pad_piece='<pad>', unk_piece='<unk>', control_symbols=e1, user_defined_symbols=[a1 + h4.replace(' ', a1) for h4 in a4], byte_fallback=True, input_sentence_size=1000000, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True, minloglevel=2)
        print(f'built {i3} in {(time.time() - x3) / 60:.1f} min')
    p3.append(t3(i3, spm.SentencePieceProcessor(model_file=str(n3) + '.model'), a4))
    o3 = p3[-1]
    print(f"  {i3:14s} fert {o3['fertility']:.4f}  MeSH {o3['mesh']:.3f}")
i1 = p3[0]
print('\n' + '=' * 120)
print(f"{'config':18s}{'#':>5s}{'fert':>9s}{'vs L':>8s}{'MeSH':>8s}{'vs L':>8s}{'MeSH lc':>9s}{'CatD':>7s}{'lone▁':>7s}{'▁sym':>6s}{'hits/1kw':>10s}  PASS?")
for o3 in p3:
    h2 = 100 * (o3['fertility'] / i1['fertility'] - 1)
    i2 = 100 * (o3['mesh'] / i1['mesh'] - 1)
    j3 = o3 is not i1 and h2 <= -0.1 and (i2 <= 0.0)
    o3['fert_vs_L_pct'], o3['mesh_vs_L_pct'], o3['pass'] = (h2, i2, j3)
    print(f"{o3['config']:18s}{o3['n']:5d}{o3['fertility']:9.4f}{h2:+7.2f}%{o3['mesh']:8.3f}{i2:+7.2f}%{o3['mesh_lower']:9.3f}{o3['cat_d']:7.2f}{o3['lone_per_100w']:7.2f}{o3['sym_kept']:4d}/13{o3['term_hits_per_1000w']:10.2f}  {('' if o3 is i1 else 'PASS' if j3 else 'no')}")
(p1 / 'STEP5_results.json').write_text(json.dumps(p3, indent=2))
print(f'\nPASS rule: fertility at least 0.10% better than L AND MeSH not worse.')
print(f"Saved in {p1} (results, eligible_terms.tsv, each config's term list). Paste this output back to Claude.")
