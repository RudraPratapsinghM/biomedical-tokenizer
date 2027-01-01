!pip -q install sentencepiece
import re, os, csv, json, time, random
from collections import Counter
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
import sentencepiece as spm
c1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
n1 = c1 / 'STEP2_trigger_builds'
r1 = n1 / 'train_sample.txt'
a1 = n1 / 'A_none.model'
m1 = c1 / 'P2_FINAL_tokenizer_with_wiki' / 'tokenizer.model'
g1 = c1 / 'full_corpus_heldout.txt'
k1 = c1 / 'mesh_full_descriptors.tsv'
l1 = c1 / 'STEP3_fixed_recipe'
f1, s1, o1 = (5000, 42000, 1337)
l1.mkdir(parents=True, exist_ok=True)
for v2 in (r1, a1, m1, g1, k1):
    assert v2.exists(), f'missing {v2} (run Step 2 first)'
b1 = '▁'
i1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
j1 = re.compile('(' + '|'.join((re.escape(o2) for o2 in i1)) + ')')

def k3(d3):
    return ' '.join(j1.sub(' ', d3).split())

s3 = l1 / 'train_sample_no_markers.txt'
if not s3.exists():
    with open(r1, encoding='utf-8') as d2, open(s3, 'w', encoding='utf-8') as e2:
        for m2 in d2:
            d3 = k3(m2)
            if d3:
                e2.write(d3 + '\n')
print('training text ready (markers removed)')

def u1(w1, i2):
    z2 = d3 = 0
    while True:
        c4 = w1[i2]
        i2 += 1
        z2 |= (c4 & 127) << d3
        if not c4 & 128:
            return (z2, i2)
        d3 += 7


def t1(w1):
    i2 = 0
    while i2 < len(w1):
        p3, i2 = u1(w1, i2)
        d2, b4 = (p3 >> 3, p3 & 7)
        if b4 == 0:
            w3, i2 = u1(w1, i2)
        elif b4 == 1:
            w3, i2 = (w1[i2:i2 + 8], i2 + 8)
        elif b4 == 2:
            h1, i2 = u1(w1, i2)
            w3, i2 = (w1[i2:i2 + h1], i2 + h1)
        elif b4 == 5:
            w3, i2 = (w1[i2:i2 + 4], i2 + 4)
        else:
            raise ValueError(b4)
        yield (d2, b4, w3)

q1 = []
for d2, b4, w3 in t1(m1.read_bytes()):
    if d2 != 1 or b4 != 2:
        continue
    w2, y2 = (None, 1)
    for f3, n3, m3 in t1(w3):
        if f3 == 1 and n3 == 2:
            w2 = m3.decode('utf-8', 'replace')
        elif f3 == 3 and n3 == 0:
            y2 = m3
    if w2 and y2 == 4 and (w2 not in i1):
        q1.append(w2)
x1 = spm.SentencePieceProcessor(model_file=str(a1))
y3 = Counter()
with open(s3, encoding='utf-8') as d2:
    for m2 in d2:
        y3.update(m2.split())
j3 = Counter()
g3 = [o3 for o3 in q1 if b1 not in o3]
i3 = set(g3)
p2 = max(map(len, g3))
for x3, z1 in y3.items():
    for l2 in range(2, min(len(x3) - 1, p2) + 1):
        if x3[:l2] in i3:
            j3[x3[:l2]] += z1

def k2(o3):
    return bool(re.search('[()\\[\\]{},;:]|\\s/\\s|www\\.|https?:', o3.replace(b1, ' ')))

v3, a3 = ([], Counter())
for o3 in q1:
    q3 = o3.replace(b1, ' ')
    if k2(o3):
        a3['junk shape'] += 1
        continue
    if len(x1.encode(q3)) <= 1:
        a3['already 1 token without injection'] += 1
        continue
    if b1 not in o3 and j3[o3] > y3[o3]:
        a3['mostly the start of a longer word'] += 1
        continue
    v3.append(o3)
print(f'terms kept as useful: {len(v3)} of {len(q1)}')
for l2, w3 in a3.most_common():
    print(f'   dropped - {l2}: {w3}')
(l1 / 'useful_terms.txt').write_text('\n'.join((c4.replace(b1, ' ') for c4 in v3)), encoding='utf-8')
t2 = [o3 for o3 in q1 if b1 in o3 and (not k2(o3))]
e1 = '<s>,</s>,' + ','.join(i1)
d1 = {'I_markers_as_control': ([], False), 'J_I_plus_multiword_anchored': ([b1 + o3 for o3 in t2], False), 'K_I_plus_useful_anchored': ([b1 + o3 for o3 in v3], False), 'L_I_byte_fallback': ([], True), 'M_K_byte_fallback': ([b1 + o3 for o3 in v3], True)}
random.seed(o1)
h2 = [m2.strip() for m2 in open(g1, encoding='utf-8', errors='replace') if m2.strip()]
h2 = [k3(m2) for m2 in random.Random(o1).sample(h2, f1)]
z3 = sum((len(m2.split()) for m2 in h2))
q2 = []
with open(k1, encoding='utf-8', errors='replace') as d2:
    for z2 in csv.DictReader(d2, delimiter='\t'):
        o3 = (z2.get('deinverted_variant') or z2.get('original_term') or '').strip()
        if o3:
            q2.append(o3)
r2 = [o2.lower() for o2 in q2]
p1 = ['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']

def a4(h3):
    b2 = '<|title|> Bovine serum albumin <|abstract|> <|methods|> We measured 45 % ( n = 12 ) . <|endoftext|>'
    j2 = []
    for a2 in j1.split(b2):
        if not a2.strip():
            continue
        j2 += [h3.piece_to_id(a2)] if a2 in i1 else h3.encode(a2)
    f2 = [h3.id_to_piece(i2) for i2 in j2 if h3.id_to_piece(i2) in i1]
    return f2 == ['<|title|>', '<|abstract|>', '<|methods|>', '<|endoftext|>'] and h3.unk_id() not in [h3.piece_to_id(o2) for o2 in i1]


def e3(u2, h3):
    c2 = h3.encode(h2, out_type=str)
    r3 = sum((len(c4) for c4 in c2))
    n2 = sum((c4.count(b1) for c4 in c2))
    u3 = sum((1 for c4 in h3.encode(h2) for i2 in c4 if i2 == h3.unk_id()))
    l3 = h2[:2000]
    c3 = 100 * sum((1 for m2 in l3 if ' '.join(h3.decode(h3.encode(m2)).split()) == m2)) / len(l3)
    o2 = sum((len(c4) for c4 in h3.encode(q2))) / len(q2)
    s2 = sum((len(c4) for c4 in h3.encode(r2))) / len(q2)
    g2 = sum((1 for d3 in p1 if h3.piece_to_id(b1 + d3) != h3.unk_id()))
    return {'config': u2, 'fertility': r3 / z3, 'lone_per_100w': 100 * n2 / z3, 'mesh_orig': o2, 'mesh_lower': s2, 'sym_kept': f'{g2}/13', 'unk': u3, 'roundtrip_pct': c3, 'wrapper_ok': a4(h3)}

b3 = [e3('A_none (Step 2)', x1)]
for u2, (t3, y1) in d1.items():
    x2 = l1 / u2
    if not Path(str(x2) + '.model').exists():
        o3 = time.time()
        spm.SentencePieceTrainer.train(input=str(s3), model_prefix=str(x2), model_type='unigram', vocab_size=s1, character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, pad_piece='<pad>', unk_piece='<unk>', control_symbols=e1, user_defined_symbols=t3, byte_fallback=y1, input_sentence_size=1000000, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True, minloglevel=2)
        print(f'built {u2} in {(time.time() - o3) / 60:.1f} min')
    b3.append(e3(u2, spm.SentencePieceProcessor(model_file=str(x2) + '.model')))
    z2 = b3[-1]
    print(f"  {u2:30s} fert {z2['fertility']:.4f}  MeSH {z2['mesh_orig']:.3f}")
v1 = b3[0]
print('\n' + '=' * 118)
print(f"{'config':32s}{'fert':>8s}{'vs A':>8s}{'lone▁/100w':>11s}{'MeSH':>8s}{'vs A':>8s}{'MeSH lc':>9s}{'▁sym':>7s}{'<unk>':>7s}{'rt %':>7s}{'wrapper':>9s}")
for z2 in b3:
    print(f"{z2['config']:32s}{z2['fertility']:8.4f}{100 * (z2['fertility'] / v1['fertility'] - 1):+7.2f}%{z2['lone_per_100w']:11.2f}{z2['mesh_orig']:8.3f}{100 * (z2['mesh_orig'] / v1['mesh_orig'] - 1):+7.2f}%{z2['mesh_lower']:9.3f}{z2['sym_kept']:>7s}{z2['unk']:7d}{z2['roundtrip_pct']:7.1f}{str(z2['wrapper_ok']):>9s}")
(l1 / 'STEP3_results.json').write_text(json.dumps(b3, indent=2))
print(f"\nSaved {l1 / 'STEP3_results.json'} and useful_terms.txt. Paste this output back to Claude.")
