import sys, subprocess, importlib.util
if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece'])
import csv, json, hashlib, re, os, time, shutil, random
from pathlib import Path
import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass
j1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
k1 = j1 / 'STEP3_fixed_recipe'
l1 = j1 / 'STEP5_multiword_injection'
o1 = k1 / 'train_sample_no_markers.txt'
b1 = k1 / 'L_I_byte_fallback.model'
d1 = j1 / 'full_corpus_heldout.txt'
g1 = j1 / 'mesh_full_descriptors.tsv'
i1 = j1 / 'HYBRID100_INJECTION_SCREEN'
i1.mkdir(parents=True, exist_ok=True)
e1 = Path('/content/hybrid100_screen')
e1.mkdir(parents=True, exist_ok=True)
m1 = 1337
c1 = 20000
n1 = ['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']
f1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
h1 = re.compile('|'.join(map(re.escape, f1)))
a1 = '▁'
for c3 in [o1, b1, d1, g1, l1 / 'SAVED_top100_terms.txt', l1 / 'EBM_top100_terms.txt']:
    if not c3.is_file():
        raise FileNotFoundError(f'Missing required input: {c3}')

def r3(c3):
    f2 = hashlib.sha256()
    with c3.open('rb') as c2:
        for r1 in iter(lambda: c2.read(4 * 1024 * 1024), b''):
            f2.update(r1)
    return f2.hexdigest()


def j3(d3):
    l2 = [f4.strip() for f4 in d3.read_text(encoding='utf-8-sig').splitlines() if f4.strip()]
    if len(l2) != 100 or len(set(l2)) != 100:
        raise RuntimeError(f'{d3.name} must contain 100 unique terms; found {len(l2)}')
    if any((len(w3.split()) < 2 for w3 in l2)):
        raise RuntimeError(f'{d3.name} contains non-multiword terms')
    return l2

o3 = j3(l1 / 'SAVED_top100_terms.txt')
a2 = j3(l1 / 'EBM_top100_terms.txt')
h2 = list(o3[:70])
q3 = set(h2)
for w3 in a2:
    if w3 not in q3 and len(h2) < 100:
        h2.append(w3)
        q3.add(w3)
if len(h2) != 100:
    raise RuntimeError('Not enough unique EBM phrases to complete hybrid 70/30')
assert h2[:70] == o3[:70]
y1 = {'SAVED100': o3, 'HYBRID70_30': h2}
b4 = r3(o1)
s1 = r3(b1)
print('Training sample:', o1, 'size:', round(o1.stat().st_size / 1000000000.0, 3), 'GB, SHA256:', b4, flush=True)
print('Base model:', b1, 'SHA256:', s1, flush=True)
print('SAVED100 example:', o3[:6])
print('HYBRID70_30 EBM part:', h2[70:76])
t3 = spm.SentencePieceProcessor(model_file=str(b1))
u1 = pb.ModelProto()
u1.ParseFromString(b1.read_bytes())
u3 = u1.trainer_spec
if not (u3.model_type == 1 and u3.vocab_size == 42000 and u3.byte_fallback and (abs(u3.character_coverage - 0.9995) < 1e-05)):
    raise RuntimeError('Step 3 L baseline has unexpected training settings')
if u3.user_defined_symbols or any((f4 not in u3.control_symbols for f4 in f1)):
    raise RuntimeError('Step 3 L baseline has unexpected special symbols')
print('L baseline verified: 42K Unigram, byte fallback, control markers, no injection', flush=True)
h3 = random.Random(m1)
with d1.open('r', encoding='utf-8', errors='replace') as c2:
    p1 = [p2.rstrip('\r\n') for p2 in c2 if p2.strip()]
if len(p1) < c1:
    raise RuntimeError('Insufficient evaluation lines')
x1 = h3.sample(range(len(p1)), c1)
z3 = [' '.join(h1.sub(' ', p1[i2]).split()) for i2 in x1]
if any((not m3 for m3 in z3)):
    raise RuntimeError('Marker-only evaluation document')
e4 = np.array([len(m3.split()) for m3 in z3], dtype=np.int64)
q1 = np.array([m3.isascii() for m3 in z3], dtype=bool)
with g1.open('r', encoding='utf-8-sig', newline='') as c2:
    i3 = csv.DictReader(c2, delimiter='\t')
    if not {'deinverted_variant', 'original_term'}.intersection(i3.fieldnames or []):
        raise RuntimeError(f'Unexpected MeSH columns: {i3.fieldnames}')
    v2 = [(g3.get('deinverted_variant') or g3.get('original_term') or '').strip() for g3 in i3]
v2 = [m3 for m3 in v2 if m3]
print('Evaluation: ', len(z3), 'documents;', len(v2), 'MeSH terms; exploratory only', flush=True)

def p3(o2, s3, x3):
    e3 = {i2 for i2 in range(s3.get_piece_size()) if re.fullmatch('<0x[0-9A-F]{2}>', s3.id_to_piece(i2))}
    if len(e3) != 256:
        raise RuntimeError(f'{o2}: byte fallback not configured correctly')
    t2 = s3.piece_to_id(a1)
    k2 = {s3.piece_to_id(a1 + w3.replace(' ', a1)) for w3 in x3}
    z1 = np.zeros(len(z3), dtype=np.int64)
    c4 = s2 = v1 = g2 = 0
    for i2 in range(0, len(z3), 512):
        for m2, j2 in enumerate(s3.encode(z3[i2:i2 + 512], out_type=int)):
            z1[i2 + m2] = len(j2)
            c4 += j2.count(s3.unk_id())
            s2 += j2.count(t2)
            v1 += sum((n2 in e3 for n2 in j2))
            g2 += sum((n2 in k2 for n2 in j2))
    u2 = np.array([len(m3) for m3 in s3.encode(v2, out_type=int)], dtype=np.int32)
    z2 = np.array([len(m3) for m3 in s3.encode([m3.lower() for m3 in v2], out_type=int)], dtype=np.int32)
    k3 = {'fertility': float(z1.sum() / e4.sum()), 'ascii_fertility': float(z1[q1].sum() / e4[q1].sum()), 'non_ascii_fertility': float(z1[~q1].sum() / e4[~q1].sum()), 'mesh': float(u2.mean()), 'mesh_lowercase': float(z2.mean()), 'unknown_tokens': int(c4), 'byte_ids': int(v1), 'lone_per_100_words': float(100 * s2 / e4.sum()), 'symbol_pieces_kept': int(sum((s3.piece_to_id(a1 + w1) != s3.unk_id() for w1 in n1))), 'phrase_hits_per_1000_words': float(1000 * g2 / e4.sum()), 'total_tokens': int(z1.sum())}
    print(f"{o2:14} fert {k3['fertility']:.6f} MeSH {k3['mesh']:.4f} MeSH-lc {k3['mesh_lowercase']:.4f} ASCII {k3['ascii_fertility']:.6f} nonASCII {k3['non_ascii_fertility']:.6f} lone {k3['lone_per_100_words']:.2f} symbol {k3['symbol_pieces_kept']}/13 byte {v1} unk {c4}", flush=True)
    return k3

l3 = {'status': 'running', 'evaluation': 'EXPLORATORY previously examined held-out dataset; not independent final test', 'training_sha256': b4, 'base_sha256': s1, 'eval_seed': m1, 'eval_docs': len(z3), 'criteria': {'preferred_min_fertility_gain_pct': 0.5, 'preferred_max_mesh_regression_pct': 0.5, 'conditional_min_fertility_gain_pct': 1.0, 'conditional_max_mesh_regression_pct': 1.0, 'unknown_must_be_zero': True}, 'models': {}}
d3 = i1 / 'results.json'

def n3():
    c3 = i1 / 'results.json.tmp'
    c3.write_text(json.dumps(l3, indent=2, ensure_ascii=False))
    os.replace(c3, d3)

l3['models']['L'] = p3('L', t3, [])
n3()
for o2, x3 in y1.items():
    d2 = i1 / o2
    d2.mkdir(exist_ok=True)
    (d2 / 'terms.txt').write_text('\n'.join(x3) + '\n', encoding='utf-8')
    f3 = e1 / o2
    a3 = d2 / 'tokenizer.model'
    y2 = d2 / 'manifest.json'
    b2 = {'training_sha256': b4, 'base_sha256': s1, 'terms_sha256': hashlib.sha256('\n'.join(x3).encode()).hexdigest(), 'version': 'hybrid100_screen_v1'}
    if a3.exists():
        if not y2.exists():
            raise RuntimeError(f'{o2}: model exists without manifest')
        x2 = json.loads(y2.read_text())
        if any((x2.get(n2) != d4 for n2, d4 in b2.items())) or x2.get('model_sha256') != r3(a3):
            raise RuntimeError(f'{o2}: model provenance conflict. Refusing reuse.')
        print('REUSING verified', o2, flush=True)
    else:
        print('\nTRAINING', o2, 'on historical Step-5 sample', flush=True)
        v3 = time.time()
        spm.SentencePieceTrainer.train(input=str(o1), model_prefix=str(f3), model_type='unigram', vocab_size=42000, character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, pad_piece='<pad>', unk_piece='<unk>', control_symbols=['<s>', '</s>', *f1], user_defined_symbols=[a1 + w3.replace(' ', a1) for w3 in x3], byte_fallback=True, input_sentence_size=1000000, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True, minloglevel=2)
        print('TRAINED', o2, 'minutes', round((time.time() - v3) / 60, 2), flush=True)
        q2 = Path(str(f3) + '.model')
        r2 = Path(str(f3) + '.vocab')
        a4 = pb.ModelProto()
        a4.ParseFromString(q2.read_bytes())
        if len(a4.pieces) != 42000 or not a4.trainer_spec.byte_fallback or len(a4.trainer_spec.user_defined_symbols) != 100:
            raise RuntimeError(f'{o2}: trained tokenizer invalid')
        shutil.copy2(q2, a3)
        shutil.copy2(r2, d2 / 'tokenizer.vocab')
        y2.write_text(json.dumps({**b2, 'model_sha256': r3(a3)}, indent=2))
    s3 = spm.SentencePieceProcessor(model_file=str(a3))
    if any((s3.piece_to_id(a1 + w3.replace(' ', a1)) == s3.unk_id() for w3 in x3)):
        raise RuntimeError(f'{o2}: injected terms missing')
    for y3 in ['Baden-Württemberg Löffler & Smith ?', '≥ ≤ ± μg μM NF-κB']:
        j2 = s3.encode(y3, out_type=int)
        if s3.unk_id() in j2 or s3.decode(j2) != y3:
            raise RuntimeError(f'{o2}: smoke test failed: {y3}')
    k3 = p3(o2, s3, x3)
    t1 = l3['models']['L']
    e2 = (1 - k3['fertility'] / t1['fertility']) * 100
    w2 = (k3['mesh'] / t1['mesh'] - 1) * 100
    k3.update(fertility_gain_pct=e2, mesh_regression_pct=w2)
    k3['preferred_pass'] = e2 >= 0.5 and w2 <= 0.5 and (k3['unknown_tokens'] == 0)
    k3['conditional_pass'] = e2 >= 1 and w2 < 1 and (k3['unknown_tokens'] == 0)
    l3['models'][o2] = k3
    n3()
    print('DECISION:', o2, 'gain', f'{e2:.3f}%', 'MeSH regression', f'{w2:+.3f}%', 'preferred', k3['preferred_pass'], 'conditional', k3['conditional_pass'], flush=True)
l3['status'] = 'complete'
n3()
print('\nFINAL COMPARISON')
for b3, g3 in l3['models'].items():
    print(b3, 'fert', round(g3['fertility'], 6), 'MeSH', round(g3['mesh'], 4), 'symbol', str(g3['symbol_pieces_kept']) + '/13', 'gain', round(g3.get('fertility_gain_pct', 0), 3), 'mesh_reg', round(g3.get('mesh_regression_pct', 0), 3))
print('SAVED:', d3)
print('HYBRID100 SCREEN COMPLETE', flush=True)
