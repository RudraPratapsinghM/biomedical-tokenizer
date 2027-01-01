import sys, subprocess, importlib.util
for y3 in ('sentencepiece', 'numpy', 'transformers'):
    if importlib.util.find_spec(y3) is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', y3])
import os, re, csv, time, json, hashlib, shutil, unicodedata
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
from transformers import AutoTokenizer
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass
q1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
u1 = q1 / 'corpus_train_sample_mixed_with_wiki.txt'
b1 = q1 / 'P2_v2_tokenizer/tokenizer.model'
r1 = q1 / 'HYBRID100_INJECTION_SCREEN'
w1 = r1 / 'HYBRID70_30/terms.txt'
s1 = r1 / 'results.json'
h1 = q1 / 'full_corpus_heldout.txt'
m1 = q1 / 'mesh_full_descriptors.tsv'
o1 = q1 / 'HYBRID70_30_FULL'
i1 = Path('/content/hybrid70_30_full_work')
n1 = o1 / 'tokenizer.model'
j1 = o1 / 'build_manifest.json'
d1 = o1 / 'EXPLORATORY_FULL_BENCHMARK'
g1 = 'e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
e1 = 'dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
f1 = '904666d7022f25ec65b72fb161d13e7445c16523a73113a257cc8f7d4818dd27'
k1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
l1 = re.compile('|'.join(map(re.escape, k1)))
a1 = '▁'
t1 = 5000000
c1 = 256
p1 = False
for x3 in (u1, b1, w1, s1, h1, m1):
    if not x3.is_file():
        raise FileNotFoundError(f'Missing required input: {x3}')
o1.mkdir(parents=True, exist_ok=True)
i1.mkdir(parents=True, exist_ok=True)
d1.mkdir(parents=True, exist_ok=True)

def p4(a4):
    y2 = hashlib.sha256()
    with a4.open('rb') as s2:
        for d2 in iter(lambda: s2.read(4 * 1024 * 1024), b''):
            y2.update(d2)
    return y2.hexdigest()


def c2(a4, v3):
    a5 = a4.with_name(a4.name + '.tmp')
    a5.write_text(json.dumps(v3, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(a5, a4)

c4 = pb.ModelProto()
c4.ParseFromString(b1.read_bytes())
j4 = c4.trainer_spec
assert j4.model_type == 1 and j4.vocab_size == 42000 and (len(c4.pieces) == 42000)
assert abs(j4.character_coverage - 0.9995) < 1e-05 and j4.byte_fallback
assert not j4.user_defined_symbols and all((k5 in j4.control_symbols for k5 in ['<s>', '</s>', *k1]))
if j4.seed_sentencepiece_size != 1000000 or abs(j4.shrinking_factor - 0.75) > 0.0001:
    raise RuntimeError('P2_v2 baseline seed/shrinking settings differ from the validated recipe')
x4 = [k5.strip() for k5 in w1.read_text(encoding='utf-8-sig').splitlines() if k5.strip()]
if len(x4) != 100 or len(set(x4)) != 100 or any((len(k5.split()) < 2 for k5 in x4)):
    raise RuntimeError('Expected exactly 100 unique multi-word phrases')
m4 = json.loads(s1.read_text(encoding='utf-8'))
if m4.get('status') != 'complete' or m4.get('training_sha256') != f1:
    raise RuntimeError('Screening provenance mismatch')
if not m4['models']['HYBRID70_30'].get('preferred_pass'):
    raise RuntimeError('Screening hybrid did not pass the predetermined selection rule')
y4 = hashlib.sha256('\n'.join(x4).encode('utf-8')).hexdigest()
n4 = json.loads((r1 / 'HYBRID70_30/manifest.json').read_text())
if n4.get('terms_sha256') != y4:
    raise RuntimeError('Phrase list is not the exact approved screening list')
k4 = [k5.strip() for k5 in (q1 / 'STEP5_multiword_injection/SAVED_top100_terms.txt').read_text(encoding='utf-8-sig').splitlines() if k5.strip()]
n2 = [k5.strip() for k5 in (q1 / 'STEP5_multiword_injection/EBM_top100_terms.txt').read_text(encoding='utf-8-sig').splitlines() if k5.strip()]
o2 = k4[:70]
f5 = set(o2)
for k5 in n2:
    if len(o2) >= 100:
        break
    if k5 not in f5:
        o2.append(k5)
        f5.add(k5)
if o2 != x4:
    raise RuntimeError('70 SAVED / 30 EBM composition differs from screen')
print('Validated P2_v2 recipe, 70/30 term composition, screening results, and phrase-list hash.', flush=True)
print('Terms hash:', y4, '\nSamples:', repr(x4[:3]), repr(x4[70:73]), flush=True)
x1 = i1 / 'train_markers_removed.txt'
a3 = hashlib.sha256()
z2 = hashlib.sha256()
t3 = 0
with u1.open('rb') as u2, x1.open('wb') as v2:
    for e4 in u2:
        a3.update(e4)
        i3 = ' '.join(l1.sub(' ', e4.decode('utf-8', errors='replace')).split())
        if i3:
            d2 = (i3 + '\n').encode('utf-8')
            v2.write(d2)
            z2.update(d2)
            t3 += 1
            if t3 % 400000 == 0:
                print(f'  prepared {t3:,} lines', flush=True)
r4 = a3.hexdigest()
k2 = z2.hexdigest()
print(f'Training input: {t3:,} lines; source SHA {r4}; marker-free SHA {k2}', flush=True)
if (r4, k2, t3) != (g1, e1, 1946904):
    raise RuntimeError('Frozen full training sample differs from previous approved builds; refusing to train')
p2 = {'recipe': 'P2_v2 except 100 exact anchored HYBRID70_30 user-defined multiword phrases', 'source_sha256': r4, 'marker_free_sha256': k2, 'lines': t3, 'base_model_sha256': p4(b1), 'screen_training_sha256': f1, 'terms_sha256': y4, 'vocab_size': 42000, 'character_coverage': 0.9995, 'input_sentence_size': t1, 'model_type': 'unigram', 'byte_fallback': True, 'phrase_count': 100, 'marker_count': 8}

def validate_model(a4):
    x3 = pb.ModelProto()
    x3.ParseFromString(a4.read_bytes())
    w4 = x3.trainer_spec
    assert len(x3.pieces) == 42000 and w4.vocab_size == 42000 and (w4.model_type == 1)
    assert w4.byte_fallback and abs(w4.character_coverage - 0.9995) < 1e-05
    assert w4.seed_sentencepiece_size == 1000000 and abs(w4.shrinking_factor - 0.75) < 0.0001
    q2 = [a1 + k5.replace(' ', a1) for k5 in x4]
    if list(w4.user_defined_symbols) != q2:
        raise RuntimeError('Trained model does not contain the 100 exact anchored injected phrases')
    if not all((l3 in w4.control_symbols for l3 in ['<s>', '</s>', *k1])):
        raise RuntimeError('Reserved marker failure')
    t4 = spm.SentencePieceProcessor(model_file=str(a4))
    i2 = {b3 for b3 in range(t4.get_piece_size()) if re.fullmatch('<0x[0-9A-F]{2}>', t4.id_to_piece(b3))}
    assert len(i2) == 256
    for l3 in k1:
        assert t4.piece_to_id(l3) != t4.unk_id()
    for c5 in ['≥ ≤ ± μg μM NF-κB', 'Baden-Württemberg Löffler & Smith ?', 'Russian: Привет мир; Turkish: ölçüm sonuçları', 'patients with gastric cancer']:
        d3 = t4.encode(c5, out_type=int)
        if t4.unk_id() in d3 or t4.decode(d3) != c5:
            raise RuntimeError(f'Self-test failed: {c5}')
    return (t4, i2)

if n1.exists() or j1.exists():
    if not n1.exists() or not j1.exists():
        raise RuntimeError('Incomplete existing build found. Will not overwrite. Inspect output folder.')
    p3 = json.loads(j1.read_text())
    if any((p3.get(h3) != g5 for h3, g5 in p2.items())) or p3.get('model_sha256') != p4(n1):
        raise RuntimeError('Existing build has different provenance; refusing reuse and overwrite')
    t4, g2 = validate_model(n1)
    print('Reusing provenance-verified, self-tested full-size hybrid model.', flush=True)
else:
    b4 = i1 / 'hybrid_full'
    for r2 in ('.model', '.vocab'):
        x3 = Path(str(b4) + r2)
        if x3.exists():
            x3.unlink()
    print('TRAINING FULL HYBRID70_30: CPU High-RAM, frozen 1.95M-line corpus...', flush=True)
    v4 = time.time()
    spm.SentencePieceTrainer.train(input=str(x1), model_prefix=str(b4), model_type='unigram', vocab_size=42000, character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, pad_piece='<pad>', unk_piece='<unk>', control_symbols=['<s>', '</s>', *k1], user_defined_symbols=[a1 + w4.replace(' ', a1) for w4 in x4], byte_fallback=True, input_sentence_size=t1, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True, minloglevel=2)
    print('Training finished in', round((time.time() - v4) / 60, 2), 'minutes', flush=True)
    x2 = Path(str(b4) + '.model')
    t4, g2 = validate_model(x2)
    shutil.copy2(x2, n1)
    shutil.copy2(Path(str(b4) + '.vocab'), o1 / 'tokenizer.vocab')
    shutil.copy2(w1, o1 / 'approved_100_terms.txt')
    j5 = q1 / 'P2_v2_tokenizer/manual_encode_wrapper.py'
    if j5.is_file():
        shutil.copy2(j5, o1 / 'manual_encode_wrapper.py')
    c2(j1, {**p2, 'model_sha256': p4(n1), 'completed_utc': datetime.now(timezone.utc).isoformat(), 'self_tests_passed': True})
print('FULL HYBRID MODEL VERIFIED:', n1, flush=True)
e2 = spm.SentencePieceProcessor(model_file=str(b1))
print('Loading BioGPT reference tokenizer...', flush=True)
f2 = AutoTokenizer.from_pretrained('microsoft/biogpt', use_fast=True)
s3 = {'HYBRID70_30': t4, 'P2_v2': e2, 'BioGPT': f2}

def clean(w4):
    return ' '.join(l1.sub(' ', w4).split())

z4 = []
with h1.open('r', encoding='utf-8', errors='replace') as s2:
    for i3 in s2:
        if i3.strip():
            k5 = clean(i3)
            if k5:
                z4.append(k5)
            if p1 and len(z4) >= 20000:
                break
i5 = np.array([len(k5.split()) for k5 in z4], dtype=np.int64)
b2 = np.array([k5.isascii() for k5 in z4], dtype=bool)
with m1.open('r', encoding='utf-8-sig', newline='') as s2:
    d4 = csv.DictReader(s2, delimiter='\t')
    if not {'deinverted_variant', 'original_term'}.intersection(d4.fieldnames or []):
        raise RuntimeError('Unexpected MeSH TSV schema')
    m3 = [(i4.get('deinverted_variant') or i4.get('original_term') or '').strip() for i4 in d4]
m3 = [k5 for k5 in m3 if k5]
print(f'EXPLORATORY comparison: {len(z4):,} docs, {int(i5.sum()):,} words, {len(m3):,} MeSH.', flush=True)
v1 = ['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']

def l2(u3, r3, a4, q4):
    j2 = d1 / (u3 + '_counts.npz')
    o3 = d1 / (u3 + '_counts.json')
    if j2.exists() and o3.exists() and (json.loads(o3.read_text()).get('signature') == q4):
        with np.load(j2) as l5:
            if len(l5['docs_tokens']) == len(z4) and len(l5['mesh_tokens']) == len(m3):
                print(u3, ': using verified cached count arrays', flush=True)
                return {h3: l5[h3].copy() for h3 in l5.files}
    e3 = u3 == 'BioGPT'
    h2 = set() if e3 else {b3 for b3 in range(r3.get_piece_size()) if re.fullmatch('<0x[0-9A-F]{2}>', r3.id_to_piece(b3))}
    k3 = -1 if e3 else r3.piece_to_id(a1)
    d5 = r3.unk_token_id if e3 else r3.unk_id()
    g4 = {}
    for l4, f3 in [('docs', z4), ('mesh', m3), ('mesh_lower', [k5.lower() for k5 in m3])]:
        b5 = np.zeros(len(f3), dtype=np.int64)
        e5 = np.zeros(len(f3), dtype=np.int64)
        i2 = np.zeros(len(f3), dtype=np.int64)
        j3 = np.zeros(len(f3), dtype=np.int64)
        v4 = time.time()
        for u4 in range(0, len(f3), c1):
            z3 = f3[u4:u4 + c1]
            o4 = r3(z3, add_special_tokens=False, truncation=False, padding=False, return_attention_mask=False)['input_ids'] if e3 else r3.encode(z3, out_type=int)
            for g3, d3 in enumerate(o4):
                b3 = u4 + g3
                b5[b3] = len(d3)
                e5[b3] = sum((h3 == d5 for h3 in d3)) if d5 is not None else 0
                i2[b3] = sum((h3 in h2 for h3 in d3))
                j3[b3] = sum((h3 == k3 for h3 in d3)) if k3 >= 0 else 0
            if l4 == 'docs' and (u4 == 0 or u4 // c1 % 60 == 0 or u4 + c1 >= len(f3)):
                print(f'  {u3}: {min(u4 + c1, len(f3)):,}/{len(f3):,} ({(time.time() - v4) / 60:.1f} min)', flush=True)
        for t2, a2 in [('tokens', b5), ('unknown', e5), ('bytes', i2), ('lone', j3)]:
            g4[l4 + '_' + t2] = a2
    a5 = d1 / (u3 + '_counts.tmp.npz')
    np.savez_compressed(a5, **g4)
    os.replace(a5, j2)
    c2(o3, {'signature': q4, 'model': u3, 'docs': len(z4), 'mesh': len(m3)})
    print(u3, ': completed, saved checkpoint', flush=True)
    return g4

s4 = {'held_size': h1.stat().st_size, 'held_mtime': h1.stat().st_mtime_ns, 'mesh_size': m1.stat().st_size, 'mesh_mtime': m1.stat().st_mtime_ns, 'docs': len(z4), 'mesh_count': len(m3), 'quick': p1, 'eval_cleaning': 'marker removal + whitespace collapse v1'}
z1 = {}
for u3, r3 in s3.items():
    c3 = {'HYBRID70_30': p4(n1), 'P2_v2': p4(b1), 'BioGPT': 'microsoft/biogpt:AutoTokenizer(use_fast=True)'}[u3]
    q4 = hashlib.sha256(json.dumps([s4, c3], sort_keys=True).encode()).hexdigest()
    z1[u3] = l2(u3, r3, d1, q4)

def s2(w4, h5):
    return float(np.sum(w4, dtype=np.int64) / np.sum(h5, dtype=np.int64))

f4 = {'type': 'EXPLORATORY previously examined data, NOT a pristine independent test', 'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'full_build_manifest': str(j1), 'training_terms_sha256': y4, 'evaluation': s4, 'models': {}, 'comparisons': {}, 'rules': {}, 'symbol_checks': {}}
for u3, m2 in z1.items():
    y1 = m2['docs_tokens']
    l3 = m2['mesh_tokens']
    q3 = m2['mesh_lower_tokens']
    f4['models'][u3] = {'fertility': s2(y1, i5), 'total_tokens': int(y1.sum()), 'ascii_fertility': s2(y1[b2], i5[b2]), 'nonascii_fertility': s2(y1[~b2], i5[~b2]), 'mesh': float(l3.mean()), 'mesh_lowercase': float(q3.mean()), 'unknown_tokens': int(m2['docs_unknown'].sum()), 'byte_ids': int(m2['docs_bytes'].sum()), 'lone_per_100_words': float(m2['docs_lone'].sum() * 100 / i5.sum())}
    if u3 != 'BioGPT':
        f4['symbol_checks'][u3] = {k5: s3[u3].piece_to_id(a1 + k5) != s3[u3].unk_id() for k5 in v1}
        f4['models'][u3]['symbol_pieces_retained'] = sum(f4['symbol_checks'][u3].values())
y2 = f4['models']['HYBRID70_30']
x3 = f4['models']['P2_v2']
d2 = f4['models']['BioGPT']
for h4 in ['P2_v2', 'BioGPT']:
    d4 = f4['models'][h4]
    f4['comparisons']['HYBRID_vs_' + h4] = {'general_fertility_gain_pct': (1 - y2['fertility'] / d4['fertility']) * 100, 'meSH_regression_pct': (y2['mesh'] / d4['mesh'] - 1) * 100, 'lowercase_meSH_regression_pct': (y2['mesh_lowercase'] / d4['mesh_lowercase'] - 1) * 100, 'net_tokens_saved': int((z1[h4]['docs_tokens'] - z1['HYBRID70_30']['docs_tokens']).sum())}
w2 = f4['comparisons']['HYBRID_vs_P2_v2']['general_fertility_gain_pct']
n3 = f4['comparisons']['HYBRID_vs_P2_v2']['meSH_regression_pct']
f4['rules'] = {'preferred': bool(w2 >= 0.5 and n3 <= 0.5 and (y2['unknown_tokens'] == 0)), 'conditional': bool(w2 >= 1.0 and n3 < 1.0 and (y2['unknown_tokens'] == 0)), 'beats_biogpt_on_general_fertility': bool(y2['fertility'] < d2['fertility']), 'beats_biogpt_on_original_case_mesh': bool(y2['mesh'] < d2['mesh']), 'warning': 'Pass rules are exploratory only; symbol and lowercase MeSH regressions require separate scrutiny.'}
print('\n=== FULL-SIZE EXPLORATORY SCOREBOARD (lower better) ===')
for u3, l5 in f4['models'].items():
    print(f"{u3:13} fertility {l5['fertility']:.6f} ASCII {l5['ascii_fertility']:.6f} nonASCII {l5['nonascii_fertility']:.6f} MeSH {l5['mesh']:.4f} MeSH-lc {l5['mesh_lowercase']:.4f} UNK {l5['unknown_tokens']:,} byte {l5['byte_ids']:,} lone {l5['lone_per_100_words']:.2f}")
print('VS P2_v2:', f4['comparisons']['HYBRID_vs_P2_v2'])
print('VS BioGPT:', f4['comparisons']['HYBRID_vs_BioGPT'])
print('RULES:', f4['rules'])
print('SYMBOLS:', {h3: sum(g5.values()) for h3, g5 in f4['symbol_checks'].items()}, 'of 13')
w3 = d1 / 'full_hybrid_vs_p2_vs_biogpt_report.json'
c2(w3, f4)
print('SAVED:', w3)
print('HYBRID70_30 FULL BUILD + COMPARISON COMPLETE', flush=True)
