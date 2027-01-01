!pip -q install sentencepiece
import re, os, csv, json, time, random
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
import sentencepiece as spm
b1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
o1 = b1 / 'corpus_train_sample_mixed.txt'
k1 = b1 / 'P2_FINAL_tokenizer_with_wiki' / 'tokenizer.model'
e1 = b1 / 'full_corpus_heldout.txt'
i1 = b1 / 'mesh_full_descriptors.tsv'
j1 = b1 / 'STEP2_trigger_builds'
p1, d1, q1 = (200000, 5000, 42000)
l1 = 1337
j1.mkdir(parents=True, exist_ok=True)
for j2 in (o1, k1, e1, i1):
    assert j2.exists(), f'missing {j2}'
a1 = '▁'
g1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
h1 = re.compile('|'.join((re.escape(e2) for e2 in g1)))

def s1(t1, z1):
    n2 = p2 = 0
    while True:
        d3 = t1[z1]
        z1 += 1
        n2 |= (d3 & 127) << p2
        if not d3 & 128:
            return (n2, z1)
        p2 += 7


def r1(t1):
    z1 = 0
    while z1 < len(t1):
        w2, z1 = s1(t1, z1)
        v1, c3 = (w2 >> 3, w2 & 7)
        if c3 == 0:
            a3, z1 = s1(t1, z1)
        elif c3 == 1:
            a3, z1 = (t1[z1:z1 + 8], z1 + 8)
        elif c3 == 2:
            f1, z1 = s1(t1, z1)
            a3, z1 = (t1[z1:z1 + f1], z1 + f1)
        elif c3 == 5:
            a3, z1 = (t1[z1:z1 + 4], z1 + 4)
        else:
            raise ValueError(c3)
        yield (v1, c3, a3)

n1 = []
for v1, c3, a3 in r1(k1.read_bytes()):
    if v1 != 1 or c3 != 2:
        continue
    k2, m2 = (None, 1)
    for q2, u2, t2 in r1(a3):
        if q2 == 1 and u2 == 2:
            k2 = t2.decode('utf-8', 'replace')
        elif q2 == 3 and u2 == 0:
            m2 = t2
    if k2 and m2 == 4 and (k2 not in g1):
        n1.append(k2)
print(f'Injected terms: {len(n1)}')

def a2(v2):
    p2 = v2.replace(a1, ' ')
    return bool(re.search('[()\\[\\]{},;:]|\\s/\\s|www\\.|https?:', p2))

r2 = [v2 for v2 in n1 if a1 not in v2]
h2 = [v2 for v2 in n1 if a1 in v2]
clean = [v2 for v2 in n1 if not a2(v2)]
w1 = [v2 for v2 in n1 if re.search('[^\\w\\s▁\\-.]', v2)]
print(f'single-word {len(r2)}, multi-word {len(h2)}, no junk shape {len(clean)}, contain a symbol {len(w1)}')
c1 = {'A_none': [], 'B_all_2000_as_built': n1, 'C_single_word_only': r2, 'D_multi_word_only': h2, 'E_markers_only': g1, 'F_terms_with_symbols': w1, 'G_all_2000_anchored': [a1 + v2 for v2 in n1], 'H_clean_anchored': [a1 + v2 for v2 in clean]}
random.seed(l1)
y2 = j1 / 'train_sample.txt'
if not y2.exists():
    c2 = [b2 for b2 in open(o1, encoding='utf-8', errors='replace') if b2.strip()]
    y2.write_text(''.join(random.sample(c2, min(p1, len(c2)))), encoding='utf-8')
    del c2
y1 = [b2.strip() for b2 in open(e1, encoding='utf-8', errors='replace') if b2.strip()]
y1 = [' '.join(h1.sub(' ', b2).split()) for b2 in random.Random(l1).sample(y1, d1)]
b3 = sum((len(b2.split()) for b2 in y1))
f2 = []
with open(i1, encoding='utf-8', errors='replace') as v1:
    for n2 in csv.DictReader(v1, delimiter='\t'):
        v2 = (n2.get('deinverted_variant') or n2.get('original_term') or '').strip()
        if v2:
            f2.append(v2)
m1 = ['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']
o2 = []
for i2, z2 in c1.items():
    l2 = j1 / i2
    if not Path(str(l2) + '.model').exists():
        v2 = time.time()
        spm.SentencePieceTrainer.train(input=str(y2), model_prefix=str(l2), model_type='unigram', vocab_size=q1, character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, pad_piece='<pad>', unk_piece='<unk>', control_symbols='<s>,</s>', user_defined_symbols=z2, input_sentence_size=p1, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True, minloglevel=2)
        print(f'built {i2} in {(time.time() - v2) / 60:.1f} min')
    s2 = spm.SentencePieceProcessor(model_file=str(l2) + '.model')
    u1 = s2.encode(y1, out_type=str)
    x2 = sum((len(d3) for d3 in u1))
    d2 = sum((d3.count(a1) for d3 in u1))
    g2 = sum((len(d3) for d3 in s2.encode(f2, out_type=str))) / len(f2)
    x1 = [p2 for p2 in m1 if s2.piece_to_id(a1 + p2) != s2.unk_id()]
    o2.append({'config': i2, 'injected': len(z2), 'fertility_honest': x2 / b3, 'lone_per_100_words': 100 * d2 / b3, 'mesh_avg_honest': g2, 'ws_symbol_pieces_kept': f'{len(x1)}/{len(m1)}', 'missing': ' '.join((p2 for p2 in m1 if p2 not in x1))})
    n2 = o2[-1]
    print(f"  {i2:24s} fert {n2['fertility_honest']:.4f}  lone▁/100w {n2['lone_per_100_words']:.2f}  MeSH {n2['mesh_avg_honest']:.3f}  ▁symbol pieces {n2['ws_symbol_pieces_kept']}  missing: {n2['missing']}")
print('\n' + '=' * 100)
print(f"{'config':26s}{'#inj':>6s}{'fert':>9s}{'lone▁/100w':>12s}{'MeSH':>8s}{'▁sym kept':>11s}   missing")
for n2 in o2:
    print(f"{n2['config']:26s}{n2['injected']:6d}{n2['fertility_honest']:9.4f}{n2['lone_per_100_words']:12.2f}{n2['mesh_avg_honest']:8.3f}{n2['ws_symbol_pieces_kept']:>11s}   {n2['missing']}")
(j1 / 'STEP2_results.json').write_text(json.dumps(o2, indent=2))
print(f"\nSaved {j1 / 'STEP2_results.json'}. Paste this output back to Claude.")
