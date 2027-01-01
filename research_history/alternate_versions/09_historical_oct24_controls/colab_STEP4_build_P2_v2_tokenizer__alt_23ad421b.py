!pip -q install sentencepiece
import re, os, json, time
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
import sentencepiece as spm
a1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
e1 = a1 / 'corpus_train_sample_mixed_with_wiki.txt'
d1 = a1 / 'P2_v2_tokenizer'
d1.mkdir(parents=True, exist_ok=True)
assert e1.exists(), f'missing {e1}'
b1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
c1 = re.compile('(' + '|'.join((re.escape(p1) for p1 in b1)) + ')')
b2 = Path('/content/train_no_markers.txt')
if not b2.exists():
    q1 = 0
    with open(e1, encoding='utf-8', errors='replace') as j1, open(b2, 'w', encoding='utf-8') as k1:
        for o1 in j1:
            u1 = ' '.join(c1.sub(' ', o1).split())
            if u1:
                k1.write(u1 + '\n')
                q1 += 1
    print(f'training lines (markers removed): {q1:,}')
t1 = d1 / 'tokenizer'
if not Path(str(t1) + '.model').exists():
    x1 = time.time()
    spm.SentencePieceTrainer.train(input=str(b2), model_prefix=str(t1), model_type='unigram', vocab_size=42000, character_coverage=0.9995, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, pad_piece='<pad>', unk_piece='<unk>', control_symbols='<s>,</s>,' + ','.join(b1), byte_fallback=True, input_sentence_size=5000000, shuffle_input_sentence=True, num_threads=os.cpu_count() or 4, train_extremely_large_corpus=True)
    print(f'trained in {(time.time() - x1) / 60:.1f} min')
else:
    print('model already exists - skipping training')
w1 = spm.SentencePieceProcessor(model_file=str(t1) + '.model')
print(f'vocab {w1.get_piece_size():,}')
f1 = 'import re\nMARKERS = %r\n_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")\ndef manual_encode(sp, text):\n    """Encode text that may contain section markers. Markers become their own\n    single reserved id; everything else is encoded normally. Never call\n    sp.encode() directly on text that contains markers."""\n    ids = []\n    for chunk in _RE.split(text):\n        if not chunk or not chunk.strip():\n            continue\n        if chunk in MARKERS:\n            ids.append(sp.piece_to_id(chunk))\n        else:\n            ids.extend(sp.encode(chunk))\n    return ids\ndef manual_decode(sp, ids):\n    """Decode ids back to text, keeping markers visible (plain sp.decode drops\n    control symbols)."""\n    out, buf = [], []\n    for i in ids:\n        p = sp.id_to_piece(i)\n        if p in MARKERS:\n            if buf: out.append(sp.decode(buf)); buf = []\n            out.append(p)\n        else:\n            buf.append(i)\n    if buf: out.append(sp.decode(buf))\n    return " ".join(out)\n' % (b1,)
(d1 / 'manual_encode_wrapper.py').write_text(f1, encoding='utf-8')
r1 = {}
exec(f1, r1)
manual_encode, manual_decode = (r1['manual_encode'], r1['manual_decode'])
s1 = True
print('\nSELF-TEST')
for p1 in b1:
    m1 = w1.piece_to_id(p1)
    l1 = m1 != w1.unk_id() and manual_encode(w1, p1) == [m1]
    s1 &= l1
    print(f"  {p1:16s} id={m1:<6d} {('OK' if l1 else 'FAIL')}")
h1 = '<|translated|><|title|> Bovine serum albumin in Baden-Württemberg <|abstract|> <|methods|> We measured 45 % ( n = 12 ) , p < 0.05 ; Löffler & Smith ? <|endoftext|>'
n1 = manual_encode(w1, h1)
v1 = [w1.id_to_piece(m1) for m1 in n1 if w1.id_to_piece(m1) in b1]
i1 = ['<|translated|>', '<|title|>', '<|abstract|>', '<|methods|>', '<|endoftext|>']
y1 = v1 == i1
s1 &= y1
print(f"  markers stay atomic and in order: {('OK' if y1 else 'FAIL ' + str(v1))}")
z1 = w1.unk_id() not in n1
s1 &= z1
print(f"  no <unk> (ü, ö, &, ? kept via byte fallback): {('OK' if z1 else 'FAIL')}")
g1 = manual_decode(w1, n1)
a2 = all((c2 in g1 for c2 in ['Württemberg', 'Löffler', '&', '?', '45 %'])) and all((p1 in g1 for p1 in i1))
s1 &= a2
print(f"  round-trip keeps special characters and markers: {('OK' if a2 else 'FAIL')}\n    {g1}")
for u1 in ['▁%', '▁/', '▁=', '▁:', '▁;', '▁+', '▁<']:
    if w1.piece_to_id(u1) == w1.unk_id():
        print(f'  note: {u1} not in vocab')
print(f"\n{('ALL SELF-TESTS PASSED' if s1 else 'A SELF-TEST FAILED - do not use this tokenizer yet')}")
(d1 / 'build_info.json').write_text(json.dumps({'recipe': 'L: no injected terms, markers as control_symbols (removed from training text), byte_fallback', 'training_source': str(e1), 'vocab_size': w1.get_piece_size(), 'self_tests_passed': bool(s1)}, indent=2))
print(f'Saved to {d1}')
