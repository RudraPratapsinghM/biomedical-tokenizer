!pip -q install sentencepiece protobuf
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
a1 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
c1 = {'zero_inj (tok_0)': a1 / 'mixed_sample_models' / 'tokenizer_0' / 'tokenizer.model', 'floor200_N2000': a1 / 'floor_grid_models' / 'tokenizer_floor200_N2000' / 'tokenizer.model', 'P2_pre_wiki': a1 / 'P2_FINAL_tokenizer' / 'tokenizer.model', 'P2_with_wiki': a1 / 'P2_FINAL_tokenizer_with_wiki' / 'tokenizer.model'}
c1 = {i1: w1 for i1, w1 in c1.items() if w1.exists()}
s1 = {}
for i1, w1 in c1.items():
    l1 = pb.ModelProto()
    l1.ParseFromString(w1.read_bytes())
    s1[i1] = l1

def u1(m1):
    p1 = {}
    for f1, x1 in m1.ListFields():
        if f1.name == 'user_defined_symbols':
            p1[f1.name] = f'[{len(x1)} symbols]'
        elif not isinstance(x1, (str, bytes, int, float, bool)):
            p1[f1.name] = list(x1)
        else:
            p1[f1.name] = x1
    return p1

o1 = list(s1)
for r1 in ['trainer_spec', 'normalizer_spec']:
    print('=' * 100)
    print(r1)
    print('=' * 100)
    e1 = {i1: u1(getattr(s1[i1], r1)) for i1 in o1}
    k1 = sorted(set().union(*[set(a2) for a2 in e1.values()]))
    print(f"{'setting':34s}" + ''.join((f'{n1[:20]:>22s}' for n1 in o1)))
    for j1 in k1:
        y1 = [str(e1[n1].get(j1, '(default)'))[:20] for n1 in o1]
        g1 = '  <-- DIFFERENT' if len(set(y1)) > 1 else ''
        print(f'{j1:34s}' + ''.join((f'{w1:>22s}' for w1 in y1)) + g1)
print('\n' + '=' * 100)
print('Do the vocabularies contain these word-start symbol pieces?')
print('=' * 100)
b1 = ['▁%', '▁/', '▁:', '▁=', '▁;', '▁+', '▁-', '▁<', '▁[', '▁]', '▁"', '▁±', '▁>', '▁al', '▁s']
v1 = {i1: spm.SentencePieceProcessor(model_file=str(w1)) for i1, w1 in c1.items()}
print(f"{'piece':10s}" + ''.join((f'{n1[:20]:>22s}' for n1 in o1)))
for d1 in b1:
    print(f'{d1!r:10s}' + ''.join((f"{('yes' if v1[n1].piece_to_id(d1) != v1[n1].unk_id() else 'NO'):>22s}" for n1 in o1)))
for n1 in o1:
    t1 = v1[n1]
    z1 = sum((1 for h1 in range(t1.get_piece_size()) if (q1 := t1.id_to_piece(h1)).startswith('▁') and len(q1) > 1 and (not q1[1].isalnum())))
    print(f"  {n1:20s} pieces that are '▁' + a symbol at the start: {z1:,}")
