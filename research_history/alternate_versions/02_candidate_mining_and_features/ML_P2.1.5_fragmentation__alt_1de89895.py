import re
import time
from pathlib import Path
import pandas as pd
import sentencepiece as spm
d1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.4_scored.tsv')
c1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.5_scored.tsv')
b1 = Path('D:\\TRANSFER\\P2\\00_inputs\\baselines\\KEEP LIST.txt')
a1 = Path('D:\\TRANSFER\\P2\\ML\\baseline_tokenizer\\tokenizer.model')
e1 = re.compile('[\\s-]+')

def k1(z1: str, u1: str):
    if u1 == 'reconstructed_hyphen':
        return z1.split('-')
    if u1 == 'reconstructed_charge':
        return [z1.rstrip('+')]
    return [c2 for c2 in e1.split(z1) if c2]


def p1():
    print('=' * 60)
    print('ML / P2.1.5 -- Fragmentation Ratio')
    print('=' * 60)
    if not a1.exists():
        print(f'\nERROR: baseline tokenizer not found at {a1}')
        print('Download mixed_sample_models/tokenizer_0/tokenizer.model from Drive first.')
        return
    print(f'\nUsing baseline tokenizer: {a1}')
    v1 = spm.SentencePieceProcessor()
    v1.load(str(a1))
    print(f'Loaded. Vocab size: {v1.get_piece_size():,}')
    b2 = v1.encode(' beta-galactosidase', out_type=str)
    print(f"Sanity check -- ' beta-galactosidase' -> {b2}  ({len(b2)} pieces)")
    print('\nLoading P2.1.4 survivor table...')
    y1 = time.time()
    f1 = pd.read_csv(d1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category', 'domain_specificity': 'float64', 'npmi': 'float64'}, keep_default_na=False, na_values={'domain_specificity': [''], 'npmi': ['']})
    f1 = f1[f1['term'].astype(str).str.strip() != ''].copy()
    print(f'Loaded {len(f1):,} candidates in {time.time() - y1:.0f}s')
    print('\nScoring fragmentation for all candidates...')
    y1 = time.time()

    def j1(z1: str) -> int:
        return len(v1.encode(' ' + z1, out_type=str))
    s1, d2 = ([], [])
    for l1, (z1, u1) in enumerate(zip(f1['term'], f1['shape'])):
        s1.append(j1(z1))
        e2 = k1(z1, u1)
        d2.append(max(len(e2), 1))
        if (l1 + 1) % 1000000 == 0:
            print(f'  {l1 + 1:,} / {len(f1):,} scored | {time.time() - y1:.0f}s')
    f1['fragmentation_pieces'] = s1
    f1['word_count'] = d2
    f1['fragmentation_ratio'] = f1['fragmentation_pieces'] / f1['word_count']
    print(f'Done in {time.time() - y1:.0f}s')
    f1.to_csv(c1, sep='\t', index=False)
    print(f'\nSaved: {c1}  ({c1.stat().st_size / 1000000.0:.1f} MB)')
    print('\n' + '=' * 60)
    print('VALIDATION -- spot check')
    print('=' * 60)
    w1 = ['cell', 'insulin', 'beta-galactosidase', 'il-6', 'polymerase chain reaction', 'alpha-fetoprotein', 'in vitro', 'a priori', 'patients with']
    g1 = f1.set_index('term')
    print(f"{'TERM':<28} {'WORDS':>6} {'PIECES':>8} {'RATIO':>8}")
    print('-' * 54)
    for x1 in w1:
        if x1 in g1.index:
            t1 = g1.loc[x1]
            if isinstance(t1, pd.DataFrame):
                t1 = t1.iloc[0]
            print(f"{x1:<28} {t1['word_count']:>6.0f} {t1['fragmentation_pieces']:>8.0f} {t1['fragmentation_ratio']:>8.2f}")
        else:
            print(f'{x1:<28} NOT in survivor table')
    print('\n' + '=' * 60)
    print('VALIDATION -- KEEP LIST cross-check')
    print('=' * 60)

    def o1(q1):
        a2 = []
        with open(q1, 'r', encoding='utf-8', errors='replace') as h1:
            for n1 in h1:
                n1 = n1.strip()
                if not n1 or n1.startswith('#') or '{' in n1 or ('}' in n1) or n1.endswith(':'):
                    continue
                a2.append(n1.lower())
        return a2
    m1 = o1(b1)
    i1 = [x1 for x1 in m1 if x1 in g1.index]
    print(f'KEEP LIST terms found: {len(i1)} / {len(m1)}')
    if i1:
        r1 = g1.loc[i1, 'fragmentation_ratio']
        if isinstance(r1, pd.DataFrame):
            r1 = r1.iloc[:, 0]
        print(f'KEEP LIST mean fragmentation_ratio: {r1.mean():.3f}')
    print(f"Overall pool mean fragmentation_ratio: {f1['fragmentation_ratio'].mean():.3f}")
    print('\nExpect: KEEP LIST mean notably higher than overall pool mean')
    print('(real protection-worthy terms fragment more than the general pool, pre-elbow-cut).')
    print('\nALL DONE -- P2.1.5_scored.tsv ready. This is the full re-scored candidate')
    print("pool for the ML ranker -- feed it into train_ml_ranker.py's FULL_POOL_PATH")
    print("(point that script at this file instead of the old formula's P2.1.6 output).")

if __name__ == '__main__':
    p1()
