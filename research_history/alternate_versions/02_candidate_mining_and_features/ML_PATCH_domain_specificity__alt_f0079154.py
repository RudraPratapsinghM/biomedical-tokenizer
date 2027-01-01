import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from wordfreq import word_frequency
c1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.5_scored.tsv')
b1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.5_scored_v2.tsv')
a1 = 1e-10

def o1(b2: str, y1: str):
    if y1 == 'reconstructed_hyphen':
        return b2.split('-')
    if y1 == 'reconstructed_charge':
        return [b2.rstrip('+')]
    return b2.split(' ')


def q1():
    e1 = argparse.ArgumentParser()
    e1.add_argument('--pool', type=Path, default=c1)
    e1.add_argument('--out', type=Path, default=b1)
    e1.add_argument('--quick', action='store_true')
    f1 = e1.parse_args()
    print('=' * 70)
    print('ML_PATCH -- geometric-mean domain_specificity fix' + ('  [QUICK]' if f1.quick else ''))
    print('=' * 70)
    print(f'\nLoading pool: {f1.pool}')
    a2 = time.time()
    t1 = 50000 if f1.quick else None
    k1 = pd.read_csv(f1.pool, sep='\t', keep_default_na=False, na_values={'domain_specificity': [''], 'npmi': ['']}, nrows=t1)
    print(f'Loaded {len(k1):,} rows in {time.time() - a2:.0f}s')
    if not f1.quick:
        assert len(k1) > 5000000, f'expected ~5.48M rows, got {len(k1):,} -- wrong file?'
    u1 = k1['domain_specificity'].copy()
    c2 = int(k1[k1['shape'] == 'glued'].loc[k1['term'].str.count(' ') == 0, 'frequency'].sum())
    print(f'Total corpus tokens (recomputed from this pool): {c2:,}')
    print('\nExtracting unique component words...')
    d1 = set()
    i1 = {}
    for b2, y1 in zip(k1['term'], k1['shape']):
        j1 = o1(str(b2), y1)
        i1[b2, y1] = j1
        d1.update(j1)
    print(f'Unique component words: {len(d1):,}')
    print('Querying wordfreq for each unique word...')
    a2 = time.time()
    f2 = {e2: word_frequency(e2, 'en') for e2 in d1}
    print(f'Done in {time.time() - a2:.0f}s. {sum((1 for d2 in f2.values() if d2 == 0)):,} words unknown to wordfreq.')
    print('\nRecomputing domain_specificity with the geometric-mean fix...')
    n1 = []
    for b2, y1 in zip(k1['term'], k1['shape']):
        j1 = i1[b2, y1]
        h1 = [f2.get(e2, 0.0) for e2 in j1]
        h1 = [m1 if m1 > 0 else a1 for m1 in h1]
        p1 = sum((np.log(m1) for m1 in h1)) / len(h1)
        n1.append(float(np.exp(p1)))
    x1 = k1['frequency'].astype(float).values / c2
    k1['domain_specificity'] = np.log10(x1 / np.array(n1))
    k1.to_csv(f1.out, sep='\t', index=False)
    print(f'\nSaved: {f1.out}  ({f1.out.stat().st_size / 1000000.0:.1f} MB)')
    print('\n' + '=' * 70)
    print('VALIDATION -- before vs after, the specific failure cases')
    print('=' * 70)
    l1 = k1.set_index('term')
    g1 = ['il-10 and il-12p40', 'il-1beta and il-6', 'expression of kruppel-like factor', 'case of purtscher-like retinopathy', 'the', 'patients', 'cell', 'galactosidase']
    print(f"{'Term':<40} {'OLD':>10} {'NEW':>10} {'change':>10}")
    v1 = pd.Series(u1.values, index=k1['term'].values)
    for z1 in g1:
        if z1 in l1.index:
            r1 = l1.loc[z1]
            if isinstance(r1, pd.DataFrame):
                r1 = r1.iloc[0]
            s1 = r1['domain_specificity']
            w1 = v1.get(z1, float('nan'))
            if isinstance(w1, pd.Series):
                w1 = w1.iloc[0]
            print(f'{z1:<40} {w1:>10.3f} {s1:>10.3f} {s1 - w1:>+10.3f}')
        else:
            print(f'{z1:<40} not in this pool')
    print('\nExpect: phrases dominated by one rare sub-word (il-10/il-12p40 style) drop sharply.')
    print('Expect: genuinely specific single terms (galactosidase) and common words (the, patients)')
    print('        change little, since they only ever had one component word to begin with.')
    print('\nALL DONE.')
    if not f1.quick:
        print(f"Next: retrain -- point ML_02_score_pool.py's --pool at {f1.out.name} instead of")
        print("P2.1.5_scored.tsv, and ML_01_cv_compare.py's --pool the same way if you re-run CV.")
        print('The 1,040-row training table also needs its domain_specificity values refreshed from')
        print("this corrected pool before retraining -- the labels don't change, only this one column.")

if __name__ == '__main__':
    q1()
