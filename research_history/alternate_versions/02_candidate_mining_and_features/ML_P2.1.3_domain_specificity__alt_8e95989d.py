import pandas as pd
import numpy as np
from pathlib import Path
from wordfreq import word_frequency
b1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.2_survivors.tsv')
c1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.3_scored.tsv')
a1 = 1e-10
print('=' * 60)
print('ML / P2.1.3 -- Domain-Specificity Scoring')
print('=' * 60)
print('\nLoading P2.1.2 survivor table...')
g1 = pd.read_csv(b1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category'}, keep_default_na=False, na_values=[])
g1 = g1[g1['term'].astype(str).str.strip() != ''].copy()
print(f'Loaded {len(g1):,} candidates')
s1 = int(g1[g1['shape'] == 'glued'].loc[g1['term'].str.count(' ') == 0, 'frequency'].sum())
print(f'Approx total corpus tokens: {s1:,}')

def j1(r1: str, p1: str):
    if p1 == 'reconstructed_hyphen':
        return r1.split('-')
    if p1 == 'reconstructed_charge':
        return [r1.rstrip('+')]
    return r1.split(' ')

print('\nExtracting unique component words...')
d1 = set()
e1 = {}
for r1, p1 in zip(g1['term'], g1['shape']):
    f1 = j1(r1, p1)
    e1[r1, p1] = f1
    d1.update(f1)
print(f'Unique component words: {len(d1):,}')
print('Querying wordfreq for each unique word...')
v1 = {}
for l1, u1 in enumerate(d1):
    v1[u1] = word_frequency(u1, 'en')
    if (l1 + 1) % 200000 == 0:
        print(f'  {l1 + 1:,} / {len(d1):,} words looked up')
m1 = sum((1 for t1 in v1.values() if t1 == 0))
print(f'Done. {m1:,} words unknown to wordfreq (will use floor).')
print('\nScoring domain-specificity for every candidate...')
i1 = []
for r1, p1 in zip(g1['term'], g1['shape']):
    f1 = e1[r1, p1]
    k1 = min((v1.get(u1, 0.0) for u1 in f1))
    i1.append(k1 if k1 > 0 else a1)
n1 = g1['frequency'].values / s1
g1['domain_specificity'] = np.log10(n1 / np.array(i1))
g1.to_csv(c1, sep='\t', index=False)
print(f'\nSaved: {c1}  ({c1.stat().st_size / 1000000.0:.1f} MB)')
print('\n' + '=' * 60)
print('VALIDATION -- spot check')
print('=' * 60)
h1 = g1.set_index('term')
for q1 in ['the', 'patients', 'galactosidase', 'beta-galactosidase', 'cell']:
    if q1 in h1.index:
        o1 = h1.loc[q1]
        if isinstance(o1, pd.DataFrame):
            o1 = o1.iloc[0]
        print(f"  {q1:<25} domain_specificity={o1['domain_specificity']:.3f}")
    else:
        print(f'  {q1:<25} NOT in survivor table')
print("\nExpect: 'the' strongly negative, 'galactosidase'/'beta-galactosidase' strongly positive.")
print('\nALL DONE -- P2.1.3_scored.tsv ready for ML/P2.1.4 (NPMI)')
