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
h1 = pd.read_csv(b1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category'}, keep_default_na=False, na_values=[])
h1 = h1[h1['term'].astype(str).str.strip() != ''].copy()
print(f'Loaded {len(h1):,} candidates')
u1 = int(h1[h1['shape'] == 'glued'].loc[h1['term'].str.count(' ') == 0, 'frequency'].sum())
print(f'Approx total corpus tokens: {u1:,}')

def l1(t1: str, r1: str):
    if r1 == 'reconstructed_hyphen':
        return t1.split('-')
    if r1 == 'reconstructed_charge':
        return [t1.rstrip('+')]
    return t1.split(' ')

print('\nExtracting unique component words...')
d1 = set()
f1 = {}
for t1, r1 in zip(h1['term'], h1['shape']):
    g1 = l1(t1, r1)
    f1[t1, r1] = g1
    d1.update(g1)
print(f'Unique component words: {len(d1):,}')
print('Querying wordfreq for each unique word...')
x1 = {}
for m1, w1 in enumerate(d1):
    x1[w1] = word_frequency(w1, 'en')
    if (m1 + 1) % 200000 == 0:
        print(f'  {m1 + 1:,} / {len(d1):,} words looked up')
o1 = sum((1 for v1 in x1.values() if v1 == 0))
print(f'Done. {o1:,} words unknown to wordfreq (will use floor).')
print('\nScoring domain-specificity for every candidate...')
k1 = []
for t1, r1 in zip(h1['term'], h1['shape']):
    g1 = f1[t1, r1]
    e1 = [x1.get(w1, 0.0) for w1 in g1]
    e1 = [j1 if j1 > 0 else a1 for j1 in e1]
    n1 = sum((np.log(j1) for j1 in e1)) / len(e1)
    k1.append(float(np.exp(n1)))
p1 = h1['frequency'].values / u1
h1['domain_specificity'] = np.log10(p1 / np.array(k1))
h1.to_csv(c1, sep='\t', index=False)
print(f'\nSaved: {c1}  ({c1.stat().st_size / 1000000.0:.1f} MB)')
print('\n' + '=' * 60)
print('VALIDATION -- spot check')
print('=' * 60)
i1 = h1.set_index('term')
for s1 in ['the', 'patients', 'galactosidase', 'beta-galactosidase', 'cell']:
    if s1 in i1.index:
        q1 = i1.loc[s1]
        if isinstance(q1, pd.DataFrame):
            q1 = q1.iloc[0]
        print(f"  {s1:<25} domain_specificity={q1['domain_specificity']:.3f}")
    else:
        print(f'  {s1:<25} NOT in survivor table')
print("\nExpect: 'the' strongly negative, 'galactosidase'/'beta-galactosidase' strongly positive.")
print('\n' + '=' * 60)
print('VALIDATION -- the specific bug this fix addresses')
print('=' * 60)
for s1 in ['il-10 and il-12p40', 'expression of kruppel-like factor', 'case of purtscher-like retinopathy']:
    if s1 in i1.index:
        q1 = i1.loc[s1]
        if isinstance(q1, pd.DataFrame):
            q1 = q1.iloc[0]
        print(f"  {s1:<40} domain_specificity={q1['domain_specificity']:.3f}")
    else:
        print(f"  {s1:<40} NOT in this corpus's survivor table")
print('\nThese should now score noticeably LOWER than before the fix -- they are')
print('mostly ordinary words (and/of/case/expression) plus one rare identifier,')
print('not genuinely domain-specific phrases throughout.')
print('\nALL DONE -- P2.1.3_scored.tsv ready for ML/P2.1.4 (NPMI)')
