import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
a1 = Path('D:\\TRANSFER\\P2\\10_full_corpus_run\\corpus_train_sample_mixed.txt')
d1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\word_freqs_corpus_train_sample_mixed.tsv')
h1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.3_scored.tsv')
g1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.4_scored.tsv')
e1 = 0.5
STOPWORDS = {'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'by', 'with', 'as', 'that', 'this', 'these', 'those', 'it', 'its', 'from', 'which', 'not', 'no', 'so', 'if', 'than', 'then', 'also', 'can', 'may', 'could', 'would', 'will', 'shall', 'has', 'have', 'had', 'do', 'does', 'did', 'we', 'our'}
b1 = re.compile('^\\d+$')
i1 = re.compile('[\\s-]+')
print('=' * 60)
print('ML / P2.1.4 -- NPMI (with edge-rescue fallback)')
print('=' * 60)
print('\nRescanning corpus for real stopword + digit frequencies...')
q2 = time.time()
n2 = {y2: 0 for y2 in STOPWORDS}
s1 = {}
with open(a1, 'r', encoding='utf-8', errors='replace') as u1:
    for a2 in u1:
        for t2 in a2.split():
            s2 = t2.lower()
            if s2 in n2:
                n2[s2] += 1
            elif b1.match(t2):
                s1[t2] = s1.get(t2, 0) + 1
print(f'Done in {time.time() - q2:.0f}s')
print('\nLoading full pre-floor table, building lookups...')
x1 = pd.read_csv(d1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category'}, keep_default_na=False, na_values=[])
x1 = x1[x1['term'].astype(str).str.strip() != ''].copy()
v2 = (x1['shape'] == 'glued') & (x1['term'].str.count(' ') == 0)
x2 = dict(zip(x1.loc[v2, 'term'], x1.loc[v2, 'frequency']))
x2.update(n2)
x2.update(s1)
print(f'Unigram lookup size: {len(x2):,}')
j1 = (x1['shape'] == 'glued') & (x1['term'].str.count(' ') == 1)
k1 = {}
for r2, v1 in zip(x1.loc[j1, 'term'], x1.loc[j1, 'frequency']):
    z2, a3 = r2.split(' ', 1)
    k1[z2, a3] = int(v1)
print(f'Bigram lookup size: {len(k1):,}')
f1 = int(x1.loc[v2, 'frequency'].sum()) + sum(n2.values()) + sum(s1.values())
print(f'Total corpus tokens (N): {f1:,}')

def npmi_pair(z2: str, a3: str) -> float:
    l1 = x2.get(z2, 0)
    n1 = x2.get(a3, 0)
    m1 = k1.get((z2, a3), None)
    if l1 == 0 or n1 == 0:
        return -1.0
    if m1 is None:
        m1 = e1
    d2, f2, e2 = (l1 / f1, n1 / f1, m1 / f1)
    h2 = np.log(e2 / (d2 * f2))
    return float(h2 / -np.log(e2))


def y1(r2: str, l2: str):
    if l2 == 'reconstructed_hyphen':
        return r2.split('-')
    return [y2 for y2 in i1.split(r2) if y2]


def k2(r2: str, l2: str):
    if l2 == 'reconstructed_charge':
        return np.nan
    b3 = y1(r2, l2)
    if len(b3) < 2:
        return np.nan
    g2 = list(zip(b3[:-1], b3[1:]))
    o1 = []
    t1 = []
    for z1, (z2, a3) in enumerate(g2):
        j2 = npmi_pair(z2, a3)
        u2 = z2.lower() in STOPWORDS or a3.lower() in STOPWORDS
        if not u2:
            o1.append(j2)
        if z1 == 0 and z2.lower() in STOPWORDS:
            t1.append(j2)
        if z1 == len(g2) - 1 and a3.lower() in STOPWORDS:
            t1.append(j2)
    if o1:
        return min(o1)
    if t1:
        return max(t1)
    return np.nan

print('\nLoading P2.1.3 survivor table...')
q1 = pd.read_csv(h1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category', 'domain_specificity': 'float64'}, keep_default_na=False, na_values={'domain_specificity': ['']})
q1 = q1[q1['term'].astype(str).str.strip() != ''].copy()
print(f'Loaded {len(q1):,} candidates')
print('Scoring NPMI (with edge-rescue fallback)...')
q1['npmi'] = [k2(o2, j2) for o2, j2 in zip(q1['term'], q1['shape'])]
print('Done.')
q1.to_csv(g1, sep='\t', index=False)
print(f'\nSaved: {g1}  ({g1.stat().st_size / 1000000.0:.1f} MB)')
print('\n' + '=' * 60)
print('VALIDATION -- spot check')
print('=' * 60)
r1 = q1.set_index('term')
m2 = ['patients with', 'polymerase chain reaction', 'beta-galactosidase', 'loss of function', 'in vitro', 'a priori', 'per os']
for o2 in m2:
    if o2 in r1.index:
        i2 = r1.loc[o2]
        if isinstance(i2, pd.DataFrame):
            i2 = i2.iloc[0]
        b2 = i2['npmi']
        print(f"  {o2:<30} npmi={('nan' if pd.isna(b2) else f'{b2:.3f}')}")
    else:
        print(f'  {o2:<30} NOT in this corpus')
print("\nExpect: 'in vitro'/'a priori'/'per os' show REAL positive numbers (edge-rescue working).")
print("Expect: 'loss of function' stays nan (middle-stopword, correctly NOT rescued).")
print('\nALL DONE -- P2.1.4_scored.tsv ready for ML/P2.1.5 (fragmentation)')
