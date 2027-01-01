import pandas as pd
import numpy as np
from pathlib import Path
import re
import time
a1 = Path('D:\\TRANSFER\\P2\\00_inputs\\corpus\\corpus_moses_vanilla.txt')
d1 = Path('D:\\TRANSFER\\P2\\00_inputs\\corpus\\word_freqs_corpus_moses_vanilla_cleaned.tsv')
i1 = Path('D:\\TRANSFER\\P2\\00_inputs\\corpus\\P2.1.3_scored.tsv')
h1 = Path('D:\\TRANSFER\\P2\\00_inputs\\corpus\\P2.1.4_scored.tsv')
e1 = Path('D:\\TRANSFER\\P2\\00_inputs\\baselines\\KEEP LIST.txt')
f1 = 0.5
j1 = re.compile('[\\s-]+')
b1 = re.compile('^\\d+$')
STOPWORDS = {'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'by', 'with', 'as', 'that', 'this', 'these', 'those', 'it', 'its', 'from', 'which', 'not', 'no', 'so', 'if', 'than', 'then', 'also', 'can', 'may', 'could', 'would', 'will', 'shall', 'has', 'have', 'had', 'do', 'does', 'did', 'we', 'our'}
print('=' * 60)
print('P2.1.4 (corrected) — NPMI')
print('=' * 60)
print('\nRescanning corpus for stopword + digit frequencies...')
c3 = time.time()
a3 = {j3: 0 for j3 in STOPWORDS}
t1 = {}
with open(a1, 'r', encoding='utf-8', errors='replace') as v1:
    for f2 in v1:
        for g3 in f2.split():
            f3 = g3.lower()
            if f3 in a3:
                a3[f3] += 1
            elif b1.match(g3):
                t1[g3] = t1.get(g3, 0) + 1
print(f'Done in {time.time() - c3:.0f}s')
print('\nLoading full pre-floor table, building lookups...')
a2 = pd.read_csv(d1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category'}, keep_default_na=False, na_values=[])
a2 = a2[a2['term'].astype(str).str.strip() != ''].copy()
h3 = (a2['shape'] == 'glued') & (a2['term'].str.count(' ') == 0)
i3 = dict(zip(a2.loc[h3, 'term'], a2.loc[h3, 'frequency']))
i3.update(a3)
i3.update(t1)
k1 = (a2['shape'] == 'glued') & (a2['term'].str.count(' ') == 1)
l1 = {}
for d3, z1 in zip(a2.loc[k1, 'term'], a2.loc[k1, 'frequency']):
    k3, l3 = d3.split(' ', 1)
    l1[k3, l3] = int(z1)
g1 = int(a2.loc[h3, 'frequency'].sum()) + sum(a3.values()) + sum(t1.values())
print(f'Lookups ready. N={g1:,}')

def npmi_pair(k3: str, l3: str) -> float:
    m1 = i3.get(k3, 0)
    o1 = i3.get(l3, 0)
    n1 = l1.get((k3, l3), None)
    if m1 == 0 or o1 == 0:
        return -1.0
    if n1 is None:
        n1 = f1
    m2, o2, n2 = (m1 / g1, o1 / g1, n1 / g1)
    s2 = np.log(n2 / (m2 * o2))
    return float(s2 / -np.log(n2))


def b2(d3: str, y2: str):
    if y2 == 'reconstructed_hyphen':
        return d3.split('-')
    return [j3 for j3 in j1.split(d3) if j3]


def x2(d3: str, y2: str):
    if y2 == 'reconstructed_charge':
        return np.nan
    m3 = b2(d3, y2)
    if len(m3) < 2:
        return np.nan
    q2 = list(zip(m3[:-1], m3[1:]))
    q1 = [(k3, l3) for k3, l3 in q2 if k3.lower() not in STOPWORDS and l3.lower() not in STOPWORDS]
    if q1:
        return min((npmi_pair(k3, l3) for k3, l3 in q1))
    x1 = m3[0].lower() in STOPWORDS
    e2 = m3[-1].lower() in STOPWORDS
    if x1 or e2:
        t2 = []
        if x1:
            t2.append(npmi_pair(m3[0], m3[1]))
        if e2:
            t2.append(npmi_pair(m3[-2], m3[-1]))
        return max(t2)
    return np.nan

print('\nLoading P2.1.3 survivor table...')
r1 = pd.read_csv(i1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category', 'domain_specificity': 'float64'}, keep_default_na=False, na_values={'domain_specificity': ['']})
r1 = r1[r1['term'].astype(str).str.strip() != ''].copy()
print(f'Loaded {len(r1):,} candidates')
print('Scoring NPMI (with edge-rescue fallback)...')
r1['npmi'] = [x2(b3, v2) for b3, v2 in zip(r1['term'], r1['shape'])]
print('Done.')
r1.to_csv(h1, sep='\t', index=False)
print(f'\nSaved: {h1}  ({h1.stat().st_size / 1000000.0:.1f} MB)')
print('\n' + '=' * 60)
print('VALIDATION — spot check')
print('=' * 60)
z2 = ['patients with', 'polymerase chain reaction', 'beta-galactosidase', 'chain reaction', 'cell membrane', 'dose-dependent', 'alpha-fetoprotein', 'loss of function', 'in vitro', 'a priori', 'per os', 'il-6', 'il-1']
s1 = r1.set_index('term')
print(f"{'TERM':<28} {'DOMAIN_SPEC':>12} {'NPMI':>10}")
print('-' * 52)
for b3 in z2:
    if b3 in s1.index:
        u2 = s1.loc[b3]
        if isinstance(u2, pd.DataFrame):
            u2 = u2.iloc[0]
        u1, j2 = (u2['domain_specificity'], u2['npmi'])
        k2 = f'{j2:>10.2f}' if not pd.isna(j2) else f"{'nan (n/a)':>10}"
        print(f'{b3:<28} {u1:>12.2f} {k2}')
    else:
        print(f'{b3:<28} NOT in survivor table')
print('\n' + '=' * 60)
print('VALIDATION — KEEP LIST multi-word coverage')
print('=' * 60)

def g2(r2):
    e3 = []
    with open(r2, 'r', encoding='utf-8', errors='replace') as v1:
        for f2 in v1:
            f2 = f2.strip()
            if not f2 or f2.startswith('#') or '{' in f2 or ('}' in f2) or f2.endswith(':'):
                continue
            e3.append(f2.lower())
    return e3

d2 = g2(e1)
h2 = [b3 for b3 in d2 if ' ' in b3 or '-' in b3]
y1, i2 = ([], 0)
for b3 in h2:
    if b3 in s1.index:
        u2 = s1.loc[b3]
        if isinstance(u2, pd.DataFrame):
            u2 = u2.iloc[0]
        if not pd.isna(u2['npmi']):
            y1.append(u2['npmi'])
        else:
            i2 += 1
y1 = np.array(y1)
print(f'Multi-word KEEP LIST terms with a REAL NPMI score: {len(y1):,} / {len(h2):,}')
print(f'(compare to before this fix: 106 real / 10 n/a)')
print(f'Honestly n/a: {i2:,}')
for l2 in [0, 5, 10, 25, 50, 75, 90, 100]:
    print(f'  p{l2:<4} = {np.percentile(y1, l2):.3f}')
print('\n' + '=' * 60)
print('ALL DONE — P2.1.4_scored.tsv ready for P2.1.5 (fragmentation)')
print('=' * 60)
