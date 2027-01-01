import pandas as pd
import numpy as np
import re
from kneed import KneeLocator
from pathlib import Path
import time
d1 = Path('D:\\TRANSFER\\P2\\00_inputs\\corpus\\P2.1.5_scored.tsv')
g1 = Path('D:\\TRANSFER\\P2\\00_inputs\\corpus\\P2.1.6_tier1_final_v2.tsv')
e1 = Path('D:\\TRANSFER\\P2\\00_inputs\\baselines\\KEEP LIST.txt')
i1 = 0.05
h1 = 20
a1 = (1, 99)
c1 = 500
f1 = 1.0
b1 = re.compile('\\d{1,3}(,\\d{3})+')
print('=' * 60)
print('P2.1.6 v2 — CORRECTED Final Combine')
print('=' * 60)
print('\nLoading P2.1.5 scored table...')
b3 = time.time()
w1 = pd.read_csv(d1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category', 'domain_specificity': 'float64', 'npmi': 'float64', 'fragmentation_pieces': 'int32', 'word_count': 'int32', 'fragmentation_ratio': 'float64'}, keep_default_na=False, na_values={'domain_specificity': [''], 'npmi': ['']})
w1 = w1[w1['term'].astype(str).str.strip() != ''].copy()
print(f'Loaded {len(w1):,} candidates in {time.time() - b3:.0f}s')
w1['log_frequency'] = np.log10(w1['frequency'])
print('\nApplying comma-number filter...')
r1 = w1['term'].str.contains(b1, regex=True)
n2 = r1.sum()
print(f"Removing {n2:,} candidates with comma-separated large numbers (e.g. 'molecular weight of 60,000')")
w1 = w1[~r1].copy()
print(f'Remaining: {len(w1):,}')
w1['fragmentation_ratio_for_scoring'] = w1['fragmentation_ratio'].where(w1['fragmentation_ratio'] > 1.0, np.nan)
l2 = w1['fragmentation_ratio_for_scoring'].notna().sum()
print(f'\nCandidates with genuine fragmentation evidence: {l2:,} / {len(w1):,}')

def r2(z2: pd.Series) -> pd.Series:
    g3 = z2.dropna()
    i2, c2 = np.percentile(g3, a1)
    p1 = z2.clip(i2, c2)
    if c2 == i2:
        return p1 * 0
    return (p1 - i2) / (c2 - i2)

print('\nNormalizing signals...')
for q1 in ['log_frequency', 'domain_specificity', 'npmi', 'fragmentation_ratio_for_scoring']:
    w1[f'{q1}_norm'] = r2(w1[q1])
    print(f"  {q1:<32} -> {w1[f'{q1}_norm'].notna().sum():,} valid values")
print('\nComputing base_score (importance signals only: freq/domspec/npmi)...')
j1 = ['log_frequency_norm', 'domain_specificity_norm', 'npmi_norm']
k1 = w1[j1].to_numpy()
n1 = ~np.isnan(k1)
l1 = n1.sum(axis=1)
m1 = np.nansum(k1, axis=1)
w1['base_score'] = np.where(l1 > 0, m1 / l1, np.nan)
print(f'Computing fragmentation_boost (1.0x neutral -> up to {1 + f1:.1f}x for max fragmentation)...')
b2 = w1['fragmentation_ratio_for_scoring_norm']
w1['fragmentation_boost'] = np.where(b2.notna(), 1.0 + f1 * b2.fillna(0), 1.0)
w1['final_score'] = w1['base_score'] * w1['fragmentation_boost']
o1 = len(w1)
w1 = w1[w1['final_score'].notna()].copy()
print(f'Candidates with a usable final score: {len(w1):,} / {o1:,}')
print('\n' + '=' * 60)
print('Finding the elbow')
print('=' * 60)
w1 = w1.sort_values('final_score', ascending=False).reset_index(drop=True)
y2 = w1['final_score'].to_numpy()
q2 = len(y2)
v2 = np.arange(0, q2, c1)
w2 = y2[v2]
x2 = np.arange(len(w2))
g2 = KneeLocator(x2, w2, curve='convex', direction='decreasing')
if g2.knee is None:
    raise RuntimeError('No elbow found.')
y1 = int(v2[g2.knee])
print(f'Elbow found at index: {y1:,} / {q2:,}')
print(f'Score at elbow: {y2[y1]:.4f}')
f3 = max(round(i1 * y1), h1)
v1 = min(y1 + f3, q2)
print(f'Trail size: {f3:,}  |  Cutoff index: {v1:,}')
w1['tier'] = 'DROPPED'
w1.loc[:y1 - 1, 'tier'] = 'CORE'
w1.loc[y1:v1 - 1, 'tier'] = 'BORDERLINE'
o2 = (w1['tier'] == 'CORE').sum()
m2 = (w1['tier'] == 'BORDERLINE').sum()
p2 = (w1['tier'] == 'DROPPED').sum()
print(f'\nCORE: {o2:,}  BORDERLINE: {m2:,}  DROPPED: {p2:,}')
a2 = ['term', 'final_score', 'base_score', 'fragmentation_boost', 'tier', 'frequency', 'dispersion', 'domain_specificity', 'npmi', 'fragmentation_ratio', 'fragmentation_pieces', 'word_count', 'shape']
s2 = w1.loc[w1['tier'] != 'DROPPED', a2].copy()
s2['decision'] = ''
s2.to_csv(g1, sep='\t', index=False)
print(f'\nSaved: {g1}  ({g1.stat().st_size / 1000000.0:.1f} MB)')
print(f'Rows: {len(s2):,}')
print('\n' + '=' * 60)
print('VALIDATION — did the fix actually work?')
print('=' * 60)
s1 = w1[w1['tier'] == 'CORE'].reset_index(drop=True)
s1['rank'] = np.arange(1, len(s1) + 1)
t1 = w1['final_score'].corr(w1['fragmentation_pieces'])
print(f'New correlation (final_score vs fragmentation_pieces): {t1:.3f}  (was -0.298)')
d2 = w1[w1['term'].str.contains('-', regex=False)].copy()
e2 = d2.merge(w1[['term']].reset_index().rename(columns={'index': 'rank0'}), on='term', how='left')
e2['rank'] = e2['rank0'] + 1
for k2 in [236, 1000, 5000, 10000]:
    u1 = (e2['rank'] <= k2).sum()
    print(f'Hyphenated terms in top {k2:>6,}: {u1}  (was 0/1/13/49 before the fix)')
print('\n' + '=' * 60)
print('REPORTING — KEEP LIST cross-check')
print('=' * 60)

def j2(t2):
    c3 = []
    with open(t2, 'r', encoding='utf-8', errors='replace') as z1:
        for h2 in z1:
            h2 = h2.strip()
            if not h2 or h2.startswith('#') or '{' in h2 or ('}' in h2) or h2.endswith(':'):
                continue
            c3.append(h2.lower())
    return c3

f2 = j2(e1)
x1 = w1.set_index('term')
e3 = {'CORE': 0, 'BORDERLINE': 0, 'DROPPED': 0, 'NOT_IN_TABLE': 0}
for a3 in f2:
    if a3 in x1.index:
        u2 = x1.loc[a3]
        if isinstance(u2, pd.DataFrame):
            u2 = u2.iloc[0]
        e3[u2['tier']] += 1
    else:
        e3['NOT_IN_TABLE'] += 1
print(f'Real KEEP LIST terms: {len(f2):,} total')
for d3, u1 in e3.items():
    print(f'  {d3:<14} {u1:,}  ({u1 / len(f2) * 100:.1f}%)')
print('\n' + '=' * 60)
print('ALL DONE')
print('=' * 60)
