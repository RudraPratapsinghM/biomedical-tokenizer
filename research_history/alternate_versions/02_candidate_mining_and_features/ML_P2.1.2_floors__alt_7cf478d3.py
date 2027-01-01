import pandas as pd
import numpy as np
from pathlib import Path
c1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.1_candidates_filtered.tsv')
e1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.2_survivors.tsv')
d1 = Path('D:\\TRANSFER\\P2\\00_inputs\\baselines\\KEEP LIST.txt')
b1 = 5
a1 = 3
print('=' * 60)
print('ML / P2.1.2 -- Frequency + Dispersion Floors')
print('=' * 60)
print('\nLoading P2.1.1 (fragment-filtered) candidate table...')
l1 = pd.read_csv(c1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category'}, keep_default_na=False, na_values=[])
l1 = l1[l1['term'].astype(str).str.strip() != ''].copy()
print(f'Loaded {len(l1):,} candidates')
u1 = l1['term'].str.count(' ')
k1 = [l1['shape'] == 'reconstructed_hyphen', l1['shape'] == 'reconstructed_charge', u1 == 0, u1 == 1, u1 == 2, u1 == 3]
j1 = ['hyphen compound', 'charge compound', 'unigram', 'bigram', 'trigram', '4-gram']
l1['group'] = np.select(k1, j1, default='other')
i1 = l1['group'].value_counts()
print(f'\nApplying floors: frequency >= {b1}, dispersion >= {a1}')
w1 = l1[(l1['frequency'] >= b1) & (l1['dispersion'] >= a1)].copy()
g1 = w1['group'].value_counts()
print(f'\nBEFORE: {len(l1):,} total candidates')
print(f'AFTER:  {len(w1):,} total candidates')
print(f'Removed: {len(l1) - len(w1):,} ({(1 - len(w1) / len(l1)) * 100:.1f}%)')
print()
print(f"{'GROUP':<18} {'BEFORE':>12} {'AFTER':>12} {'% KEPT':>8}")
for n1 in ['unigram', 'bigram', 'trigram', '4-gram', 'hyphen compound', 'charge compound']:
    h1 = i1.get(n1, 0)
    f1 = g1.get(n1, 0)
    t1 = f1 / h1 * 100 if h1 else 0
    print(f'{n1:<18} {h1:>12,} {f1:>12,} {t1:>7.1f}%')
w1[['term', 'frequency', 'dispersion', 'shape']].to_csv(e1, sep='\t', index=False)
print(f'\nSaved: {e1}')
print(f'Size: {e1.stat().st_size / 1000000.0:.1f} MB')
print('\n' + '=' * 60)
print('VALIDATION -- real KEEP LIST terms')
print('=' * 60)

def q1(s1):
    y1 = []
    with open(s1, 'r', encoding='utf-8', errors='replace') as m1:
        for p1 in m1:
            p1 = p1.strip()
            if not p1 or p1.startswith('#') or '{' in p1 or ('}' in p1) or p1.endswith(':'):
                continue
            y1.append(p1.lower())
    return y1

o1 = q1(d1)
print(f'KEEP LIST real terms: {len(o1):,}')
v1 = set(w1['term'])
r1 = [x1 for x1 in o1 if x1 not in v1]
print(f'\nReal KEEP LIST terms that DID NOT survive: {len(r1):,}')
if r1:
    print('Lost terms:', r1)
    print('(Reference from the original run: 3 known slash-notation losses -- balb/c, c57bl/6, dba/2.')
    print(' If the lost list here is meaningfully longer/different, investigate before moving on.)')
else:
    print('ALL real KEEP LIST terms survived the floors.')
print('\n' + '=' * 60)
print('ALL DONE -- P2.1.2_survivors.tsv ready for ML/P2.1.3 (domain-specificity)')
print('=' * 60)
