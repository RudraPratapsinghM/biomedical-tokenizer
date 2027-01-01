import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
d1 = Path('D:\\TRANSFER\\P2\\10_full_corpus_run\\corpus_train_sample_mixed.txt')
i1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\word_freqs_corpus_train_sample_mixed.tsv')
j1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline\\P2.1.1_candidates_filtered.tsv')
k1 = 0.263
f1 = 0.5
STOPWORDS = {'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'by', 'with', 'as', 'that', 'this', 'these', 'those', 'it', 'its', 'from', 'which', 'not', 'no', 'so', 'if', 'than', 'then', 'also', 'can', 'may', 'could', 'would', 'will', 'shall', 'has', 'have', 'had', 'do', 'does', 'did', 'we', 'our'}
e1 = re.compile('^\\d+$')
b1 = {'less', 'greater', 'more', 'fewer', 'than', 'least', 'most', 'equal', 'to', 'at', 'approximately', 'approx', 'or', 'up', 'down', 'over', 'under'}
h1 = re.compile('^\\d+(\\.\\d+)?%?$')
a1 = re.compile('^[\\d,]+(\\.\\d+)?$')

def a2(c3: str) -> bool:
    return bool(h1.match(c3)) or bool(a1.match(c3))


def v1(d3: list) -> bool:
    z1 = any((a2(z2) for z2 in d3))
    if not z1:
        return False
    f2 = [z2 for z2 in d3 if not a2(z2)]
    if not f2:
        return True
    return all((z2.lower() in b1 for z2 in f2))


def e2():
    print('=' * 60)
    print('ML / P2.1.1 -- Stopword-Edge Fragment Filter')
    print('=' * 60)
    print('\nRescanning corpus for real stopword + digit frequencies...')
    s2 = time.time()
    q2 = {z2: 0 for z2 in STOPWORDS}
    t1 = {}
    with open(d1, 'r', encoding='utf-8', errors='replace') as u1:
        for d2 in u1:
            for v2 in d2.split():
                u2 = v2.lower()
                if u2 in q2:
                    q2[u2] += 1
                elif e1.match(v2):
                    t1[v2] = t1.get(v2, 0) + 1
    print(f'Done in {time.time() - s2:.0f}s')
    print('\nLoading P2.1.0 output...')
    s1 = pd.read_csv(i1, sep='\t', dtype={'term': str, 'frequency': 'int32', 'dispersion': 'int32', 'shape': 'category'}, keep_default_na=False, na_values=[])
    s1 = s1[s1['term'].astype(str).str.strip() != ''].copy()
    print(f'Loaded {len(s1):,} candidates')
    x2 = (s1['shape'] == 'glued') & (s1['term'].str.count(' ') == 0)
    y2 = dict(zip(s1.loc[x2, 'term'], s1.loc[x2, 'frequency']))
    y2.update(q2)
    y2.update(t1)
    l1 = (s1['shape'] == 'glued') & (s1['term'].str.count(' ') == 1)
    m1 = {}
    for t2, y1 in zip(s1.loc[l1, 'term'], s1.loc[l1, 'frequency']):
        a3, b3 = t2.split(' ', 1)
        m1[a3, b3] = int(y1)
    g1 = int(s1.loc[x2, 'frequency'].sum()) + sum(q2.values()) + sum(t1.values())
    print(f'Lookups ready. N={g1:,}')

    def npmi_pair(a3, b3):
        n1 = y2.get(a3, 0)
        q1 = y2.get(b3, 0)
        o1 = m1.get((a3, b3), None)
        if n1 == 0 or q1 == 0:
            return -1.0
        if o1 is None:
            o1 = f1
        g2, i2, h2 = (n1 / g1, q1 / g1, o1 / g1)
        k2 = np.log(h2 / (g2 * i2))
        return float(k2 / -np.log(h2))

    def j2(t2, n2):
        if n2 != 'glued' or ' ' not in t2:
            return True
        d3 = t2.split(' ')
        if d3[0].lower() not in STOPWORDS and d3[-1].lower() not in STOPWORDS:
            return True
        m2 = npmi_pair(d3[0], d3[1]) if len(d3) > 1 else -1.0
        if d3[-1].lower() in STOPWORDS and len(d3) > 1:
            m2 = max(m2, npmi_pair(d3[-2], d3[-1]))
        return m2 >= k1
    print('\nApplying stopword-edge cohesion filter + numeric/comparison filter...')
    s2 = time.time()
    b2 = []
    for t2, n2 in zip(s1['term'], s1['shape']):
        if n2 != 'glued':
            b2.append(True)
            continue
        d3 = t2.split(' ')
        if v1(d3):
            b2.append(False)
            continue
        b2.append(j2(t2, n2))
    x1 = s1[b2].copy()
    print(f'Done in {time.time() - s2:.0f}s')
    print(f'\nBEFORE: {len(s1):,}  AFTER: {len(x1):,}  Removed: {len(s1) - len(x1):,} ({(1 - len(x1) / len(s1)) * 100:.1f}%)')
    x1.to_csv(j1, sep='\t', index=False)
    print(f'\nSaved: {j1}  ({j1.stat().st_size / 1000000.0:.1f} MB)')
    print('\n' + '=' * 60)
    print('VALIDATION -- known fixed phrases vs known fragments')
    print('=' * 60)
    r1 = ['a priori', 'in vitro', 'in vivo', 'per os', 'of isoprenaline', 'the denervated', 'by preincubation', 'noradrenaline in', 'of carbachol', 'the proband']
    l2 = set(x1['term'])
    for r2 in r1:
        o2 = 'KEPT' if r2 in l2 else 'REMOVED (or not in this corpus)'
        print(f'  {r2:<25} -> {o2}')
    print('\nFirst 4 SHOULD say KEPT, rest SHOULD say REMOVED (if present in this corpus at all).')
    print('If any mismatch, the numeric/comparison filter regex needs a closer look before trusting this run.')

if __name__ == '__main__':
    e2()
