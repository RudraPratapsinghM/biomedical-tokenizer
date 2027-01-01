import re
import json
import time
from pathlib import Path
from collections import Counter
c1 = Path('D:\\TRANSFER\\P2\\10_full_corpus_run\\corpus_train_sample_mixed.txt')
a1 = Path('D:\\TRANSFER\\P2\\ML\\pipeline')
a1.mkdir(parents=True, exist_ok=True)
e1 = 4
f1 = 500000
g1 = 200000
d1 = None
STRUCTURE_TOKENS = {'<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>'}
STOPWORDS = {'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'but', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'by', 'with', 'as', 'that', 'this', 'these', 'those', 'it', 'its', 'from', 'which', 'not', 'no', 'so', 'if', 'than', 'then', 'also', 'can', 'may', 'could', 'would', 'will', 'shall', 'has', 'have', 'had', 'do', 'does', 'did', 'we', 'our'}
h1 = re.compile('^[\\W\\d_]+$')
i1 = re.compile('^[^\\w\\s]+$')
k1 = re.compile('^[A-Za-z][A-Za-z0-9]*$')
b1 = re.compile('^[A-Za-z]{1,4}\\d{0,3}$')

def g2(p1: list) -> bool:
    h2 = ''.join(p1)
    if h1.match(h2):
        return True
    if len(p1) == 1 and len(p1[0]) <= 1:
        return True
    if all((h3.lower() in STOPWORDS for h3 in p1)):
        return True
    if len(p1) > 1:
        if i1.match(p1[0]) or i1.match(p1[-1]):
            return True
    return False


def y1(f3: list):
    clean = [b3 for b3 in f3 if b3 not in STRUCTURE_TOKENS]
    n2 = len(clean)
    q1 = []
    for x2 in range(1, e1 + 1):
        for e2 in range(0, n2 - x2 + 1):
            i3 = clean[e2:e2 + x2]
            if g2(i3):
                continue
            o1 = ' '.join((h3.lower() for h3 in i3))
            q1.append((o1, 'glued'))
    for e2 in range(0, n2 - 2):
        if clean[e2 + 1] == '-' and k1.match(clean[e2]) and k1.match(clean[e2 + 2]):
            o1 = f'{clean[e2].lower()}-{clean[e2 + 2].lower()}'
            q1.append((o1, 'reconstructed_hyphen'))
    for e2 in range(0, n2 - 1):
        if clean[e2 + 1] == '+' and b1.match(clean[e2]):
            o1 = f'{clean[e2].lower()}+'
            q1.append((o1, 'reconstructed_charge'))
    return q1


def b2(p2: Path) -> dict:
    z2 = p2.stat()
    return {'path': str(p2), 'size_bytes': z2.st_size}


def n1(s1: Path):
    a3 = s1.stem
    g3 = a1 / f'word_freqs_{a3}.tsv'
    m2 = a1 / f'word_freqs_{a3}.meta.json'
    return (g3, m2)


def f2(s1: Path) -> bool:
    g3, m2 = n1(s1)
    if not g3.exists() or not m2.exists():
        return False
    try:
        u2 = json.loads(m2.read_text())
    except Exception:
        return False
    u1 = b2(s1)
    return u2.get('size_bytes') == u1['size_bytes'] and u2.get('path') == u1['path']


def q2(a2: Counter, w1: Counter, w2: dict):
    e3 = [d3 for d3, t1 in a2.items() if t1 == 1 and w2.get(d3) == 'glued' and (' ' in d3)]
    for d3 in e3:
        del a2[d3]
        w1.pop(d3, None)
        w2.pop(d3, None)
    return len(e3)


def l1(s1: Path, r2: int):
    print(f'Building fresh frequency + dispersion table for:\n  {s1}')
    c3 = time.time()
    a2 = Counter()
    w1 = Counter()
    w2 = {}
    with open(s1, 'r', encoding='utf-8', errors='replace') as z1:
        for e2, i2 in enumerate(z1):
            if d1 and e2 >= d1:
                break
            f3 = i2.split()
            q1 = y1(f3)
            for o1, v2 in q1:
                a2[o1] += 1
                w2.setdefault(o1, v2)
            for o1 in {m1 for m1, _ in q1}:
                w1[o1] += 1
            if (e2 + 1) % f1 == 0:
                x1 = time.time() - c3
                print(f'  {e2 + 1:>12,} lines | {len(a2):>10,} unique candidates | {x1:.0f}s')
            if (e2 + 1) % g1 == 0:
                o2 = q2(a2, w1, w2)
                print(f'    -- pruned {o2:,} singleton multi-word candidates ({len(a2):,} remain) --')
    o2 = q2(a2, w1, w2)
    print(f'Final prune: removed {o2:,} remaining singleton multi-word candidates')
    j2 = e2 + 1
    x1 = time.time() - c3
    print(f'\nDone scanning in {x1:.0f}s ({x1 / 60:.1f} min)')
    print(f'Lines scanned this run: {j2:,}')
    print(f'Unique candidates (after pruning): {len(a2):,}')
    if d1 is None and j2 != r2:
        print(f'\n*** WARNING: scanned {j2:,} but file has {r2:,} lines. Investigate. ***')
    elif d1 is None:
        print(f'\nConfirmed: scanned all {j2:,} lines, matching real file line count.')
    return (a2, w1, w2)


def t2(s1: Path, a2: Counter, w1: Counter, w2: dict):
    g3, m2 = n1(s1)
    print(f'Writing TSV: {g3}')
    with open(g3, 'w', encoding='utf-8') as z1:
        z1.write('term\tfrequency\tdispersion\tshape\n')
        for d3, t1 in a2.most_common():
            v1 = w1.get(d3, 0)
            v2 = w2.get(d3, 'glued')
            z1.write(f'{d3}\t{t1}\t{v1}\t{v2}\n')
    l2 = b2(s1)
    l2['n_unique_terms'] = len(a2)
    l2['build_time_unix'] = time.time()
    m2.write_text(json.dumps(l2, indent=2))
    y2 = g3.stat().st_size / 1000000.0
    print(f'Saved: {g3.name}  ({y2:.1f} MB)')
    print(f'Saved: {m2.name}')


def k2(s1: Path):
    g3, _ = n1(s1)
    print(f'Loading cached TSV: {g3}')
    a2, w1, w2 = ({}, {}, {})
    with open(g3, 'r', encoding='utf-8') as z1:
        next(z1)
        for i2 in z1:
            d3, t1, v1, v2 = i2.rstrip('\n').split('\t')
            a2[d3] = int(t1)
            w1[d3] = int(v1)
            w2[d3] = v2
    print(f'Loaded {len(a2):,} candidates from cache')
    return (a2, w1, w2)


def c2(s1: Path):
    if not s1.exists():
        raise FileNotFoundError(f'Corpus not found: {s1}')
    print('Counting real lines in corpus file...')
    c3 = time.time()
    with open(s1, 'r', encoding='utf-8', errors='replace') as z1:
        r2 = sum((1 for _ in z1))
    print(f'Real line count: {r2:,} (counted in {time.time() - c3:.0f}s)')
    if f2(s1):
        print('Valid cache found -- matches this exact corpus file (path + size).')
        return k2(s1)
    print('No valid cache found for this corpus -- building fresh.')
    a2, w1, w2 = l1(s1, r2)
    t2(s1, a2, w1, w2)
    return (a2, w1, w2)

if __name__ == '__main__':
    a2, w1, w2 = c2(c1)
    print('\n' + '=' * 60)
    print('SANITY CHECK -- top 20 by frequency')
    print('=' * 60)
    for d3, t1 in Counter(a2).most_common(20):
        print(f'  {d3:<40} freq={t1:<8} disp={w1[d3]:<8} shape={w2[d3]}')
    print('\n' + '=' * 60)
    print('SANITY CHECK -- reconstructed hyphen/charge counts')
    print('=' * 60)
    d2 = [b3 for b3, s2 in w2.items() if s2 == 'reconstructed_hyphen']
    r1 = [b3 for b3, s2 in w2.items() if s2 == 'reconstructed_charge']
    print(f'Total reconstructed_hyphen: {len(d2):,}')
    print(f'Total reconstructed_charge: {len(r1):,}')
    print('\n' + '=' * 60)
    print('SANITY CHECK -- structural spot-check')
    print('=' * 60)
    j1 = ['il-6', 'nf-kb', 'tnf-alpha', 'il-2', 'ca2+', 'na+', 'cd4', 'nad+']
    for d3 in j1:
        if d3 in a2:
            print(f'  {d3:<15} freq={a2[d3]:<8} disp={w1[d3]:<8} shape={w2[d3]}')
        else:
            print(f'  {d3:<15} NOT FOUND')
    print('\nML/P2.1.0 complete. Output ready for ML/P2.1.1.')
