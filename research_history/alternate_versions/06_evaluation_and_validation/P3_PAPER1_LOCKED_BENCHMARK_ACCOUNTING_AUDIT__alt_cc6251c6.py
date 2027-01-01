import csv, json, hashlib, os, math, collections, statistics
from pathlib import Path
a1 = ['/content/gdrive_p3/MyDrive/TRANSFER/tokenizer_ready', '/content/drive/MyDrive/TRANSFER/tokenizer_ready']
g2 = os.environ.get('P3_DRIVE_ROOT')
h2 = [g2] if g2 else a1
d1 = next((Path(y2) for y2 in h2 if (Path(y2) / 'P3_PUBMED_RETROSPECTIVE_OCT20_26_V4_LOCKED' / 'frozen_manifest.json').is_file()), None)
if d1 is None:
    raise RuntimeError('Could not locate V4 lock. Set P3_DRIVE_ROOT to tokenizer_ready folder.')
m1 = d1 / 'P3_PUBMED_RETROSPECTIVE_OCT20_26_V4_LOCKED'
b2 = {t1: m1 / u2 for t1, u2 in {'manifest': 'frozen_manifest.json', 'documents': 'frozen_documents.jsonl', 'results': 'independent_results.json', 'counts': 'per_document_counts.csv'}.items()}
for t1, a2 in b2.items():
    if not a2.is_file():
        raise FileNotFoundError(f'{t1}: {a2}')

def n2(a2):
    p1 = hashlib.sha256()
    with a2.open('rb') as k1:
        for e1 in iter(lambda: k1.read(1024 * 1024), b''):
            p1.update(e1)
    return p1.hexdigest()


def z1(b1, c1, s2=1e-09):
    return math.isclose(float(b1), float(c1), abs_tol=s2, rel_tol=0)

v1 = json.loads(b2['manifest'].read_text(encoding='utf-8'))
f2 = json.loads(b2['results'].read_text(encoding='utf-8'))
assert n2(b2['documents']) == v1['data_sha256'], 'Frozen documents hash mismatch!'
assert n2(b2['counts']) == f2['counts_csv_sha256'], 'CSV hash mismatch!'
assert n2(b2['manifest']) == f2['frozen_manifest_sha256'], 'Manifest changed since evaluation!'
assert f2['dataset_sha256'] == v1['data_sha256'], 'Result dataset hash mismatch!'
assert v1['status'] == 'FROZEN_NEVER_RETUNE', 'Not locked'
with b2['documents'].open(encoding='utf-8') as k1:
    j1 = [json.loads(k2) for k2 in k1 if k2.strip()]
with b2['counts'].open(encoding='utf-8', newline='') as k1:
    m2 = list(csv.DictReader(k1))
assert len(j1) == v1['num_documents'] == 2000, 'Expected locked 2000 docs'
assert len(m2) == 2 * len(j1), 'Expected one CSV row per format per document'
q1 = [str(h1['pmid']) for h1 in j1]
assert len(set(q1)) == len(q1), 'Duplicate PMIDs in frozen cohort'
assert hashlib.sha256('\n'.join(q1).encode()).hexdigest() == v1['sample_pmids_sha256'], 'PMID order changed'
n1 = {'raw_whitespace_collapsed': 'text_raw', 'moses_style': 'text_moses'}
y1 = ['P3_42K', 'P2_v2_42K', 'BioGPT_published']
i2 = collections.defaultdict(list)
for d2 in m2:
    i2[d2['format']].append(d2)
s1 = []
p2 = {}
for l1, g1 in n1.items():
    j2 = i2[l1]
    assert len(j2) == len(j1), f'{l1} CSV rows count mismatch'
    e2 = f2['formats'][l1]
    x2 = 0
    f1 = 0
    q2 = {w1: 0 for w1 in y1}
    t2 = {'P3_42K': 0, 'P2_v2_42K': 0, 'BioGPT_published': 0}
    w2 = {w1: collections.Counter() for w1 in y1 if w1 != 'P3_42K'}
    for r1, (h1, d2) in enumerate(zip(j1, j2)):
        assert str(h1['pmid']) == str(d2['pmid']), f'{l1} order mismatch at {r1}'
        r2 = h1[g1]
        v2 = len(r2.split())
        c1 = len(r2.encode('utf-8'))
        assert v2 == int(d2['words']), f'{l1} incorrect word count at {r1}'
        assert hashlib.sha256(r2.encode('utf-8')).hexdigest() == h1['sha256_raw' if l1.startswith('raw') else 'sha256_moses'], f'{l1} text hash mismatch at {r1}'
        x2 += v2
        f1 += c1
        for w1 in y1:
            q2[w1] += int(d2[w1])
        for w1, u1 in [('P3_42K', 'P3_unknown'), ('P2_v2_42K', 'P2_unknown'), ('BioGPT_published', 'BioGPT_unknown')]:
            t2[w1] += int(d2[u1])
        for w1 in w2:
            i1 = int(d2[w1]) - int(d2['P3_42K'])
            w2[w1]['P3_better' if i1 > 0 else 'P3_worse' if i1 < 0 else 'equal'] += 1
    assert x2 == e2['n_words'], f'{l1} word total wrong'
    assert f1 == e2['n_utf8_bytes'], f'{l1} byte total wrong'
    for w1 in y1:
        k2 = e2['scores'][w1]
        assert q2[w1] == k2['tokens'], f'{l1} {w1} count wrong'
        assert z1(q2[w1] / x2, k2['fertility']), f'{l1} {w1} fertility wrong'
        assert z1(f1 / q2[w1], k2['utf8_bytes_per_token']), f'{l1} {w1} bytes/token wrong'
        assert t2[w1] == k2['unknown_ids'], f'{l1} {w1} unknown count wrong'
    o1 = {}
    for w1 in w2:
        o2 = e2['pairwise_vs_P3'][w1]
        c2 = 100 * (1 - q2['P3_42K'] / q2[w1])
        l2 = q2[w1] - q2['P3_42K']
        assert z1(c2, o2['gain_pct_P3_fewer_tokens']), f'{l1} {w1} gain wrong'
        assert l2 == o2['tokens_saved_by_P3'], f'{l1} {w1} saved-token count wrong'
        for t1, k2 in [('P3_better', 'documents_P3_better'), ('P3_worse', 'documents_P3_worse'), ('equal', 'documents_equal')]:
            assert w2[w1][t1] == o2[k2], f'{l1} {w1} document win counts wrong'
        o1[w1] = round(c2, 6)
    p2[l1] = {'n_docs': len(j1), 'n_words': x2, 'utf8_bytes': f1, 'emitted_tokens': q2, 'unknown_ids': t2, 'relative_gain_pct': o1, 'document_wins': {t1: dict(u2) for t1, u2 in w2.items()}}
print('V4 FILE HASHES, MANIFEST, DOC ORDER, PER-DOC TOKENS, DENOMINATORS, GAINS: ALL PASS')
for l1, k2 in p2.items():
    print('\n', l1)
    print(' documents', k2['n_docs'], 'words', k2['n_words'], 'bytes', k2['utf8_bytes'])
    for w1 in y1:
        print(' ', w1, 'tokens', k2['emitted_tokens'][w1], 'fertility', round(k2['emitted_tokens'][w1] / k2['n_words'], 6), 'unknowns', k2['unknown_ids'][w1])
    for w1, y2 in k2['relative_gain_pct'].items():
        print('  P3 relative savings against', w1, y2, '%')
    print(' document wins:', k2['document_wins'])
d2 = p2['raw_whitespace_collapsed']
w1 = p2['moses_style']
print('\nRAW VS MOSES ACCOUNTING:')
print(' Change in word denominator:', w1['n_words'] - d2['n_words'], '(', round(100 * (w1['n_words'] / d2['n_words'] - 1), 3), '%)')
print(' Change in UTF-8 bytes:', w1['utf8_bytes'] - d2['utf8_bytes'])
for x1 in y1:
    print(' ', x1, 'token change', w1['emitted_tokens'][x1] - d2['emitted_tokens'][x1])
print('\nCI NOTE: Existing bootstrap CIs are preserved as original published run outputs; this audit recomputes arithmetic, not random resampling.')
print('CAVEATS: no independent re-encoding, no near-duplicate detection and no 38GB full corpus overlap screening.')
print('\nP3 V4 LOCKED BENCHMARK ACCOUNTING AUDIT COMPLETE')
