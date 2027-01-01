import argparse, csv, hashlib, json, random, re, sys, subprocess, unicodedata
from pathlib import Path
from datetime import datetime, timezone
try:
    import sentencepiece as spm
except ImportError:
    print('Installing sentencepiece...')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece'])
    import sentencepiece as spm
b1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
c1 = re.compile('|'.join((re.escape(d4) for d4 in b1)))
a1 = '788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'
e1 = 20261026
d1 = 10000

def clean(t3):
    return ' '.join(c1.sub(' ', t3).split())


def r3(a3):
    z1 = hashlib.sha256()
    with a3.open('rb') as t1:
        for j1 in iter(lambda: t1.read(4 * 1024 * 1024), b''):
            z1.update(j1)
    return z1.hexdigest()


def v1(f1, i1):
    e2 = next((j2 for j2, (d4, e4) in enumerate(zip(f1, i1)) if d4 != e4), min(len(f1), len(i1)))

    def l1(o3):
        if e2 >= len(o3):
            return {'char': 'END', 'codepoint': None, 'name': 'END'}
        k1 = o3[e2]
        return {'char': k1, 'codepoint': f'U+{ord(k1):04X}', 'name': unicodedata.name(k1, 'UNKNOWN')}
    return {'offset': e2, 'original': repr(f1[max(0, e2 - 55):e2 + 90]), 'decoded': repr(i1[max(0, e2 - 55):e2 + 90]), 'original_char': l1(f1), 'decoded_char': l1(i1)}


def c4(o3):
    return ' '.join(o3.split())


def m1(f1, i1):
    if f1 == i1:
        return 'exact'
    if unicodedata.normalize('NFKC', f1) == unicodedata.normalize('NFKC', i1):
        return 'NFKC_equivalent'
    if c4(f1) == c4(i1):
        return 'whitespace_only'
    if c4(unicodedata.normalize('NFKC', f1)) == c4(unicodedata.normalize('NFKC', i1)):
        return 'NFKC_plus_whitespace'
    return 'requires_manual_review'


def n3():
    g1 = argparse.ArgumentParser()
    g1.add_argument('--root', default='/content/drive/MyDrive/TRANSFER/tokenizer_ready', help='Path containing HYBRID70_30_FULL, P2_v2_tokenizer, and evaluation files')
    g1.add_argument('--max-examples', type=int, default=100)
    h1, a4 = g1.parse_known_args()
    if a4:
        print('Note: ignored notebook arguments:', a4)
    l3 = Path(h1.root)
    if not l3.exists() and '/content/drive' in str(l3):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except ImportError:
            pass
    c2 = l3 / 'HYBRID70_30_FULL/tokenizer.model'
    w2 = l3 / 'P2_v2_tokenizer/tokenizer.model'
    w3 = l3 / 'HYBRID70_30_FULL/approved_100_terms.txt'
    o2 = l3 / 'HYBRID70_30_FULL/build_manifest.json'
    a2 = l3 / 'full_corpus_heldout.txt'
    x1 = l3 / 'pubmed_2026_eval_sample.tsv'
    for a3 in (c2, w2, w3, o2, a2, x1):
        if not a3.is_file():
            raise FileNotFoundError(f'Required file missing: {a3}')
    q2 = json.loads(o2.read_text(encoding='utf-8'))
    assert r3(c2) == q2['model_sha256'], 'Hybrid SHA mismatch!'
    u3 = [o3.strip() for o3 in w3.read_text(encoding='utf-8-sig').splitlines() if o3.strip()]
    v3 = hashlib.sha256('\n'.join(u3).encode('utf-8')).hexdigest()
    assert len(u3) == 100 and len(set(u3)) == 100
    assert v3 == a1 == q2['terms_sha256'], 'Terms hash changed!'
    f3 = {'HYBRID70_30': spm.SentencePieceProcessor(model_file=str(c2)), 'P2_v2': spm.SentencePieceProcessor(model_file=str(w2))}
    assert all((v2.get_piece_size() == 42000 for v2 in f3.values()))
    g2 = {k2: {m2: v2.piece_to_id(m2) for m2 in b1} for k2, v2 in f3.items()}
    for t2, n2 in g2.items():
        for m2, e2 in n2.items():
            assert e2 != f3[t2].unk_id() and f3[t2].id_to_piece(e2) == m2, (t2, m2, e2)
    print('Verified 42K models, control markers, P3 model hash, and 100-phrase hash.', flush=True)
    k3 = random.Random(e1)
    j3 = []
    s2 = 0
    with a2.open('r', encoding='utf-8', errors='replace') as t1:
        for g3 in t1:
            if not g3.strip():
                continue
            o3 = clean(g3)
            if not o3:
                continue
            s2 += 1
            r1 = ('held_out', s2 - 1, o3)
            if len(j3) < d1:
                j3.append(r1)
            else:
                j2 = k3.randrange(s2)
                if j2 < d1:
                    j3[j2] = r1
    print('Held-out documents read:', s2, '| sampled:', len(j3), flush=True)
    assert s2 == 200621, 'Held-out input changed; do not compare counts with historical audit'
    y1 = []
    with x1.open('r', encoding='utf-8-sig', newline='') as t1:
        h3 = csv.DictReader(t1, delimiter='\t')
        if not {'title_tok', 'abstract_tok'}.issubset(h3.fieldnames or []):
            raise ValueError('Expected title_tok and abstract_tok columns')
        for h2, m3 in enumerate(h3):
            o3 = clean((m3.get('title_tok') or '') + ' ' + (m3.get('abstract_tok') or ''))
            if o3:
                y1.append(('pubmed_2026', h2, o3))
    assert len(y1) == 4985, 'Fresh source changed; do not silently compare counts'
    q1 = j3 + y1
    n1 = {t2: {'exact': 0, 'NFKC_equivalent': 0, 'whitespace_only': 0, 'NFKC_plus_whitespace': 0, 'requires_manual_review': 0, 'unknown_ids': 0} for t2 in f3}
    s1 = {k2: [] for k2 in f3}
    u1 = {k2: set() for k2 in f3}
    d2 = []
    x2 = []
    p3 = 0
    for k2, (s3, i2, o3) in enumerate(q1):
        p1 = {}
        for t2, e3 in f3.items():
            f2 = e3.encode(o3, out_type=int)
            o1 = e3.decode(f2)
            p1[t2] = o1
            n1[t2]['unknown_ids'] += f2.count(e3.unk_id())
            l2 = m1(o3, o1)
            n1[t2][l2] += 1
            if l2 != 'exact':
                u1[t2].add((s3, i2))
                if len(s1[t2]) < max(1, h1.max_examples):
                    s1[t2].append({'source': s3, 'index': i2, 'category': l2, 'first_difference': v1(o3, o1), 'original_length': len(o3), 'decoded_length': len(o1)})
        b2 = p1['HYBRID70_30'] != o3
        b3 = p1['P2_v2'] != o3
        if b2 and (not b3) and (len(d2) < 25):
            d2.append({'source': s3, 'index': i2, 'difference': v1(o3, p1['HYBRID70_30'])})
        if b3 and (not b2) and (len(x2) < 25):
            x2.append({'source': s3, 'index': i2, 'difference': v1(o3, p1['P2_v2'])})
        if p1['HYBRID70_30'] != p1['P2_v2']:
            p3 += 1
        if (k2 + 1) % 3000 == 0:
            print('  checked', k2 + 1, '/', len(q1), flush=True)
    d3 = 'Alpha <|title|> A cohort study <|abstract|> patients with diabetes <|endoftext|>'
    z2 = c1.split(d3)
    w1 = c1.findall(d3)
    r2 = {}
    for t2, v2 in f3.items():
        q3 = []
        for j2, y2 in enumerate(z2):
            if y2:
                q3.extend(v2.encode(y2, out_type=int))
            if j2 < len(w1):
                q3.append(v2.piece_to_id(w1[j2]))
        z3 = [v2.piece_to_id(m2) for m2 in w1]
        c3 = [e2 for e2, y3 in enumerate(q3) if y3 in set(z3)]
        assert [q3[e2] for e2 in c3] == z3, f'Marker order mismatch: {t2}'
        r2[t2] = {'markers': w1, 'ids': z3, 'all_markers_present_in_correct_order': True, 'note': 'Manual split wrapper required; plain sp.encode does not embed control symbols'}
    i3 = {'created_utc': datetime.now(timezone.utc).isoformat(), 'study_type': 'Engineering quality audit on PREVIOUSLY EXAMINED data; NOT an independent test', 'root': str(l3), 'terms_sha256': v3, 'model_sha256': {'HYBRID70_30': r3(c2), 'P2_v2': r3(w2)}, 'source_sha256': {'held': r3(a2), 'pubmed_2026': r3(x1)}, 'sample_method': {'reservoir_n': d1, 'seed': e1, 'fresh_n': len(y1), 'documents_checked': len(q1)}, 'categories': n1, 'mismatch_overlap': {'failed_hybrid': len(u1['HYBRID70_30']), 'failed_p2': len(u1['P2_v2']), 'failed_in_both': len(u1['HYBRID70_30'] & u1['P2_v2']), 'failed_only_hybrid': len(u1['HYBRID70_30'] - u1['P2_v2']), 'failed_only_p2': len(u1['P2_v2'] - u1['HYBRID70_30']), 'different_decoded_texts': p3}, 'examples': s1, 'hybrid_only_examples': d2, 'p2_only_examples': x2, 'marker_checks': r2, 'interpretation_note': 'NFKC equivalence is not proof that the text retains scientific formatting or clinical meaning. Inspect superscript and unit changes.'}
    u2 = l3 / 'P3_CPU_ENGINEERING_AUDIT'
    u2.mkdir(parents=True, exist_ok=True)
    a3 = u2 / 'normalization_marker_report.json'
    x3 = u2 / 'normalization_marker_report.tmp'
    x3.write_text(json.dumps(i3, ensure_ascii=False, indent=2), encoding='utf-8')
    x3.replace(a3)
    print('\n=== NORMALIZATION CLASSIFICATION (actual documents) ===')
    for t2, k1 in n1.items():
        print(t2, k1)
    print('=== FAILURE OVERLAP ===', i3['mismatch_overlap'])
    print('=== MARKERS ===', 'PASS' if all((b4['all_markers_present_in_correct_order'] for b4 in r2.values())) else 'FAIL')
    print('Saved:', a3)
    print('P3 CPU ENGINEERING AUDIT COMPLETE')

if __name__ == '__main__':
    n3()
