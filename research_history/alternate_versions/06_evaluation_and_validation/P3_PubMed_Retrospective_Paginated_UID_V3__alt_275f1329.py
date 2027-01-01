import os, re, sys, csv, json, time, hashlib, random, collections, subprocess, importlib.util, unicodedata
from pathlib import Path
from datetime import datetime, timezone, date, timedelta
from xml.etree import ElementTree as ET
s1 = os.environ.get('P3_BENCHMARK_MODE', 'collect')
e1 = '2026/10/20'
d1 = '2026/10/26'
c1 = 'crdt'
g2 = 2000
r1 = 500
p1 = 12000
j1 = 180
g1 = 2500
f1 = 9000
i2 = 1
j2 = 999999999
q1 = 256
c2 = 0.55
a1 = 2000
b2 = 20261027
e2 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
u1 = os.environ.get('NCBI_EMAIL', '').strip()
t1 = os.environ.get('NCBI_API_KEY', '').strip()
z1 = e2 / 'P3_PUBMED_RETROSPECTIVE_OCT20_26_V3_LOCKED'
v1 = z1 / 'frozen_documents.jsonl'
l1 = z1 / 'frozen_manifest.json'
a2 = z1 / 'collection_progress.json'
d2 = z1 / 'independent_results.json'
b1 = z1 / 'per_document_counts.csv'
k1 = e2 / 'HYBRID70_30_FULL/tokenizer.model'
y1 = e2 / 'P2_v2_tokenizer/tokenizer.model'
h2 = e2 / 'HYBRID70_30_FULL/approved_100_terms.txt'
m1 = e2 / 'HYBRID70_30_FULL/build_manifest.json'
f2 = e2 / 'corpus_train_sample_mixed_with_wiki.txt'
x1 = e2 / 'full_corpus_heldout.txt'
w1 = e2 / 'pubmed_2026_eval_sample.tsv'
h1 = '788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'
i1 = 'e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
n1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
o1 = re.compile('|'.join((re.escape(q5) for q5 in n1)))
k2 = 'P3_FIXED_RETROSPECTIVE_CRDT_PAGINATED_UID_v3'

def i7(i3, f4):
    if not i3:
        raise RuntimeError(f4)


def u7(s6):
    p4 = hashlib.sha256()
    with open(s6, 'rb') as g4:
        for w2 in iter(lambda: g4.read(4 * 1024 * 1024), b''):
            p4.update(w2)
    return p4.hexdigest()


def q4(g8):
    return hashlib.sha256(g8.encode('utf-8')).hexdigest()


def p2(s6, h6):
    s6 = Path(s6)
    k8 = s6.with_name(s6.name + '.tmp')
    k8.write_text(json.dumps(h6, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(k8, s6)


def c3(r7):
    return ' '.join(o1.sub(' ', r7).split())


def f6(r7):
    return q4(c3(r7).casefold())


def z4(w6):
    for w5, v6 in w6:
        if importlib.util.find_spec(w5) is None:
            print('Installing', v6, flush=True)
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', v6])


def m4():
    try:
        return u7(Path(__file__))
    except Exception:
        return None


def w8():
    z4([('sentencepiece', 'sentencepiece')])
    import sentencepiece as spm
    for m6 in [k1, y1, h2, m1]:
        i7(m6.is_file(), f'Missing required model input: {m6}')
    q5 = json.loads(m1.read_text(encoding='utf-8'))
    f8 = [a9.strip() for a9 in h2.read_text(encoding='utf-8-sig').splitlines() if a9.strip()]
    i8 = q4('\n'.join(f8))
    i7(len(f8) == 100 and len(set(f8)) == 100, 'P3 phrase-list count/uniqueness mismatch')
    i7(i8 == q5['terms_sha256'] == h1, 'P3 term-list provenance mismatch')
    i7(u7(k1) == q5['model_sha256'], 'P3 model hash differs from its build manifest')
    i7(q5['source_sha256'] == i1, 'P3 source provenance differs')
    p4 = spm.SentencePieceProcessor(model_file=str(k1))
    m6 = spm.SentencePieceProcessor(model_file=str(y1))
    i7(p4.get_piece_size() == m6.get_piece_size() == 42000, 'Models do not both have 42K pieces')
    for a6, b7 in [('P3', p4), ('P2_v2', m6)]:
        for r5 in n1:
            n8 = b7.piece_to_id(r5)
            i7(n8 != b7.unk_id() and b7.id_to_piece(n8) == r5, f'{a6}: marker invalid: {r5}')
    print('VERIFIED: P3/P2 models, 42K vocabulary, all markers and phrase-list hash.', flush=True)
    return (p4, m6, q5)


def l5():
    v4 = set()
    if w1.exists():
        with w1.open('r', encoding='utf-8-sig', newline='') as g4:
            g7 = csv.DictReader(g4, delimiter='\t')
            i7('pmid' in (g7.fieldnames or []), 'Cannot check 2026 set overlap: pmid column missing')
            v4 = {str(e7.get('pmid', '')).strip() for e7 in g7 if e7.get('pmid')}
        print(f'Blacklisted {len(v4):,} PMIDs from examined 2026 sample.', flush=True)
    else:
        raise FileNotFoundError(f'Refusing independent label without old-PMID exclusion file: {w1}')
    return v4


def c6(y3):
    if y3 is None:
        return ''
    return ' '.join(''.join(y3.itertext()).split())


def o6(b9):
    o7 = ET.fromstring(b9)
    l6 = []
    for y3 in o7.findall('.//PubmedArticle'):
        x6 = c6(y3.find('./MedlineCitation/PMID'))
        o2 = y3.find('./MedlineCitation/Article')
        if not x6 or o2 is None:
            continue
        j8 = c6(o2.find('./ArticleTitle'))
        n2 = o2.find('./Abstract')
        if n2 is None:
            continue
        z6 = []
        for s7 in n2.findall('./AbstractText'):
            x2 = c6(s7)
            if not x2:
                continue
            g5 = (s7.attrib.get('Label') or '').strip()
            z6.append((g5 + '. ' if g5 else '') + x2)
        if not z6:
            continue
        g8 = c3(j8 + ' ' + ' '.join(z6))
        if len(g8.split()) < 40 or not j8:
            continue
        b4 = None
        for s4 in y3.findall('./PubmedData/History/PubMedPubDate'):
            if s4.attrib.get('PubStatus') == 'entrez':
                c9 = c6(s4.find('./Year'))
                v5 = c6(s4.find('./Month'))
                n3 = c6(s4.find('./Day'))
                if c9.isdigit() and v5.isdigit() and n3.isdigit():
                    b4 = f'{int(c9):04d}-{int(v5):02d}-{int(n3):02d}'
                break
        k3 = y3.find('./MedlineCitation/DateCreated')
        l3 = None
        if k3 is not None:
            d9 = c6(k3.find('./Year'))
            u5 = c6(k3.find('./Month'))
            t3 = c6(k3.find('./Day'))
            if d9.isdigit() and u5.isdigit() and t3.isdigit():
                l3 = f'{int(d9):04d}-{int(u5):02d}-{int(t3):02d}'
        l6.append({'pmid': x6, 'entry_date': b4, 'created_date': l3, 'title': j8, 'text_raw': g8})
    return l6


class EUtils:

    def __init__(self):
        z4([('requests', 'requests')])
        import requests
        self.s = requests.Session()
        self.s.headers.update({'User-Agent': 'P3-IndependentTokenizerBenchmark/1.0 (research; contact via NCBI_EMAIL)'})
        self.last = 0.0
        self.exc = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)

    def get(self, endpoint, params):
        c7 = dict(params)
        c7.setdefault('db', 'pubmed')
        c7.setdefault('tool', 'P3TokenizerValidation')
        if u1:
            c7['email'] = u1
        if t1:
            c7['api_key'] = t1
        t2 = f'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{endpoint}'
        for q2 in range(7):
            u3 = c2 - (time.monotonic() - self.last)
            if u3 > 0:
                time.sleep(u3)
            self.last = time.monotonic()
            try:
                e7 = self.s.get(t2, params=c7, timeout=90)
                if e7.status_code in (429, 500, 502, 503, 504):
                    print('NCBI temporary response', e7.status_code, 'retry', q2 + 1, flush=True)
                    time.sleep(min(30, 2 ** q2))
                    continue
                e7.raise_for_status()
                return e7.content
            except self.exc as x3:
                print('NCBI temporary network issue:', str(x3)[:130], flush=True)
                time.sleep(min(30, 2 ** q2))
        raise RuntimeError('NCBI request failed after safe retries. Rerun collection to resume; no lock created.')


def c4(e3, d7, l7=0, k7=0):
    t6 = e3.get('esearch.fcgi', {'term': d7, 'retmode': 'json', 'retstart': str(l7), 'retmax': str(k7)})
    h6 = json.loads(t6.decode('utf-8'))
    if 'esearchresult' not in h6 or 'count' not in h6['esearchresult']:
        raise RuntimeError(f'Unexpected NCBI ESearch response for query: {d7[:180]}')
    return h6['esearchresult']


def h3(e3, q3):
    c7 = f'({q3}:{q3}[{c1}]) AND hasabstract[filter]'
    o3 = int(c4(e3, c7)['count'])
    print('NCBI creation-date', q3, 'abstract matches', o3, flush=True)
    if o3 == 0:
        return ([], 0, [])
    f7 = []
    if o3 <= f1:
        f7.append((c7, o3, None, None))
    else:
        y8 = f'({c7}) AND ({i2}:{j2}[uid])'
        q8 = int(c4(e3, y8)['count'])
        i7(q8 == o3, f'{q3}: UID range unexpectedly covers {q8}/{o3} records. Do not omit records. Expand UID_UPPER after verifying NCBI range semantics.')
        u6 = [(i2, j2, q8)]
        r6 = 0
        while u6:
            k5, r4, z5 = u6.pop()
            r6 += 1
            i7(r6 <= q1, f'{q3}: too many UID partitions; stop rather than silently truncate')
            if z5 == 0:
                continue
            if z5 <= f1:
                h5 = f'({c7}) AND ({k5}:{r4}[uid])'
                f7.append((h5, z5, k5, r4))
                continue
            i7(k5 < r4, f'{q3}: Cannot subdivide UID={k5} with {z5} matches')
            t5 = (k5 + r4) // 2
            i5 = f'({c7}) AND ({k5}:{t5}[uid])'
            m7 = f'({c7}) AND ({t5 + 1}:{r4}[uid])'
            b6 = int(c4(e3, i5)['count'])
            g6 = int(c4(e3, m7)['count'])
            i7(b6 + g6 == z5, f'{q3}: UID partition count mismatch ({b6}+{g6} != {z5}). NCBI records may have changed; no lock created. Retry collector.')
            u6.append((t5 + 1, r4, g6))
            u6.append((k5, t5, b6))
    v4 = []
    r2 = []
    for a8, e4, k5, r4 in f7:
        h5 = []
        for w7 in range(0, e4, g1):
            e8 = min(g1, e4 - w7)
            i7(w7 + e8 <= 10000, 'Internal error: PubMed ESearch 10K ID limit exceeded')
            j7 = c4(e3, a8, l7=w7, k7=e8)
            m3 = int(j7['count'])
            i7(m3 == e4, f'{q3}: NCBI leaf count changed during paginated retrieval: {e4}->{m3}. No lock created. Retry after index stabilizes.')
            n6 = list(map(str, j7.get('idlist', [])))
            i7(len(n6) == e8, f'{q3}: ESearch expected {e8} IDs at offset {w7}, got {len(n6)}')
            i7(all((d8.isdecimal() and (k5 is None or k5 <= int(d8) <= r4) for d8 in n6)), f'{q3}: ESearch returned a PMID outside its partition')
            h5.extend(n6)
        i7(len(set(h5)) == e4, f'{q3}: duplicate IDs or incomplete leaf paging')
        v4.extend(h5)
        r2.append({'uid_min': k5, 'uid_max': r4, 'count': e4, 'n_pages': (e4 + g1 - 1) // g1})
    i7(len(v4) == o3 and len(set(v4)) == o3, f'{q3}: incomplete or duplicate PMID snapshot ({len(set(v4))} distinct of {o3})')
    k4 = int(c4(e3, c7)['count'])
    i7(k4 == o3, f'{q3}: PubMed index count changed during ID snapshot {o3}->{k4}. Do not lock mixed-time pages; rerun collection.')
    print(f'  Complete {q3}: {len(v4):,} unique PMIDs across {len(f7)} leaf partitions', flush=True)
    return (v4, o3, r2)


def v7(q7):
    a3 = {f6(a9['text_moses']) for a9 in q7}
    b3 = {f6(a9['text_raw']) for a9 in q7}
    t7 = a3 | b3
    d3 = {'train_sample': 0, 'heldout': 0, 'prior_2026': 0}
    s5 = set()

    def c8(j4, g5):
        if not j4.exists():
            return False
        with j4.open('r', encoding='utf-8', errors='replace') as g4:
            for r7 in g4:
                if not r7.strip():
                    continue
                d3[g5] += 1
                t4 = f6(r7)
                if t4 in t7:
                    s5.add(t4)
        return True
    if f2.exists():
        i7(u7(f2) == i1, 'Frozen training sample hash unexpectedly changed')
        c8(f2, 'train_sample')
    else:
        raise FileNotFoundError(f'Training-sample overlap audit requires {f2}')
    if x1.exists():
        c8(x1, 'heldout')
    else:
        raise FileNotFoundError(f'Older held-out file required for overlap audit: {x1}')
    with w1.open('r', encoding='utf-8-sig', newline='') as g4:
        for e7 in csv.DictReader(g4, delimiter='\t'):
            d3['prior_2026'] += 1
            r7 = c3((e7.get('title_tok') or '') + ' ' + (e7.get('abstract_tok') or ''))
            if f6(r7) in t7:
                s5.add(f6(r7))
    b8 = [a9 for a9 in q7 if f6(a9['text_moses']) not in s5 and f6(a9['text_raw']) not in s5]
    return (b8, {'files_scanned': d3, 'exact_normalized_matches': len(q7) - len(b8), 'limitations': 'Exact normalized text only; non-identical duplicates and full unsampled 38GB training corpus not exhaustively checked.'})


def a7(h8):
    z4([('sacremoses', 'sacremoses')])
    from sacremoses import MosesTokenizer
    m8 = MosesTokenizer(lang='en')
    l6 = []
    for r7 in h8:
        l6.append(c3(m8.tokenize(r7, return_str=True, escape=False)))
    return l6


def g3():
    i7(not l1.exists(), f'LOCK ALREADY EXISTS at {l1}. Never recollect or reselect after freezing. Set MODE=evaluate.')
    i7((e1, d1, c1) == ('2026/10/20', '2026/10/26', 'crdt'), 'Fixed v3 cohort changed. Make a separate version and document the amendment.')
    i7(0 < r1 <= g2 <= p1, 'Invalid sample thresholds')
    z1.mkdir(parents=True, exist_ok=True)
    w8()
    j6 = l5()
    e3 = EUtils()
    print('COHORT: PubMed CREATED Oct 20-26, 2026. Retrospective; not strictly post-P3-lock.', flush=True)
    print('PROTOCOL: Oct20-26 CRDT window unchanged from v2; UID-range paging fixes 10K PubMed ESearch limit.', flush=True)
    print('HISTORY: v1 returned 1 record; v2 stopped before lock on Oct23 (>10K). No tokenizer results seen.', flush=True)
    w7 = date(2026, 10, 20)
    y7 = date(2026, 10, 26)
    s3 = [(w7 + timedelta(days=u4)).strftime('%Y/%m/%d') for u4 in range((y7 - w7).days + 1)]
    d7 = ' AND '.join([f'({e1}:{d1}[{c1}])', 'hasabstract[filter]'])
    if a2.exists():
        x7 = json.loads(a2.read_text(encoding='utf-8'))
        i7(x7.get('query') == d7 and x7.get('version') == k2, 'Existing progress belongs to another cohort/version')
        y6 = x7['pmid_pool']
        q7 = x7['rows']
        i6 = x7['next_offset']
        o8 = x7['daily_ncbi_counts']
        p6 = x7['partition_audit']
        print('Resuming snapshotted PMID pool at offset', i6, flush=True)
    else:
        r3 = []
        o8 = {}
        p6 = {}
        for q3 in s3:
            v4, z5, q6 = h3(e3, q3)
            o8[q3] = z5
            p6[q3] = q6
            r3.extend(v4)
        i7(len(r3) >= r1, f'Only {len(r3)} matching PMIDs over fixed window. No final lock made; do not silently change dates.')
        i7(len(set(r3)) == len(r3), 'Duplicate PMID in NCBI daily snapshots; abort to preserve cohort semantics')
        random.Random(b2).shuffle(r3)
        y6 = r3
        q7 = []
        i6 = 0
        p2(a2, {'version': k2, 'query': d7, 'next_offset': 0, 'pmid_pool': y6, 'rows': q7, 'daily_ncbi_counts': o8, 'partition_audit': p6, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        print('Snapshotted', len(y6), 'PMIDs before any evaluation.', flush=True)
    e5 = set((a9['pmid'] for a9 in q7))
    z7 = min(len(y6), p1)
    p5 = '2026-10-20'
    u8 = '2026-10-26'
    while i6 < z7 and len(q7) < g2:
        v4 = y6[i6:i6 + j1]
        h4 = o6(e3.get('efetch.fcgi', {'id': ','.join(v4), 'retmode': 'xml'}))
        w4 = set(v4)
        z3 = []
        for e7 in h4:
            if e7['pmid'] not in w4 or e7['pmid'] in j6 or e7['pmid'] in e5:
                continue
            if e7['created_date'] is None or not p5 <= e7['created_date'] <= u8:
                continue
            z3.append(e7)
            e5.add(e7['pmid'])
        y5 = a7([e7['text_raw'] for e7 in z3])
        for e7, e6 in zip(z3, y5):
            if not e6:
                continue
            e7['text_moses'] = e6
            q7.append(e7)
            if len(q7) >= g2:
                break
        i6 += len(v4)
        p2(a2, {'version': k2, 'query': d7, 'next_offset': i6, 'pmid_pool': y6, 'rows': q7, 'daily_ncbi_counts': o8, 'partition_audit': p6, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        print('Collected', len(q7), 'eligible /', i6, 'PMIDs inspected', flush=True)
    i7(len(q7) >= r1, f'Only {len(q7)} eligible abstracts, below fixed minimum {r1}; no final lock created.')
    r8 = []
    d5 = set()
    for p7 in q7:
        c5 = f6(p7['text_moses'])
        if c5 not in d5:
            r8.append(p7)
            d5.add(c5)
    q7, r2 = v7(r8)
    i7(len(q7) >= r1, f'Only {len(q7)} after duplicate and accessible-corpus audits. No final lock created.')
    q7 = q7[:g2]
    for a5 in q7:
        a5['sha256_raw'] = q4(a5['text_raw'])
        a5['sha256_moses'] = q4(a5['text_moses'])
    k8 = v1.with_suffix('.tmp')
    with k8.open('w', encoding='utf-8') as g4:
        for a5 in q7:
            g4.write(json.dumps(a5, ensure_ascii=False, sort_keys=True) + '\n')
    os.replace(k8, v1)
    w8()
    m5 = {'version': k2, 'status': 'FROZEN_NEVER_RETUNE', 'created_utc': datetime.now(timezone.utc).isoformat(), 'protocol_change': 'v1 Oct 27-only EDAT returned one PMID; v2 Oct20-26 CRDT snapshot stopped at 10544/day PubMed ESearch limit without scoring; v3 partitions same fixed window by PMID ranges before any tokenizer evaluations', 'classification': 'RETROSPECTIVE_NEWLY_COLLECTED_AND_LOCKED_NOT_STRICT_POST_P3_LOCK', 'query': d7, 'ncbi_create_start': e1, 'ncbi_create_end': d1, 'date_semantics': 'PubMed MEDLINE citation DateCreated (CRDT), not EDAT or publication date', 'daily_ncbi_counts_at_collection': o8, 'ncbi_total_hits_at_collection': sum(o8.values()), 'uid_partition_audit': p6, 'snapshot_method': 'Exhaustive creation-day ESearch; large day split by disjoint UID ranges, paginated leaf ID retrieval (each <=9000)', 'records_examined': i6, 'num_documents': len(q7), 'words_raw': sum((len(a9['text_raw'].split()) for a9 in q7)), 'words_moses': sum((len(a9['text_moses'].split()) for a9 in q7)), 'data_sha256': u7(v1), 'prior_2026_sha256': u7(w1), 'train_source_sha256': i1, 'model_sha256': {'P3': u7(k1), 'P2_v2': u7(y1)}, 'terms_sha256': h1, 'collection_script_sha256': m4(), 'sample_pmids_sha256': q4('\n'.join((a9['pmid'] for a9 in q7))), 'overlap_audit': r2, 'scoring_spec': {'models': ['P3_42K', 'P2_v2_42K', 'BioGPT_published'], 'formats': ['raw_whitespace_collapsed', 'moses_style'], 'token_count': 'every emitted ID counted including standalone ▁; no added model special tokens', 'fertility': 'sum token counts / sum whitespace-separated words', 'CI': '2000 paired document bootstrap resamples, relative percent token savings', 'primary': 'raw_whitespace_collapsed', 'secondary': 'moses_style as legacy-corpus comparison'}, 'limitations': ['Retrospective 20-26 October window overlaps period of P3 final experimental work; do NOT call strictly post-lock.', 'No tokenizer was tuned against this collection before freezing; selection is based on fixed creation dates and a seeded random PMID order.', 'Only exact normalized text overlap against accessible training sample and earlier evaluations was checked, NOT full 38GB corpus.', 'NCBI records may be updated between PMID snapshot and EFetch; creation date is verified in record XML.', 'Moses preprocessing approximates but does not perfectly replicate historical preprocessing.']}
    p2(l1, m5)
    print('\nFROZEN DATASET:', v1, flush=True)
    print('PMIDs:', len(q7), 'SHA256:', m5['data_sha256'], flush=True)
    print('Overlap audit:', r2, flush=True)
    print('LOCK:', l1, flush=True)
    print('COLLECTION LOCKED. Set P3_BENCHMARK_MODE=evaluate and rerun.', flush=True)


def o4(r7):
    if r7.isascii():
        return 'A_ASCII'
    d6 = sum((unicodedata.category(z2).startswith('L') and 'LATIN' not in unicodedata.name(z2, '') for z2 in r7))
    return 'B_nonASCII_no_nonLatin_letters' if d6 == 0 else 'C_nonASCII_with_nonLatin_letters'


def d4():
    i7(l1.is_file() and v1.is_file(), 'No frozen dataset. Run MODE=collect first.')
    i7(not d2.exists(), f'Results already exist: {d2}. DO NOT reevaluate/reselect the test to tune models.')
    m5 = json.loads(l1.read_text(encoding='utf-8'))
    i7(m5['version'] == k2 and m5['status'] == 'FROZEN_NEVER_RETUNE', 'Frozen manifest version/status mismatch')
    i7(u7(v1) == m5['data_sha256'], 'CRITICAL: Frozen data modified after lock')
    i7(u7(w1) == m5['prior_2026_sha256'], 'Prior 2026 blacklist changed after collection')
    p4, m6, _ = w8()
    i7(u7(k1) == m5['model_sha256']['P3'] and u7(y1) == m5['model_sha256']['P2_v2'], 'Frozen model changed after collection')
    z4([('numpy', 'numpy'), ('transformers', 'transformers'), ('sacremoses', 'sacremoses')])
    import numpy as np
    from transformers import AutoTokenizer
    v2 = AutoTokenizer.from_pretrained('microsoft/biogpt', use_fast=True)
    i7('microsoft/biogpt' in str(v2.name_or_path), 'Unexpected BioGPT tokenizer source')
    q7 = [json.loads(j5) for j5 in v1.read_text(encoding='utf-8').splitlines() if j5.strip()]
    i7(len(q7) == m5['num_documents'], 'Frozen data row count changed')
    i7(q4('\n'.join((a9['pmid'] for a9 in q7))) == m5['sample_pmids_sha256'], 'Frozen document IDs changed')
    x5 = {'P3_42K': p4, 'P2_v2_42K': m6, 'BioGPT_published': v2}
    h7 = {'version': k2, 'frozen_manifest_sha256': u7(l1), 'dataset_sha256': u7(v1), 'created_utc': datetime.now(timezone.utc).isoformat(), 'model_sha256': m5['model_sha256'], 'scoring_spec': m5['scoring_spec'], 'ncbi_query': m5['query'], 'sample_n': len(q7), 'formats': {}, 'cautions': m5['limitations']}
    j3 = []
    n7 = np.random.default_rng(b2)
    for i4, f3 in [('raw_whitespace_collapsed', 'text_raw'), ('moses_style', 'text_moses')]:
        h8 = [e7[f3] for e7 in q7]
        z8 = np.asarray([len(r7.split()) for r7 in h8], dtype=np.int64)
        i7(np.all(z8 > 0), 'Empty scored document')
        y2 = np.asarray([len(r7.encode('utf-8')) for r7 in h8], dtype=np.int64)
        n4 = [o4(r7) for r7 in h8]
        l8 = {}
        t8 = {}
        o5 = {}
        for a6, q5 in x5.items():
            d8 = np.zeros(len(q7), dtype=np.int64)
            p8 = np.zeros(len(q7), dtype=np.int64)
            f5 = np.zeros(len(q7), dtype=np.int64)
            for u4 in range(0, len(q7), 200):
                w2 = h8[u4:u4 + 200]
                if a6 == 'BioGPT_published':
                    a4 = q5(w2, add_special_tokens=False, return_attention_mask=False, truncation=False, padding=False)['input_ids']
                    s8 = q5.unk_token_id
                    n5 = None
                else:
                    a4 = q5.encode(w2, out_type=int)
                    s8 = q5.unk_id()
                    n5 = q5.piece_to_id('▁')
                for b5, v4 in enumerate(a4, start=u4):
                    d8[b5] = len(v4)
                    p8[b5] = v4.count(s8) if s8 is not None else 0
                    if n5 is not None:
                        f5[b5] = v4.count(n5)
            l8[a6] = d8
            t8[a6] = p8
            o5[a6] = f5
            print(i4, a6, 'fertility', round(float(d8.sum() / z8.sum()), 6), 'tokens', int(d8.sum()), 'UNK', int(p8.sum()), flush=True)
        p3 = {'n_documents': len(q7), 'n_words': int(z8.sum()), 'n_utf8_bytes': int(y2.sum()), 'scores': {}, 'pairwise_vs_P3': {}, 'unicode_subgroups': {}}
        for a6 in x5:
            d8 = l8[a6]
            p3['scores'][a6] = {'tokens': int(d8.sum()), 'fertility': float(d8.sum() / z8.sum()), 'utf8_bytes_per_token': float(y2.sum() / d8.sum()), 'unknown_ids': int(t8[a6].sum()), 'standalone_space_ids': int(o5[a6].sum())}
        for a6 in ['BioGPT_published', 'P2_v2_42K']:
            l2 = l8['P3_42K']
            s2 = l8[a6]
            v3 = s2 - l2
            w3 = []
            for _ in range(a1 // 100):
                y4 = n7.integers(0, len(q7), size=(100, len(q7)))
                m2 = l2[y4].sum(axis=1)
                u2 = s2[y4].sum(axis=1)
                w3.extend(((1 - m2 / u2) * 100).tolist())
            v8 = (1 - l2.sum() / s2.sum()) * 100
            p3['pairwise_vs_P3'][a6] = {'gain_pct_P3_fewer_tokens': float(v8), 'tokens_saved_by_P3': int(v3.sum()), 'bootstrap_95pct_CI_gain_pct': list(map(float, np.quantile(w3, [0.025, 0.975]))), 'documents_P3_better': int(np.count_nonzero(v3 > 0)), 'documents_P3_worse': int(np.count_nonzero(v3 < 0)), 'documents_equal': int(np.count_nonzero(v3 == 0))}
        for l4 in sorted(set(n4)):
            x4 = np.asarray([u4 for u4, a9 in enumerate(n4) if a9 == l4])
            p3['unicode_subgroups'][l4] = {'n_docs': len(x4), 'n_words': int(z8[x4].sum()), 'fertility': {a6: float(l8[a6][x4].sum() / z8[x4].sum()) for a6 in x5}}
        h7['formats'][i4] = p3
        for u4, e7 in enumerate(q7):
            j3.append({'format': i4, 'pmid': e7['pmid'], 'entry_date': e7['entry_date'], 'created_date': e7['created_date'], 'words': int(z8[u4]), 'unicode_group': n4[u4], 'P3_42K': int(l8['P3_42K'][u4]), 'P2_v2_42K': int(l8['P2_v2_42K'][u4]), 'BioGPT_published': int(l8['BioGPT_published'][u4]), 'P3_unknown': int(t8['P3_42K'][u4]), 'P2_unknown': int(t8['P2_v2_42K'][u4]), 'BioGPT_unknown': int(t8['BioGPT_published'][u4])})
    k8 = b1.with_suffix('.csv.tmp')
    with k8.open('w', encoding='utf-8', newline='') as g4:
        x8 = csv.DictWriter(g4, fieldnames=list(j3[0]))
        x8.writeheader()
        x8.writerows(j3)
    os.replace(k8, b1)
    h7['counts_csv_sha256'] = u7(b1)
    p2(d2, h7)
    print('\n=== LOCKED PRIMARY NEW-PUBMED BENCHMARK ===', flush=True)
    for a6, p7 in h7['formats']['raw_whitespace_collapsed']['scores'].items():
        print(a6, 'fertility', f"{p7['fertility']:.6f}", 'tokens', p7['tokens'], 'UNK', p7['unknown_ids'])
    for k6, e9 in h7['formats']['raw_whitespace_collapsed']['pairwise_vs_P3'].items():
        print('P3 vs', k6, 'gain %', round(e9['gain_pct_P3_fewer_tokens'], 4), '95% paired CI', e9['bootstrap_95pct_CI_gain_pct'])
    print('SAVED:', d2, b1, flush=True)
    print('P3 NEW PUBMED INDEPENDENT EVALUATION COMPLETE', flush=True)

if __name__ == '__main__':
    if s1 == 'collect':
        g3()
    elif s1 == 'evaluate':
        d4()
    else:
        raise ValueError("MODE must be 'collect' or 'evaluate'")
