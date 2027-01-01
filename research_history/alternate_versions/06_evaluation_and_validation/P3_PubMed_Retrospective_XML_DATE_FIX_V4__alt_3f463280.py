import os, re, sys, csv, json, time, hashlib, random, collections, subprocess, importlib.util, unicodedata
from pathlib import Path
from datetime import datetime, timezone, date, timedelta
from xml.etree import ElementTree as ET
s1 = os.environ.get('P3_BENCHMARK_MODE', 'collect')
e1 = '2026/10/20'
d1 = '2026/10/26'
c1 = 'crdt'
h2 = 2000
r1 = 500
p1 = 12000
j1 = 180
g1 = 2500
f1 = 9000
j2 = 1
k2 = 999999999
q1 = 256
d2 = 0.55
a1 = 2000
c2 = 20261027
f2 = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
u1 = os.environ.get('NCBI_EMAIL', '').strip()
t1 = os.environ.get('NCBI_API_KEY', '').strip()
z1 = f2 / 'P3_PUBMED_RETROSPECTIVE_OCT20_26_V4_LOCKED'
a2 = f2 / 'P3_PUBMED_RETROSPECTIVE_OCT20_26_V3_LOCKED'
v1 = z1 / 'frozen_documents.jsonl'
l1 = z1 / 'frozen_manifest.json'
b2 = z1 / 'collection_progress.json'
e2 = z1 / 'independent_results.json'
b1 = z1 / 'per_document_counts.csv'
k1 = f2 / 'HYBRID70_30_FULL/tokenizer.model'
y1 = f2 / 'P2_v2_tokenizer/tokenizer.model'
i2 = f2 / 'HYBRID70_30_FULL/approved_100_terms.txt'
m1 = f2 / 'HYBRID70_30_FULL/build_manifest.json'
g2 = f2 / 'corpus_train_sample_mixed_with_wiki.txt'
x1 = f2 / 'full_corpus_heldout.txt'
w1 = f2 / 'pubmed_2026_eval_sample.tsv'
h1 = '788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'
i1 = 'e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
n1 = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
o1 = re.compile('|'.join((re.escape(s5) for s5 in n1)))
l2 = 'P3_FIXED_RETROSPECTIVE_CRDT_XML_FIXED_v4'

def o7(k3, g4):
    if not k3:
        raise RuntimeError(g4)


def a8(u6):
    r4 = hashlib.sha256()
    with open(u6, 'rb') as h4:
        for y2 in iter(lambda: h4.read(4 * 1024 * 1024), b''):
            r4.update(y2)
    return r4.hexdigest()


def s4(n8):
    return hashlib.sha256(n8.encode('utf-8')).hexdigest()


def r2(u6, j6):
    u6 = Path(u6)
    r8 = u6.with_name(u6.name + '.tmp')
    r8.write_text(json.dumps(j6, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(r8, u6)


def e3(x7):
    return ' '.join(o1.sub(' ', x7).split())


def h6(x7):
    return s4(e3(x7).casefold())


def b5(y6):
    for y5, x6 in y6:
        if importlib.util.find_spec(y5) is None:
            print('Installing', x6, flush=True)
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', x6])


def o4():
    try:
        return a8(Path(__file__))
    except Exception:
        return None


def f9():
    b5([('sentencepiece', 'sentencepiece')])
    import sentencepiece as spm
    for o6 in [k1, y1, i2, m1]:
        o7(o6.is_file(), f'Missing required model input: {o6}')
    s5 = json.loads(m1.read_text(encoding='utf-8'))
    m8 = [j9.strip() for j9 in i2.read_text(encoding='utf-8-sig').splitlines() if j9.strip()]
    p8 = s4('\n'.join(m8))
    o7(len(m8) == 100 and len(set(m8)) == 100, 'P3 phrase-list count/uniqueness mismatch')
    o7(p8 == s5['terms_sha256'] == h1, 'P3 term-list provenance mismatch')
    o7(a8(k1) == s5['model_sha256'], 'P3 model hash differs from its build manifest')
    o7(s5['source_sha256'] == i1, 'P3 source provenance differs')
    r4 = spm.SentencePieceProcessor(model_file=str(k1))
    o6 = spm.SentencePieceProcessor(model_file=str(y1))
    o7(r4.get_piece_size() == o6.get_piece_size() == 42000, 'Models do not both have 42K pieces')
    for c6, g7 in [('P3', r4), ('P2_v2', o6)]:
        for t5 in n1:
            u8 = g7.piece_to_id(t5)
            o7(u8 != g7.unk_id() and g7.id_to_piece(u8) == t5, f'{c6}: marker invalid: {t5}')
    print('VERIFIED: P3/P2 models, 42K vocabulary, all markers and phrase-list hash.', flush=True)
    return (r4, o6, s5)


def n5():
    x4 = set()
    if w1.exists():
        with w1.open('r', encoding='utf-8-sig', newline='') as h4:
            l7 = csv.DictReader(h4, delimiter='\t')
            o7('pmid' in (l7.fieldnames or []), 'Cannot check 2026 set overlap: pmid column missing')
            x4 = {str(j7.get('pmid', '')).strip() for j7 in l7 if j7.get('pmid')}
        print(f'Blacklisted {len(x4):,} PMIDs from examined 2026 sample.', flush=True)
    else:
        raise FileNotFoundError(f'Refusing independent label without old-PMID exclusion file: {w1}')
    return x4


def e6(z3):
    if z3 is None:
        return ''
    return ' '.join(''.join(z3.itertext()).split())


def q6(k9, v3=False):
    u7 = ET.fromstring(k9)
    if u7.tag not in ('PubmedArticleSet', 'PubmedArticle'):
        raise RuntimeError(f'EFetch unexpected XML root <{u7.tag}>: check NCBI response before proceeding')
    q2 = [u7] if u7.tag == 'PubmedArticle' else u7.findall('./PubmedArticle')
    t2 = collections.Counter()
    t2['pubmed_articles'] = len(q2)
    n6 = []
    for z3 in q2:
        z6 = e6(z3.find('./MedlineCitation/PMID'))
        p2 = z3.find('./MedlineCitation/Article')
        if not z6 or p2 is None:
            t2['missing_pmid_or_article'] += 1
            continue
        q8 = e6(p2.find('./ArticleTitle'))
        o2 = p2.find('./Abstract')
        if o2 is None:
            t2['no_article_abstract'] += 1
            continue
        c7 = []
        for y7 in o2.findall('./AbstractText'):
            z2 = e6(y7)
            if not z2:
                continue
            i5 = (y7.attrib.get('Label') or '').strip()
            c7.append((i5 + '. ' if i5 else '') + z2)
        if not c7:
            t2['empty_abstract'] += 1
            continue
        t2['has_nonempty_abstract'] += 1
        n8 = e3(q8 + ' ' + ' '.join(c7))
        if len(n8.split()) < 40 or not q8:
            t2['short_or_missing_title'] += 1
            continue
        m3 = None
        c4 = None
        for u4 in z3.findall('./PubmedData/History/PubMedPubDate'):
            e8 = u4.attrib.get('PubStatus', '')
            if e8 not in ('entrez', 'pubmed'):
                continue
            l9 = e6(u4.find('./Year'))
            x5 = e6(u4.find('./Month'))
            o3 = e6(u4.find('./Day'))
            if l9.isdigit() and x5.isdigit() and o3.isdigit():
                e9 = f'{int(l9):04d}-{int(x5):02d}-{int(o3):02d}'
                if e8 == 'entrez':
                    m3 = e9
                elif e8 == 'pubmed':
                    c4 = e9
        if m3 is None:
            t2['missing_crdt_history'] += 1
        else:
            t2['with_crdt_history'] += 1
        if c4 is None:
            t2['missing_edat_history'] += 1
        n6.append({'pmid': z6, 'entry_date': c4, 'created_date': m3, 'title': q8, 'text_raw': n8})
    t2['parsed_usable_abstracts'] = len(n6)
    return (n6, dict(t2)) if v3 else n6


class EUtils:

    def __init__(self):
        b5([('requests', 'requests')])
        import requests
        self.s = requests.Session()
        self.s.headers.update({'User-Agent': 'P3-IndependentTokenizerBenchmark/1.0 (research; contact via NCBI_EMAIL)'})
        self.last = 0.0
        self.exc = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)

    def get(self, endpoint, params):
        h7 = dict(params)
        h7.setdefault('db', 'pubmed')
        h7.setdefault('tool', 'P3TokenizerValidation')
        if u1:
            h7['email'] = u1
        if t1:
            h7['api_key'] = t1
        v2 = f'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{endpoint}'
        for s2 in range(7):
            u3 = d2 - (time.monotonic() - self.last)
            if u3 > 0:
                time.sleep(u3)
            self.last = time.monotonic()
            try:
                j7 = self.s.get(v2, params=h7, timeout=90)
                if j7.status_code in (429, 500, 502, 503, 504):
                    print('NCBI temporary response', j7.status_code, 'retry', s2 + 1, flush=True)
                    time.sleep(min(30, 2 ** s2))
                    continue
                j7.raise_for_status()
                return j7.content
            except self.exc as y3:
                print('NCBI temporary network issue:', str(y3)[:130], flush=True)
                time.sleep(min(30, 2 ** s2))
        raise RuntimeError('NCBI request failed after safe retries. Rerun collection to resume; no lock created.')


def d4(g3, i7, r7=0, q7=0):
    v6 = g3.get('esearch.fcgi', {'term': i7, 'retmode': 'json', 'retstart': str(r7), 'retmax': str(q7)})
    j6 = json.loads(v6.decode('utf-8'))
    if 'esearchresult' not in j6 or 'count' not in j6['esearchresult']:
        raise RuntimeError(f'Unexpected NCBI ESearch response for query: {i7[:180]}')
    return j6['esearchresult']


def j3(g3, r3):
    h7 = f'({r3}:{r3}[{c1}]) AND hasabstract[filter]'
    p3 = int(d4(g3, h7)['count'])
    print('NCBI creation-date', r3, 'abstract matches', p3, flush=True)
    if p3 == 0:
        return ([], 0, [])
    k7 = []
    if p3 <= f1:
        k7.append((h7, p3, None, None))
    else:
        h9 = f'({h7}) AND ({j2}:{k2}[uid])'
        y8 = int(d4(g3, h9)['count'])
        o7(y8 == p3, f'{r3}: UID range unexpectedly covers {y8}/{p3} records. Do not omit records. Expand UID_UPPER after verifying NCBI range semantics.')
        w6 = [(j2, k2, y8)]
        t6 = 0
        while w6:
            m5, t4, b6 = w6.pop()
            t6 += 1
            o7(t6 <= q1, f'{r3}: too many UID partitions; stop rather than silently truncate')
            if b6 == 0:
                continue
            if b6 <= f1:
                j5 = f'({h7}) AND ({m5}:{t4}[uid])'
                k7.append((j5, b6, m5, t4))
                continue
            o7(m5 < t4, f'{r3}: Cannot subdivide UID={m5} with {b6} matches')
            v5 = (m5 + t4) // 2
            k5 = f'({h7}) AND ({m5}:{v5}[uid])'
            s7 = f'({h7}) AND ({v5 + 1}:{t4}[uid])'
            d6 = int(d4(g3, k5)['count'])
            i6 = int(d4(g3, s7)['count'])
            o7(d6 + i6 == b6, f'{r3}: UID partition count mismatch ({d6}+{i6} != {b6}). NCBI records may have changed; no lock created. Retry collector.')
            w6.append((v5 + 1, t4, i6))
            w6.append((m5, v5, d6))
    x4 = []
    t2 = []
    for h8, f4, m5, t4 in k7:
        j5 = []
        for c8 in range(0, f4, g1):
            l8 = min(g1, f4 - c8)
            o7(c8 + l8 <= 10000, 'Internal error: PubMed ESearch 10K ID limit exceeded')
            p7 = d4(g3, h8, r7=c8, q7=l8)
            n3 = int(p7['count'])
            o7(n3 == f4, f'{r3}: NCBI leaf count changed during paginated retrieval: {f4}->{n3}. No lock created. Retry after index stabilizes.')
            p6 = list(map(str, p7.get('idlist', [])))
            o7(len(p6) == l8, f'{r3}: ESearch expected {l8} IDs at offset {c8}, got {len(p6)}')
            o7(all((k8.isdecimal() and (m5 is None or m5 <= int(k8) <= t4) for k8 in p6)), f'{r3}: ESearch returned a PMID outside its partition')
            j5.extend(p6)
        o7(len(set(j5)) == f4, f'{r3}: duplicate IDs or incomplete leaf paging')
        x4.extend(j5)
        t2.append({'uid_min': m5, 'uid_max': t4, 'count': f4, 'n_pages': (f4 + g1 - 1) // g1})
    o7(len(x4) == p3 and len(set(x4)) == p3, f'{r3}: incomplete or duplicate PMID snapshot ({len(set(x4))} distinct of {p3})')
    m4 = int(d4(g3, h7)['count'])
    o7(m4 == p3, f'{r3}: PubMed index count changed during ID snapshot {p3}->{m4}. Do not lock mixed-time pages; rerun collection.')
    print(f'  Complete {r3}: {len(x4):,} unique PMIDs across {len(k7)} leaf partitions', flush=True)
    return (x4, p3, t2)


def b8(w7):
    c3 = {h6(j9['text_moses']) for j9 in w7}
    d3 = {h6(j9['text_raw']) for j9 in w7}
    z7 = c3 | d3
    f3 = {'train_sample': 0, 'heldout': 0, 'prior_2026': 0}
    u5 = set()

    def j8(l4, i5):
        if not l4.exists():
            return False
        with l4.open('r', encoding='utf-8', errors='replace') as h4:
            for x7 in h4:
                if not x7.strip():
                    continue
                f3[i5] += 1
                v4 = h6(x7)
                if v4 in z7:
                    u5.add(v4)
        return True
    if g2.exists():
        o7(a8(g2) == i1, 'Frozen training sample hash unexpectedly changed')
        j8(g2, 'train_sample')
    else:
        raise FileNotFoundError(f'Training-sample overlap audit requires {g2}')
    if x1.exists():
        j8(x1, 'heldout')
    else:
        raise FileNotFoundError(f'Older held-out file required for overlap audit: {x1}')
    with w1.open('r', encoding='utf-8-sig', newline='') as h4:
        for j7 in csv.DictReader(h4, delimiter='\t'):
            f3['prior_2026'] += 1
            x7 = e3((j7.get('title_tok') or '') + ' ' + (j7.get('abstract_tok') or ''))
            if h6(x7) in z7:
                u5.add(h6(x7))
    i8 = [j9 for j9 in w7 if h6(j9['text_moses']) not in u5 and h6(j9['text_raw']) not in u5]
    return (i8, {'files_scanned': f3, 'exact_normalized_matches': len(w7) - len(i8), 'limitations': 'Exact normalized text only; non-identical duplicates and full unsampled 38GB training corpus not exhaustively checked.'})


def d7(o8):
    b5([('sacremoses', 'sacremoses')])
    from sacremoses import MosesTokenizer
    t8 = MosesTokenizer(lang='en')
    n6 = []
    for x7 in o8:
        n6.append(e3(t8.tokenize(x7, return_str=True, escape=False)))
    return n6


def i3():
    o7(not l1.exists(), f'LOCK ALREADY EXISTS at {l1}. Never recollect or reselect after freezing. Set MODE=evaluate.')
    o7((e1, d1, c1) == ('2026/10/20', '2026/10/26', 'crdt'), 'Fixed v4 cohort changed. Make a separate version and document the amendment.')
    o7(0 < r1 <= h2 <= p1, 'Invalid sample thresholds')
    z1.mkdir(parents=True, exist_ok=True)
    f9()
    l6 = n5()
    g3 = EUtils()
    print('COHORT: PubMed CREATED Oct 20-26, 2026. Retrospective; not strictly post-P3-lock.', flush=True)
    print('V4 FIX: PubMed XML CRDT = History/PubMedPubDate[@PubStatus=entrez] (DateCreated removed in 2018).', flush=True)
    print('PROTOCOL: fixed Oct20-26 CRDT window and same random PMID ordering as V3; no tokenizer scores used.', flush=True)
    print('HISTORY: v1 one record, v2 paging stop, v3 obsolete XML date. No prior tokenizer results seen.', flush=True)
    c8 = date(2026, 10, 20)
    f8 = date(2026, 10, 26)
    t3 = [(c8 + timedelta(days=w4)).strftime('%Y/%m/%d') for w4 in range((f8 - c8).days + 1)]
    i7 = ' AND '.join([f'({e1}:{d1}[{c1}])', 'hasabstract[filter]'])
    if not b2.exists() and (a2 / 'collection_progress.json').exists():
        f7 = a2 / 'collection_progress.json'
        o7(not (a2 / 'frozen_manifest.json').exists(), 'V3 is already frozen; do not migrate any scored or locked benchmark')
        o7(not (a2 / 'independent_results.json').exists(), 'V3 results exist; do not migrate a scored cohort')
        e7 = json.loads(f7.read_text(encoding='utf-8'))
        o7(e7.get('version') == 'P3_FIXED_RETROSPECTIVE_CRDT_PAGINATED_UID_v3', 'Unexpected V3 source version')
        o7(e7.get('query') == i7, 'Prior PMID snapshot uses a different query')
        o7(e7.get('rows') == [], 'V3 had eligible records. Do not change or migrate a partly selected set.')
        b7 = e7['pmid_pool']
        w8 = e7['daily_ncbi_counts']
        o7(len(b7) == sum(w8.values()) and len(set(b7)) == len(b7), 'V3 PMID pool is incomplete or contains duplicates')
        o7(set(w8) == set(t3), 'V3 daily cohort dates changed')
        w5 = {'from_version': e7['version'], 'prior_progress_sha256': a8(f7), 'previous_pmids_inspected': e7['next_offset'], 'reason': 'V3 used obsolete MedlineCitation/DateCreated instead of PubMedPubDate PubStatus=entrez', 'old_eligible_count': 0, 'restarted_efetch_offset': 0}
        d8 = {'version': l2, 'query': i7, 'next_offset': 0, 'pmid_pool': b7, 'rows': [], 'daily_ncbi_counts': w8, 'partition_audit': e7['partition_audit'], 'migration': w5, 'updated_utc': datetime.now(timezone.utc).isoformat()}
        r2(b2, d8)
        print(f'REUSED verified V3 {len(b7):,}-PMID snapshot; restarting EFetch at offset 0 with corrected XML parser.', flush=True)
        print('Migration provenance:', w5, flush=True)
    if b2.exists():
        d8 = json.loads(b2.read_text(encoding='utf-8'))
        o7(d8.get('query') == i7 and d8.get('version') == l2, 'Existing progress belongs to another cohort/version')
        a7 = d8['pmid_pool']
        w7 = d8['rows']
        k6 = d8['next_offset']
        v8 = d8['daily_ncbi_counts']
        r6 = d8['partition_audit']
        w5 = d8.get('migration')
        print('Resuming snapshotted PMID pool at offset', k6, flush=True)
    else:
        s3 = []
        v8 = {}
        r6 = {}
        for r3 in t3:
            x4, b6, s6 = j3(g3, r3)
            v8[r3] = b6
            r6[r3] = s6
            s3.extend(x4)
        o7(len(s3) >= r1, f'Only {len(s3)} matching PMIDs over fixed window. No final lock made; do not silently change dates.')
        o7(len(set(s3)) == len(s3), 'Duplicate PMID in NCBI daily snapshots; abort to preserve cohort semantics')
        random.Random(c2).shuffle(s3)
        a7 = s3
        w7 = []
        k6 = 0
        w5 = None
        r2(b2, {'version': l2, 'query': i7, 'next_offset': 0, 'pmid_pool': a7, 'rows': w7, 'daily_ncbi_counts': v8, 'partition_audit': r6, 'migration': w5, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        print('Snapshotted', len(a7), 'PMIDs before any evaluation.', flush=True)
    g5 = set((j9['pmid'] for j9 in w7))
    g8 = min(len(a7), p1)
    r5 = '2026-10-20'
    c9 = '2026-10-26'
    while k6 < g8 and len(w7) < h2:
        x4 = a7[k6:k6 + j1]
        j4, i4 = q6(g3.get('efetch.fcgi', {'id': ','.join(x4), 'retmode': 'xml'}), v3=True)
        y4 = set(x4)
        a4 = []
        m7 = collections.Counter()
        for j7 in j4:
            if j7['pmid'] not in y4:
                m7['not_in_requested_ids'] += 1
                continue
            if j7['pmid'] in l6:
                m7['previously_examined_pmid'] += 1
                continue
            if j7['pmid'] in g5:
                m7['already_added'] += 1
                continue
            if j7['created_date'] is None:
                m7['missing_crdt'] += 1
                continue
            if not r5 <= j7['created_date'] <= c9:
                m7['crdt_outside_cohort'] += 1
                continue
            a4.append(j7)
            g5.add(j7['pmid'])
        if k6 == 0:
            print('FIRST EFETCH XML DIAGNOSTICS:', i4, 'eligibility_rejections:', dict(m7), flush=True)
            print('FIRST PARSED RECORDS:', [(j7['pmid'], j7['created_date'], j7['entry_date'], j7['title'][:65]) for j7 in j4[:3]], flush=True)
            o7(i4['pubmed_articles'] > 0, 'No PubmedArticle elements; check NCBI XML response')
            o7(i4['parsed_usable_abstracts'] > 0, 'None of the first batch has a usable abstract; inspect NCBI EFetch XML before continuing')
            o7(i4.get('with_crdt_history', 0) > 0, 'CRDT history missing from all fetched records; stop rather than silently reject')
            o7(len(a4) > 0, 'First batch has zero eligible abstracts despite valid CRDT parsing; stop and inspect diagnostics')
        a6 = d7([j7['text_raw'] for j7 in a4])
        for j7, g6 in zip(a4, a6):
            if not g6:
                continue
            j7['text_moses'] = g6
            w7.append(j7)
            if len(w7) >= h2:
                break
        k6 += len(x4)
        r2(b2, {'version': l2, 'query': i7, 'next_offset': k6, 'pmid_pool': a7, 'rows': w7, 'daily_ncbi_counts': v8, 'partition_audit': r6, 'migration': w5, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        print('Collected', len(w7), 'eligible /', k6, 'PMIDs inspected', flush=True)
    o7(len(w7) >= r1, f'Only {len(w7)} eligible abstracts, below fixed minimum {r1}; no final lock created.')
    z8 = []
    f5 = set()
    for v7 in w7:
        e5 = h6(v7['text_moses'])
        if e5 not in f5:
            z8.append(v7)
            f5.add(e5)
    w7, t2 = b8(z8)
    o7(len(w7) >= r1, f'Only {len(w7)} after duplicate and accessible-corpus audits. No final lock created.')
    w7 = w7[:h2]
    for c5 in w7:
        c5['sha256_raw'] = s4(c5['text_raw'])
        c5['sha256_moses'] = s4(c5['text_moses'])
    r8 = v1.with_suffix('.tmp')
    with r8.open('w', encoding='utf-8') as h4:
        for c5 in w7:
            h4.write(json.dumps(c5, ensure_ascii=False, sort_keys=True) + '\n')
    os.replace(r8, v1)
    f9()
    o5 = {'version': l2, 'status': 'FROZEN_NEVER_RETUNE', 'created_utc': datetime.now(timezone.utc).isoformat(), 'protocol_change': 'v1 Oct27 EDAT had one PMID; v2 stopped on 10K ESearch limit; v3 retrieved 32936 PMIDs but rejected all because XML DateCreated was removed in 2018; v4 reads CRDT from PubMedPubDate PubStatus=entrez. No earlier version produced tokenizer scores.', 'classification': 'RETROSPECTIVE_NEWLY_COLLECTED_AND_LOCKED_NOT_STRICT_POST_P3_LOCK', 'query': i7, 'ncbi_create_start': e1, 'ncbi_create_end': d1, 'date_semantics': 'PubMed MEDLINE citation DateCreated (CRDT), not EDAT or publication date', 'daily_ncbi_counts_at_collection': v8, 'ncbi_total_hits_at_collection': sum(v8.values()), 'uid_partition_audit': r6, 'v3_snapshot_migration': w5, 'snapshot_method': 'Exhaustive creation-day ESearch; large day split by disjoint UID ranges, paginated leaf ID retrieval (each <=9000); reuse exact V3 snapshot when eligible', 'records_examined': k6, 'num_documents': len(w7), 'words_raw': sum((len(j9['text_raw'].split()) for j9 in w7)), 'words_moses': sum((len(j9['text_moses'].split()) for j9 in w7)), 'data_sha256': a8(v1), 'prior_2026_sha256': a8(w1), 'train_source_sha256': i1, 'model_sha256': {'P3': a8(k1), 'P2_v2': a8(y1)}, 'terms_sha256': h1, 'collection_script_sha256': o4(), 'sample_pmids_sha256': s4('\n'.join((j9['pmid'] for j9 in w7))), 'overlap_audit': t2, 'scoring_spec': {'models': ['P3_42K', 'P2_v2_42K', 'BioGPT_published'], 'formats': ['raw_whitespace_collapsed', 'moses_style'], 'token_count': 'every emitted ID counted including standalone ▁; no added model special tokens', 'fertility': 'sum token counts / sum whitespace-separated words', 'CI': '2000 paired document bootstrap resamples, relative percent token savings', 'primary': 'raw_whitespace_collapsed', 'secondary': 'moses_style as legacy-corpus comparison'}, 'limitations': ['Retrospective 20-26 October window overlaps period of P3 final experimental work; do NOT call strictly post-lock.', 'No tokenizer scores were viewed before freezing; selection is based on fixed creation dates and a seeded random PMID order. V3 XML date correction performed before scoring.', 'Only exact normalized text overlap against accessible training sample and earlier evaluations was checked, NOT full 38GB corpus.', 'NCBI records may be updated between PMID snapshot and EFetch; creation date is verified in PubMedPubDate PubStatus=entrez.', 'Moses preprocessing approximates but does not perfectly replicate historical preprocessing.']}
    r2(l1, o5)
    print('\nFROZEN DATASET:', v1, flush=True)
    print('PMIDs:', len(w7), 'SHA256:', o5['data_sha256'], flush=True)
    print('Overlap audit:', t2, flush=True)
    print('LOCK:', l1, flush=True)
    print('COLLECTION LOCKED. Set P3_BENCHMARK_MODE=evaluate and rerun.', flush=True)


def q4(x7):
    if x7.isascii():
        return 'A_ASCII'
    f6 = sum((unicodedata.category(b3).startswith('L') and 'LATIN' not in unicodedata.name(b3, '') for b3 in x7))
    return 'B_nonASCII_no_nonLatin_letters' if f6 == 0 else 'C_nonASCII_with_nonLatin_letters'


def e4():
    o7(l1.is_file() and v1.is_file(), 'No frozen dataset. Run MODE=collect first.')
    o7(not e2.exists(), f'Results already exist: {e2}. DO NOT reevaluate/reselect the test to tune models.')
    o5 = json.loads(l1.read_text(encoding='utf-8'))
    o7(o5['version'] == l2 and o5['status'] == 'FROZEN_NEVER_RETUNE', 'Frozen manifest version/status mismatch')
    o7(a8(v1) == o5['data_sha256'], 'CRITICAL: Frozen data modified after lock')
    o7(a8(w1) == o5['prior_2026_sha256'], 'Prior 2026 blacklist changed after collection')
    r4, o6, _ = f9()
    o7(a8(k1) == o5['model_sha256']['P3'] and a8(y1) == o5['model_sha256']['P2_v2'], 'Frozen model changed after collection')
    b5([('numpy', 'numpy'), ('transformers', 'transformers'), ('sacremoses', 'sacremoses')])
    import numpy as np
    from transformers import AutoTokenizer
    x2 = AutoTokenizer.from_pretrained('microsoft/biogpt', use_fast=True)
    o7('microsoft/biogpt' in str(x2.name_or_path), 'Unexpected BioGPT tokenizer source')
    w7 = [json.loads(l5) for l5 in v1.read_text(encoding='utf-8').splitlines() if l5.strip()]
    o7(len(w7) == o5['num_documents'], 'Frozen data row count changed')
    o7(s4('\n'.join((j9['pmid'] for j9 in w7))) == o5['sample_pmids_sha256'], 'Frozen document IDs changed')
    z5 = {'P3_42K': r4, 'P2_v2_42K': o6, 'BioGPT_published': x2}
    n7 = {'version': l2, 'frozen_manifest_sha256': a8(l1), 'dataset_sha256': a8(v1), 'created_utc': datetime.now(timezone.utc).isoformat(), 'model_sha256': o5['model_sha256'], 'scoring_spec': o5['scoring_spec'], 'ncbi_query': o5['query'], 'sample_n': len(w7), 'formats': {}, 'cautions': o5['limitations']}
    l3 = []
    t7 = np.random.default_rng(c2)
    for k4, h3 in [('raw_whitespace_collapsed', 'text_raw'), ('moses_style', 'text_moses')]:
        o8 = [j7[h3] for j7 in w7]
        i9 = np.asarray([len(x7.split()) for x7 in o8], dtype=np.int64)
        o7(np.all(i9 > 0), 'Empty scored document')
        a3 = np.asarray([len(x7.encode('utf-8')) for x7 in o8], dtype=np.int64)
        p4 = [q4(x7) for x7 in o8]
        s8 = {}
        b9 = {}
        q5 = {}
        for c6, s5 in z5.items():
            k8 = np.zeros(len(w7), dtype=np.int64)
            x8 = np.zeros(len(w7), dtype=np.int64)
            h5 = np.zeros(len(w7), dtype=np.int64)
            for w4 in range(0, len(w7), 200):
                y2 = o8[w4:w4 + 200]
                if c6 == 'BioGPT_published':
                    b4 = s5(y2, add_special_tokens=False, return_attention_mask=False, truncation=False, padding=False)['input_ids']
                    a9 = s5.unk_token_id
                    p5 = None
                else:
                    b4 = s5.encode(y2, out_type=int)
                    a9 = s5.unk_id()
                    p5 = s5.piece_to_id('▁')
                for d5, x4 in enumerate(b4, start=w4):
                    k8[d5] = len(x4)
                    x8[d5] = x4.count(a9) if a9 is not None else 0
                    if p5 is not None:
                        h5[d5] = x4.count(p5)
            s8[c6] = k8
            b9[c6] = x8
            q5[c6] = h5
            print(k4, c6, 'fertility', round(float(k8.sum() / i9.sum()), 6), 'tokens', int(k8.sum()), 'UNK', int(x8.sum()), flush=True)
        q3 = {'n_documents': len(w7), 'n_words': int(i9.sum()), 'n_utf8_bytes': int(a3.sum()), 'scores': {}, 'pairwise_vs_P3': {}, 'unicode_subgroups': {}}
        for c6 in z5:
            k8 = s8[c6]
            q3['scores'][c6] = {'tokens': int(k8.sum()), 'fertility': float(k8.sum() / i9.sum()), 'utf8_bytes_per_token': float(a3.sum() / k8.sum()), 'unknown_ids': int(b9[c6].sum()), 'standalone_space_ids': int(q5[c6].sum())}
        for c6 in ['BioGPT_published', 'P2_v2_42K']:
            m2 = s8['P3_42K']
            u2 = s8[c6]
            w3 = u2 - m2
            x3 = []
            for _ in range(a1 // 100):
                a5 = t7.integers(0, len(w7), size=(100, len(w7)))
                n2 = m2[a5].sum(axis=1)
                w2 = u2[a5].sum(axis=1)
                x3.extend(((1 - n2 / w2) * 100).tolist())
            d9 = (1 - m2.sum() / u2.sum()) * 100
            q3['pairwise_vs_P3'][c6] = {'gain_pct_P3_fewer_tokens': float(d9), 'tokens_saved_by_P3': int(w3.sum()), 'bootstrap_95pct_CI_gain_pct': list(map(float, np.quantile(x3, [0.025, 0.975]))), 'documents_P3_better': int(np.count_nonzero(w3 > 0)), 'documents_P3_worse': int(np.count_nonzero(w3 < 0)), 'documents_equal': int(np.count_nonzero(w3 == 0))}
        for n4 in sorted(set(p4)):
            z4 = np.asarray([w4 for w4, j9 in enumerate(p4) if j9 == n4])
            q3['unicode_subgroups'][n4] = {'n_docs': len(z4), 'n_words': int(i9[z4].sum()), 'fertility': {c6: float(s8[c6][z4].sum() / i9[z4].sum()) for c6 in z5}}
        n7['formats'][k4] = q3
        for w4, j7 in enumerate(w7):
            l3.append({'format': k4, 'pmid': j7['pmid'], 'entry_date': j7['entry_date'], 'created_date': j7['created_date'], 'words': int(i9[w4]), 'unicode_group': p4[w4], 'P3_42K': int(s8['P3_42K'][w4]), 'P2_v2_42K': int(s8['P2_v2_42K'][w4]), 'BioGPT_published': int(s8['BioGPT_published'][w4]), 'P3_unknown': int(b9['P3_42K'][w4]), 'P2_unknown': int(b9['P2_v2_42K'][w4]), 'BioGPT_unknown': int(b9['BioGPT_published'][w4])})
    r8 = b1.with_suffix('.csv.tmp')
    with r8.open('w', encoding='utf-8', newline='') as h4:
        g9 = csv.DictWriter(h4, fieldnames=list(l3[0]))
        g9.writeheader()
        g9.writerows(l3)
    os.replace(r8, b1)
    n7['counts_csv_sha256'] = a8(b1)
    r2(e2, n7)
    print('\n=== LOCKED PRIMARY NEW-PUBMED BENCHMARK ===', flush=True)
    for c6, v7 in n7['formats']['raw_whitespace_collapsed']['scores'].items():
        print(c6, 'fertility', f"{v7['fertility']:.6f}", 'tokens', v7['tokens'], 'UNK', v7['unknown_ids'])
    for m6, m9 in n7['formats']['raw_whitespace_collapsed']['pairwise_vs_P3'].items():
        print('P3 vs', m6, 'gain %', round(m9['gain_pct_P3_fewer_tokens'], 4), '95% paired CI', m9['bootstrap_95pct_CI_gain_pct'])
    print('SAVED:', e2, b1, flush=True)
    print('P3 NEW PUBMED INDEPENDENT EVALUATION COMPLETE', flush=True)

if __name__ == '__main__':
    if s1 == 'collect':
        i3()
    elif s1 == 'evaluate':
        e4()
    else:
        raise ValueError("MODE must be 'collect' or 'evaluate'")
