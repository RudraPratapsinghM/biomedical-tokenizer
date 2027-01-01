"""P3 v4: corrected PubMed XML CRDT parser, frozen retrospective cohort, Colab CPU.

Run with %run /content/P3_PubMed_Retrospective_Paginated_UID_V3.py
First run: P3_BENCHMARK_MODE='collect' (requests NCBI, freezes one new set).
Second run: P3_BENCHMARK_MODE='evaluate' (scores only the frozen set).
The evaluation cannot train a model or modify the original tokenizer files.

NOTE: This v4 cohort is retrospectively dated October 20-26 (NOT post-P3-lock).
Creation-date filtering and partial duplicate audits strengthen independence but
cannot certify absence from the *unavailable* full ~38GB original corpus.
"""
import os, re, sys, csv, json, time, hashlib, random, collections, subprocess, importlib.util, unicodedata
from pathlib import Path
from datetime import datetime, timezone, date, timedelta
from xml.etree import ElementTree as ET

# -------------------------- EDIT ONLY THESE OPTIONS ---------------------------
MODE = os.environ.get('P3_BENCHMARK_MODE','collect')  # collect, then evaluate
ENTRY_START = '2026/10/20'     # Predeclared retrospective PubMed CREATION-date window.
ENTRY_END = '2026/10/26'       # Pre-P3-finalization: NOT a strict prospective cohort.
DATE_FIELD = 'crdt'            # Creation date, not EDAT or publication date.
TARGET_DOCS = 2000            # freeze at most this many eligible documents
MIN_DOCS = 500               # fail safely if there are too few eligible documents
MAX_FETCH_RECORDS = 12000    # bounded number of records fetched for eligibility; PMID snapshot is complete
FETCH_BATCH = 180
ESEARCH_PAGE = 2500       # each leaf has <=9000 hits; retstart + retmax <= 10000
ESEARCH_LEAF_MAX = 9000  # stricter than PubMed 10000-ID ESearch limit
UID_LOWER = 1
UID_UPPER = 999999999   # Wide enough for all existing PubMed PMIDs; verified using count equality
MAX_PARTITIONS_PER_DAY = 256
RATE_LIMIT_SECONDS = 0.55    # ~1.8 requests/sec, below NCBI's no-key limit
BOOTSTRAPS = 2000
RANDOM_SEED = 20261027
ROOT = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
# Optional environment variable NCBI_EMAIL (recommended). Never hardcode API keys.
NCBI_EMAIL = os.environ.get('NCBI_EMAIL','').strip()
NCBI_API_KEY = os.environ.get('NCBI_API_KEY','').strip()
# -----------------------------------------------------------------------------

PREFIX = ROOT/'P3_PUBMED_RETROSPECTIVE_OCT20_26_V4_LOCKED'
PREVIOUS_PREFIX = ROOT/'P3_PUBMED_RETROSPECTIVE_OCT20_26_V3_LOCKED'
NEW_DOCS = PREFIX/'frozen_documents.jsonl'
LOCK = PREFIX/'frozen_manifest.json'
PROGRESS = PREFIX/'collection_progress.json'
RESULTS = PREFIX/'independent_results.json'
COUNTS = PREFIX/'per_document_counts.csv'
HY = ROOT/'HYBRID70_30_FULL/tokenizer.model'
P2 = ROOT/'P2_v2_tokenizer/tokenizer.model'
TERMS = ROOT/'HYBRID70_30_FULL/approved_100_terms.txt'
MANIFEST = ROOT/'HYBRID70_30_FULL/build_manifest.json'
SOURCE = ROOT/'corpus_train_sample_mixed_with_wiki.txt'
OLDER_HELD = ROOT/'full_corpus_heldout.txt'
OLDER_2026 = ROOT/'pubmed_2026_eval_sample.tsv'
EXPECTED_TERMS_SHA = '788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'
EXPECTED_TRAIN_SHA = 'e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MARK_RE=re.compile('|'.join(re.escape(m) for m in MARKERS))
VERSION='P3_FIXED_RETROSPECTIVE_CRDT_XML_FIXED_v4'


def require(condition, explanation):
    if not condition:raise RuntimeError(explanation)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def hash_text(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def atomic_json(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True),encoding='utf-8')
    os.replace(tmp,path)
def canonical(s):return ' '.join(MARK_RE.sub(' ',s).split())
def normalized_key(s):
    # Conservative content key; duplicates with different punctuation may escape.
    return hash_text(canonical(s).casefold())
def install(pkgs):
    for mod,pkg in pkgs:
        if importlib.util.find_spec(mod) is None:
            print('Installing',pkg,flush=True)
            subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])
def get_script_sha():
    try:return sha(Path(__file__))
    except Exception:return None

def verify_models():
    install([('sentencepiece','sentencepiece')])
    import sentencepiece as spm
    for p in [HY,P2,TERMS,MANIFEST]:require(p.is_file(),f'Missing required model input: {p}')
    m=json.loads(MANIFEST.read_text(encoding='utf-8'))
    terms=[x.strip() for x in TERMS.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    th=hash_text('\n'.join(terms))
    require(len(terms)==100 and len(set(terms))==100,'P3 phrase-list count/uniqueness mismatch')
    require(th==m['terms_sha256']==EXPECTED_TERMS_SHA,'P3 term-list provenance mismatch')
    require(sha(HY)==m['model_sha256'],'P3 model hash differs from its build manifest')
    require(m['source_sha256']==EXPECTED_TRAIN_SHA,'P3 source provenance differs')
    h=spm.SentencePieceProcessor(model_file=str(HY))
    p=spm.SentencePieceProcessor(model_file=str(P2))
    require(h.get_piece_size()==p.get_piece_size()==42000,'Models do not both have 42K pieces')
    for name,proc in [('P3',h),('P2_v2',p)]:
        for marker in MARKERS:
            tokid=proc.piece_to_id(marker)
            require(tokid!=proc.unk_id() and proc.id_to_piece(tokid)==marker,f'{name}: marker invalid: {marker}')
    print('VERIFIED: P3/P2 models, 42K vocabulary, all markers and phrase-list hash.',flush=True)
    return h,p,m


def load_existing_pmids():
    ids=set()
    if OLDER_2026.exists():
        with OLDER_2026.open('r',encoding='utf-8-sig',newline='') as f:
            rd=csv.DictReader(f,delimiter='\t')
            require('pmid' in (rd.fieldnames or []),'Cannot check 2026 set overlap: pmid column missing')
            ids={str(r.get('pmid','')).strip() for r in rd if r.get('pmid')}
        print(f'Blacklisted {len(ids):,} PMIDs from examined 2026 sample.',flush=True)
    else:
        raise FileNotFoundError(f'Refusing independent label without old-PMID exclusion file: {OLDER_2026}')
    return ids


def node_text(el):
    if el is None:return ''
    return ' '.join(''.join(el.itertext()).split())

def parse_efetch(xml_bytes, diagnostics=False):
    """Extract PMID/title/abstract and dates from current NLM PubMed XML.

    NLM removed MedlineCitation/DateCreated in 2018.
    PubmedData/History/PubMedPubDate[@PubStatus="entrez"] = CRDT.
    PubmedData/History/PubMedPubDate[@PubStatus="pubmed"] = EDAT.
    """
    root=ET.fromstring(xml_bytes)
    if root.tag not in ('PubmedArticleSet','PubmedArticle'):
        raise RuntimeError(f'EFetch unexpected XML root <{root.tag}>: check NCBI response before proceeding')
    articles=[root] if root.tag=='PubmedArticle' else root.findall('./PubmedArticle')
    audit=collections.Counter()
    audit['pubmed_articles']=len(articles)
    out=[]
    for el in articles:
        pmid=node_text(el.find('./MedlineCitation/PMID'))
        article=el.find('./MedlineCitation/Article')
        if not pmid or article is None:
            audit['missing_pmid_or_article']+=1
            continue
        title=node_text(article.find('./ArticleTitle'))
        abstract=article.find('./Abstract')
        if abstract is None:
            audit['no_article_abstract']+=1
            continue
        portions=[]
        for section in abstract.findall('./AbstractText'):
            body=node_text(section)
            if not body: continue
            label=(section.attrib.get('Label') or '').strip()
            portions.append((label+'. ' if label else '')+body)
        if not portions:
            audit['empty_abstract']+=1
            continue
        audit['has_nonempty_abstract']+=1
        text=canonical(title+' '+ ' '.join(portions))
        if len(text.split())<40 or not title:
            audit['short_or_missing_title']+=1
            continue
        created_date=None
        entry_date=None
        for hist in el.findall('./PubmedData/History/PubMedPubDate'):
            status=hist.attrib.get('PubStatus','')
            if status not in ('entrez','pubmed'):continue
            y=node_text(hist.find('./Year'))
            mo=node_text(hist.find('./Month'))
            d=node_text(hist.find('./Day'))
            if y.isdigit() and mo.isdigit() and d.isdigit():
                value=f'{int(y):04d}-{int(mo):02d}-{int(d):02d}'
                if status=='entrez':created_date=value
                elif status=='pubmed':entry_date=value
        if created_date is None:audit['missing_crdt_history']+=1
        else:audit['with_crdt_history']+=1
        if entry_date is None:audit['missing_edat_history']+=1
        out.append({'pmid':pmid,'entry_date':entry_date,'created_date':created_date,
                    'title':title,'text_raw':text})
    audit['parsed_usable_abstracts']=len(out)
    return (out,dict(audit)) if diagnostics else out

class EUtils:
    def __init__(self):
        install([('requests','requests')])
        import requests
        self.s=requests.Session()
        self.s.headers.update({'User-Agent':'P3-IndependentTokenizerBenchmark/1.0 (research; contact via NCBI_EMAIL)'})
        self.last=0.0
        self.exc=(requests.exceptions.ConnectionError,requests.exceptions.Timeout)
    def get(self,endpoint,params):
        q=dict(params);q.setdefault('db','pubmed');q.setdefault('tool','P3TokenizerValidation')
        if NCBI_EMAIL:q['email']=NCBI_EMAIL
        if NCBI_API_KEY:q['api_key']=NCBI_API_KEY
        base=f'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{endpoint}'
        for attempt in range(7):
            delay=RATE_LIMIT_SECONDS-(time.monotonic()-self.last)
            if delay>0:time.sleep(delay)
            self.last=time.monotonic()
            try:
                r=self.s.get(base,params=q,timeout=90)
                if r.status_code in (429,500,502,503,504):
                    print('NCBI temporary response',r.status_code,'retry',attempt+1,flush=True)
                    time.sleep(min(30,2**attempt));continue
                r.raise_for_status()
                return r.content
            except self.exc as e:
                print('NCBI temporary network issue:',str(e)[:130],flush=True)
                time.sleep(min(30,2**attempt))
        raise RuntimeError('NCBI request failed after safe retries. Rerun collection to resume; no lock created.')


def esearch_json(client, query, retstart=0, retmax=0):
    payload=client.get('esearch.fcgi', {'term':query,'retmode':'json',
                                      'retstart':str(retstart),'retmax':str(retmax)})
    obj=json.loads(payload.decode('utf-8'))
    if 'esearchresult' not in obj or 'count' not in obj['esearchresult']:
        raise RuntimeError(f'Unexpected NCBI ESearch response for query: {query[:180]}')
    return obj['esearchresult']


def collect_day_pmids(client, day):
    """Exhaustive ESearch snapshot for one CRDT day, with UID-range partitions.

    PubMed ESearch permits only the first 10k IDs from a *single* query;
    increasing retstart past 10k is not a valid PubMed pagination strategy.
    Recursively partition large daily searches using inclusive [uid] ranges,
    then paginate each disjoint <=9000-ID leaf, checking count conservation.
    """
    q=f'({day}:{day}[{DATE_FIELD}]) AND hasabstract[filter]'
    daily_count=int(esearch_json(client,q)['count'])
    print('NCBI creation-date',day,'abstract matches',daily_count,flush=True)
    if daily_count==0:
        return [], 0, []

    ranges=[]
    if daily_count<=ESEARCH_LEAF_MAX:
        ranges.append((q,daily_count,None,None))
    else:
        # UID range partitions cover an explicitly checked superset of PMIDs.
        whole=f'({q}) AND ({UID_LOWER}:{UID_UPPER}[uid])'
        uid_count=int(esearch_json(client,whole)['count'])
        require(uid_count==daily_count,
                f'{day}: UID range unexpectedly covers {uid_count}/{daily_count} records. '
                'Do not omit records. Expand UID_UPPER after verifying NCBI range semantics.')
        pending=[(UID_LOWER,UID_UPPER,uid_count)]
        parts_used=0
        while pending:
            lo,hi,n=pending.pop()
            parts_used+=1
            require(parts_used<=MAX_PARTITIONS_PER_DAY,
                    f'{day}: too many UID partitions; stop rather than silently truncate')
            if n==0:continue
            if n<=ESEARCH_LEAF_MAX:
                leaf=f'({q}) AND ({lo}:{hi}[uid])'
                ranges.append((leaf,n,lo,hi))
                continue
            require(lo<hi,f'{day}: Cannot subdivide UID={lo} with {n} matches')
            mid=(lo+hi)//2
            left=f'({q}) AND ({lo}:{mid}[uid])'
            right=f'({q}) AND ({mid+1}:{hi}[uid])'
            nleft=int(esearch_json(client,left)['count'])
            nright=int(esearch_json(client,right)['count'])
            require(nleft+nright==n,
                    f'{day}: UID partition count mismatch ({nleft}+{nright} != {n}). '
                    'NCBI records may have changed; no lock created. Retry collector.')
            pending.append((mid+1,hi,nright))
            pending.append((lo,mid,nleft))

    ids=[]; audit=[]
    for subquery,expected,lo,hi in ranges:
        leaf=[]
        for start in range(0,expected,ESEARCH_PAGE):
            take=min(ESEARCH_PAGE,expected-start)
            require(start+take<=10000,'Internal error: PubMed ESearch 10K ID limit exceeded')
            resp=esearch_json(client,subquery,retstart=start,retmax=take)
            current=int(resp['count'])
            require(current==expected,
                    f'{day}: NCBI leaf count changed during paginated retrieval: {expected}->{current}. '
                    'No lock created. Retry after index stabilizes.')
            page=list(map(str,resp.get('idlist',[])))
            require(len(page)==take,
                    f'{day}: ESearch expected {take} IDs at offset {start}, got {len(page)}')
            require(all(t.isdecimal() and (lo is None or lo<=int(t)<=hi) for t in page),
                    f'{day}: ESearch returned a PMID outside its partition')
            leaf.extend(page)
        require(len(set(leaf))==expected,
                f'{day}: duplicate IDs or incomplete leaf paging')
        ids.extend(leaf)
        audit.append({'uid_min':lo,'uid_max':hi,'count':expected,'n_pages':(expected+ESEARCH_PAGE-1)//ESEARCH_PAGE})

    require(len(ids)==daily_count and len(set(ids))==daily_count,
            f'{day}: incomplete or duplicate PMID snapshot ({len(set(ids))} distinct of {daily_count})')
    fresh_count=int(esearch_json(client,q)['count'])
    require(fresh_count==daily_count,
            f'{day}: PubMed index count changed during ID snapshot {daily_count}->{fresh_count}. '
            'Do not lock mixed-time pages; rerun collection.')
    print(f'  Complete {day}: {len(ids):,} unique PMIDs across {len(ranges)} leaf partitions',flush=True)
    return ids, daily_count, audit


def source_fingerprint_check(rows):
    """Check exact normalized content against files accessible in Colab; not the full 38GB pretrain."""
    candidates={normalized_key(x['text_moses']) for x in rows}
    candidates_raw={normalized_key(x['text_raw']) for x in rows}
    seen=candidates|candidates_raw
    checked={'train_sample':0,'heldout':0,'prior_2026':0}
    matches=set()
    def sweep(fpath,label):
        if not fpath.exists():return False
        with fpath.open('r',encoding='utf-8',errors='replace') as f:
            for s in f:
                if not s.strip():continue
                checked[label]+=1
                hv=normalized_key(s)
                if hv in seen:matches.add(hv)
        return True
    if SOURCE.exists():
        require(sha(SOURCE)==EXPECTED_TRAIN_SHA,'Frozen training sample hash unexpectedly changed')
        sweep(SOURCE,'train_sample')
    else:
        raise FileNotFoundError(f'Training-sample overlap audit requires {SOURCE}')
    if OLDER_HELD.exists():sweep(OLDER_HELD,'heldout')
    else:raise FileNotFoundError(f'Older held-out file required for overlap audit: {OLDER_HELD}')
    with OLDER_2026.open('r',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            checked['prior_2026']+=1
            s=canonical((r.get('title_tok') or '')+' '+(r.get('abstract_tok') or ''))
            if normalized_key(s) in seen:matches.add(normalized_key(s))
    survivors=[x for x in rows if normalized_key(x['text_moses']) not in matches and normalized_key(x['text_raw']) not in matches]
    return survivors,{'files_scanned':checked,'exact_normalized_matches':len(rows)-len(survivors),
                      'limitations':'Exact normalized text only; non-identical duplicates and full unsampled 38GB training corpus not exhaustively checked.'}


def preprocess_moses(texts):
    install([('sacremoses','sacremoses')])
    from sacremoses import MosesTokenizer
    tokenizer=MosesTokenizer(lang='en')
    out=[]
    for s in texts:
        # The prior pipeline used Moses-style text; this is a parallel diagnostic,
        # not a guarantee of identical historical Moses preprocessing options.
        out.append(canonical(tokenizer.tokenize(s,return_str=True,escape=False)))
    return out


def collect():
    """Freeze a predeclared retrospective cohort, before computing any tokenizer scores.

    This is NOT a strict prospective after-P3-lock cohort: the dates are Oct 20-26.
    The new window is a protocol amendment made in response to the one-record
    availability failure of the original Oct 27-only collection, without
    consulting any results from the proposed dataset.
    """
    require(not LOCK.exists(),f'LOCK ALREADY EXISTS at {LOCK}. Never recollect or reselect after freezing. Set MODE=evaluate.')
    require((ENTRY_START,ENTRY_END,DATE_FIELD)==('2026/10/20','2026/10/26','crdt'),
            'Fixed v4 cohort changed. Make a separate version and document the amendment.')
    require(0<MIN_DOCS<=TARGET_DOCS<=MAX_FETCH_RECORDS,'Invalid sample thresholds')
    PREFIX.mkdir(parents=True,exist_ok=True)
    verify_models()
    old_pmids=load_existing_pmids()
    client=EUtils()
    print('COHORT: PubMed CREATED Oct 20-26, 2026. Retrospective; not strictly post-P3-lock.',flush=True)
    print('V4 FIX: PubMed XML CRDT = History/PubMedPubDate[@PubStatus=entrez] (DateCreated removed in 2018).',flush=True)
    print('PROTOCOL: fixed Oct20-26 CRDT window and same random PMID ordering as V3; no tokenizer scores used.',flush=True)
    print('HISTORY: v1 one record, v2 paging stop, v3 obsolete XML date. No prior tokenizer results seen.',flush=True)

    start=date(2026,10,20);stop=date(2026,10,26)
    days=[(start+timedelta(days=i)).strftime('%Y/%m/%d') for i in range((stop-start).days+1)]
    query=' AND '.join([f'({ENTRY_START}:{ENTRY_END}[{DATE_FIELD}])','hasabstract[filter]'])
    if not PROGRESS.exists() and (PREVIOUS_PREFIX/'collection_progress.json').exists():
        # Reuse the same frozen shuffled PMID *pool* from V3 but DO NOT reuse its
        # zero-eligibility result: V3 rejected every record by reading obsolete XML DateCreated.
        # Restart EFetch from offset zero, so no previously skipped PMID is lost.
        prior_path=PREVIOUS_PREFIX/'collection_progress.json'
        require(not (PREVIOUS_PREFIX/'frozen_manifest.json').exists(),
                'V3 is already frozen; do not migrate any scored or locked benchmark')
        require(not (PREVIOUS_PREFIX/'independent_results.json').exists(),
                'V3 results exist; do not migrate a scored cohort')
        prior=json.loads(prior_path.read_text(encoding='utf-8'))
        require(prior.get('version')=='P3_FIXED_RETROSPECTIVE_CRDT_PAGINATED_UID_v3',
                'Unexpected V3 source version')
        require(prior.get('query')==query,'Prior PMID snapshot uses a different query')
        require(prior.get('rows')==[],
                'V3 had eligible records. Do not change or migrate a partly selected set.')
        pool=prior['pmid_pool'];totals_prior=prior['daily_ncbi_counts']
        require(len(pool)==sum(totals_prior.values()) and len(set(pool))==len(pool),
                'V3 PMID pool is incomplete or contains duplicates')
        require(set(totals_prior)==set(days),'V3 daily cohort dates changed')
        migration={'from_version':prior['version'],
                   'prior_progress_sha256':sha(prior_path),
                   'previous_pmids_inspected':prior['next_offset'],
                   'reason':'V3 used obsolete MedlineCitation/DateCreated instead of PubMedPubDate PubStatus=entrez',
                   'old_eligible_count':0, 'restarted_efetch_offset':0}
        state={'version':VERSION,'query':query,'next_offset':0,
               'pmid_pool':pool,'rows':[],
               'daily_ncbi_counts':totals_prior,'partition_audit':prior['partition_audit'],
               'migration':migration,'updated_utc':datetime.now(timezone.utc).isoformat()}
        atomic_json(PROGRESS,state)
        print(f'REUSED verified V3 {len(pool):,}-PMID snapshot; restarting EFetch at offset 0 with corrected XML parser.',flush=True)
        print('Migration provenance:',migration,flush=True)
    if PROGRESS.exists():
        state=json.loads(PROGRESS.read_text(encoding='utf-8'))
        require(state.get('query')==query and state.get('version')==VERSION,
                'Existing progress belongs to another cohort/version')
        pmid_pool=state['pmid_pool'];rows=state['rows'];offset=state['next_offset']
        totals=state['daily_ncbi_counts'];partition_audit=state['partition_audit']
        migration=state.get('migration')
        print('Resuming snapshotted PMID pool at offset',offset,flush=True)
    else:
        # PubMed ESearch cannot retrieve beyond the first 10,000 IDs in one query.
        # We exhaustively split high-volume CRDT days by disjoint PMID [uid]
        # ranges, then use retstart paging ONLY within <=9000-ID leaf queries.
        day_pools=[];totals={};partition_audit={}
        for day in days:
            ids,n,parts=collect_day_pmids(client,day)
            totals[day]=n;partition_audit[day]=parts
            day_pools.extend(ids)
        require(len(day_pools)>=MIN_DOCS,
                f'Only {len(day_pools)} matching PMIDs over fixed window. No final lock made; do not silently change dates.')
        require(len(set(day_pools))==len(day_pools), 'Duplicate PMID in NCBI daily snapshots; abort to preserve cohort semantics')
        random.Random(RANDOM_SEED).shuffle(day_pools)
        pmid_pool=day_pools;rows=[];offset=0;migration=None
        atomic_json(PROGRESS,{'version':VERSION,'query':query,'next_offset':0,
                               'pmid_pool':pmid_pool,'rows':rows,'daily_ncbi_counts':totals,'partition_audit':partition_audit,'migration':migration,
                               'updated_utc':datetime.now(timezone.utc).isoformat()})
        print('Snapshotted',len(pmid_pool),'PMIDs before any evaluation.',flush=True)
    known_ids=set(x['pmid'] for x in rows)
    stop_at=min(len(pmid_pool),MAX_FETCH_RECORDS)
    lower='2026-10-20';upper='2026-10-26'
    while offset<stop_at and len(rows)<TARGET_DOCS:
        ids=pmid_pool[offset:offset+FETCH_BATCH]
        fetched,fetch_audit=parse_efetch(client.get('efetch.fcgi',{'id':','.join(ids),'retmode':'xml'}),diagnostics=True)
        idset=set(ids)
        eligible=[]
        rejected=collections.Counter()
        for r in fetched:
            if r['pmid'] not in idset:rejected['not_in_requested_ids']+=1;continue
            if r['pmid'] in old_pmids:rejected['previously_examined_pmid']+=1;continue
            if r['pmid'] in known_ids:rejected['already_added']+=1;continue
            if r['created_date'] is None:rejected['missing_crdt']+=1;continue
            if not (lower<=r['created_date']<=upper):rejected['crdt_outside_cohort']+=1;continue
            eligible.append(r);known_ids.add(r['pmid'])
        if offset==0:
            print('FIRST EFETCH XML DIAGNOSTICS:',fetch_audit, 'eligibility_rejections:',dict(rejected),flush=True)
            print('FIRST PARSED RECORDS:',
                  [(r['pmid'],r['created_date'],r['entry_date'],r['title'][:65]) for r in fetched[:3]],flush=True)
            require(fetch_audit['pubmed_articles']>0,'No PubmedArticle elements; check NCBI XML response')
            require(fetch_audit['parsed_usable_abstracts']>0,
                    'None of the first batch has a usable abstract; inspect NCBI EFetch XML before continuing')
            require(fetch_audit.get('with_crdt_history',0)>0,
                    'CRDT history missing from all fetched records; stop rather than silently reject')
            require(len(eligible)>0,
                    'First batch has zero eligible abstracts despite valid CRDT parsing; stop and inspect diagnostics')
        mos=preprocess_moses([r['text_raw'] for r in eligible])
        for r,normalized in zip(eligible,mos):
            if not normalized:continue
            r['text_moses']=normalized;rows.append(r)
            if len(rows)>=TARGET_DOCS:break
        offset+=len(ids)
        atomic_json(PROGRESS,{'version':VERSION,'query':query,'next_offset':offset,
                               'pmid_pool':pmid_pool,'rows':rows,'daily_ncbi_counts':totals,'partition_audit':partition_audit,'migration':migration,
                               'updated_utc':datetime.now(timezone.utc).isoformat()})
        print('Collected',len(rows),'eligible /',offset,'PMIDs inspected',flush=True)
    require(len(rows)>=MIN_DOCS,
            f'Only {len(rows)} eligible abstracts, below fixed minimum {MIN_DOCS}; no final lock created.')
    unique=[];keys=set()
    for row in rows:
        key=normalized_key(row['text_moses'])
        if key not in keys:unique.append(row);keys.add(key)
    rows,audit=source_fingerprint_check(unique)
    require(len(rows)>=MIN_DOCS,
            f'Only {len(rows)} after duplicate and accessible-corpus audits. No final lock created.')
    rows=rows[:TARGET_DOCS]
    for item in rows:
        item['sha256_raw']=hash_text(item['text_raw'])
        item['sha256_moses']=hash_text(item['text_moses'])
    tmp=NEW_DOCS.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        for item in rows:f.write(json.dumps(item,ensure_ascii=False,sort_keys=True)+'\n')
    os.replace(tmp,NEW_DOCS)
    verify_models()
    lock={'version':VERSION,'status':'FROZEN_NEVER_RETUNE','created_utc':datetime.now(timezone.utc).isoformat(),
          'protocol_change':'v1 Oct27 EDAT had one PMID; v2 stopped on 10K ESearch limit; v3 retrieved 32936 PMIDs but rejected all because XML DateCreated was removed in 2018; v4 reads CRDT from PubMedPubDate PubStatus=entrez. No earlier version produced tokenizer scores.',
          'classification':'RETROSPECTIVE_NEWLY_COLLECTED_AND_LOCKED_NOT_STRICT_POST_P3_LOCK',
          'query':query,'ncbi_create_start':ENTRY_START,'ncbi_create_end':ENTRY_END,
          'date_semantics':'PubMed MEDLINE citation DateCreated (CRDT), not EDAT or publication date',
          'daily_ncbi_counts_at_collection':totals,'ncbi_total_hits_at_collection':sum(totals.values()),
          'uid_partition_audit':partition_audit,'v3_snapshot_migration':migration,
          'snapshot_method':'Exhaustive creation-day ESearch; large day split by disjoint UID ranges, paginated leaf ID retrieval (each <=9000); reuse exact V3 snapshot when eligible',
          'records_examined':offset,'num_documents':len(rows),
          'words_raw':sum(len(x['text_raw'].split()) for x in rows),
          'words_moses':sum(len(x['text_moses'].split()) for x in rows),
          'data_sha256':sha(NEW_DOCS),'prior_2026_sha256':sha(OLDER_2026),
          'train_source_sha256':EXPECTED_TRAIN_SHA,
          'model_sha256':{'P3':sha(HY),'P2_v2':sha(P2)},
          'terms_sha256':EXPECTED_TERMS_SHA,'collection_script_sha256':get_script_sha(),
          'sample_pmids_sha256':hash_text('\n'.join(x['pmid'] for x in rows)),
          'overlap_audit':audit,'scoring_spec':{
              'models':['P3_42K','P2_v2_42K','BioGPT_published'],
              'formats':['raw_whitespace_collapsed','moses_style'],
              'token_count':'every emitted ID counted including standalone ▁; no added model special tokens',
              'fertility':'sum token counts / sum whitespace-separated words',
              'CI':'2000 paired document bootstrap resamples, relative percent token savings',
              'primary':'raw_whitespace_collapsed','secondary':'moses_style as legacy-corpus comparison'},
          'limitations':[
             'Retrospective 20-26 October window overlaps period of P3 final experimental work; do NOT call strictly post-lock.',
             'No tokenizer scores were viewed before freezing; selection is based on fixed creation dates and a seeded random PMID order. V3 XML date correction performed before scoring.',
             'Only exact normalized text overlap against accessible training sample and earlier evaluations was checked, NOT full 38GB corpus.',
             'NCBI records may be updated between PMID snapshot and EFetch; creation date is verified in PubMedPubDate PubStatus=entrez.',
             'Moses preprocessing approximates but does not perfectly replicate historical preprocessing.'
          ]}
    atomic_json(LOCK,lock)
    print('\nFROZEN DATASET:',NEW_DOCS,flush=True)
    print('PMIDs:',len(rows),'SHA256:',lock['data_sha256'],flush=True)
    print('Overlap audit:',audit,flush=True)
    print('LOCK:',LOCK,flush=True)
    print('COLLECTION LOCKED. Set P3_BENCHMARK_MODE=evaluate and rerun.',flush=True)


def grouped_unicode(s):
    if s.isascii():return 'A_ASCII'
    nonlatin=sum(unicodedata.category(c).startswith('L') and 'LATIN' not in unicodedata.name(c,'') for c in s)
    return 'B_nonASCII_no_nonLatin_letters' if nonlatin==0 else 'C_nonASCII_with_nonLatin_letters'


def evaluate():
    require(LOCK.is_file() and NEW_DOCS.is_file(),'No frozen dataset. Run MODE=collect first.')
    require(not RESULTS.exists(),
            f'Results already exist: {RESULTS}. DO NOT reevaluate/reselect the test to tune models.')
    lock=json.loads(LOCK.read_text(encoding='utf-8'))
    require(lock['version']==VERSION and lock['status']=='FROZEN_NEVER_RETUNE','Frozen manifest version/status mismatch')
    require(sha(NEW_DOCS)==lock['data_sha256'],'CRITICAL: Frozen data modified after lock')
    require(sha(OLDER_2026)==lock['prior_2026_sha256'],'Prior 2026 blacklist changed after collection')
    h,p,_=verify_models()
    require(sha(HY)==lock['model_sha256']['P3'] and sha(P2)==lock['model_sha256']['P2_v2'],
            'Frozen model changed after collection')
    install([('numpy','numpy'),('transformers','transformers'),('sacremoses','sacremoses')])
    import numpy as np
    from transformers import AutoTokenizer
    bio=AutoTokenizer.from_pretrained('microsoft/biogpt',use_fast=True)
    require('microsoft/biogpt' in str(bio.name_or_path), 'Unexpected BioGPT tokenizer source')
    rows=[json.loads(line) for line in NEW_DOCS.read_text(encoding='utf-8').splitlines() if line.strip()]
    require(len(rows)==lock['num_documents'],'Frozen data row count changed')
    require(hash_text('\n'.join(x['pmid'] for x in rows))==lock['sample_pmids_sha256'],
            'Frozen document IDs changed')
    models={'P3_42K':h,'P2_v2_42K':p,'BioGPT_published':bio}
    report={'version':VERSION,'frozen_manifest_sha256':sha(LOCK),'dataset_sha256':sha(NEW_DOCS),
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'model_sha256':lock['model_sha256'],'scoring_spec':lock['scoring_spec'],
            'ncbi_query':lock['query'],'sample_n':len(rows),'formats':{},
            'cautions':lock['limitations']}
    # Calculate all per-document outcomes once; CI uses paired resampling, NOT an unpaired score interval.
    counts_file_rows=[]
    rng=np.random.default_rng(RANDOM_SEED)
    for format_name,col in [('raw_whitespace_collapsed','text_raw'),('moses_style','text_moses')]:
        texts=[r[col] for r in rows]
        words=np.asarray([len(s.split()) for s in texts],dtype=np.int64)
        require(np.all(words>0),'Empty scored document')
        byte_counts=np.asarray([len(s.encode('utf-8')) for s in texts],dtype=np.int64)
        group=[grouped_unicode(s) for s in texts]
        tok={};unks={};lones={}
        for name,m in models.items():
            t=np.zeros(len(rows),dtype=np.int64)
            u=np.zeros(len(rows),dtype=np.int64)
            l=np.zeros(len(rows),dtype=np.int64)
            for i in range(0,len(rows),200):
                block=texts[i:i+200]
                if name=='BioGPT_published':
                    enc=m(block,add_special_tokens=False,return_attention_mask=False,truncation=False,padding=False)['input_ids']
                    unk_id=m.unk_token_id; lone_id=None
                else:
                    enc=m.encode(block,out_type=int);unk_id=m.unk_id();lone_id=m.piece_to_id('▁')
                for j,ids in enumerate(enc,start=i):
                    t[j]=len(ids);u[j]=ids.count(unk_id) if unk_id is not None else 0
                    if lone_id is not None:l[j]=ids.count(lone_id)
            tok[name]=t;unks[name]=u;lones[name]=l
            print(format_name,name,'fertility',round(float(t.sum()/words.sum()),6),
                  'tokens',int(t.sum()),'UNK',int(u.sum()),flush=True)
        dat={'n_documents':len(rows),'n_words':int(words.sum()),'n_utf8_bytes':int(byte_counts.sum()),
             'scores':{},'pairwise_vs_P3':{},'unicode_subgroups':{}}
        for name in models:
            t=tok[name]
            dat['scores'][name]={'tokens':int(t.sum()),'fertility':float(t.sum()/words.sum()),
                                 'utf8_bytes_per_token':float(byte_counts.sum()/t.sum()),
                                 'unknown_ids':int(unks[name].sum()),'standalone_space_ids':int(lones[name].sum())}
        for name in ['BioGPT_published','P2_v2_42K']:
            a=tok['P3_42K'];b=tok[name];diff=b-a
            # Vectorized resampling in bounded chunks for memory safety.
            draws=[]
            for _ in range(BOOTSTRAPS//100):
                indices=rng.integers(0,len(rows),size=(100,len(rows)))
                aa=a[indices].sum(axis=1);bb=b[indices].sum(axis=1)
                draws.extend(((1-aa/bb)*100).tolist())
            v=(1-a.sum()/b.sum())*100
            dat['pairwise_vs_P3'][name]={
                'gain_pct_P3_fewer_tokens':float(v),
                'tokens_saved_by_P3':int(diff.sum()),
                'bootstrap_95pct_CI_gain_pct':list(map(float,np.quantile(draws,[.025,.975]))),
                'documents_P3_better':int(np.count_nonzero(diff>0)),
                'documents_P3_worse':int(np.count_nonzero(diff<0)),
                'documents_equal':int(np.count_nonzero(diff==0))}
        for g in sorted(set(group)):
            idx=np.asarray([i for i,x in enumerate(group) if x==g])
            dat['unicode_subgroups'][g]={'n_docs':len(idx),'n_words':int(words[idx].sum()),
                                        'fertility':{name:float(tok[name][idx].sum()/words[idx].sum()) for name in models}}
        report['formats'][format_name]=dat
        for i,r in enumerate(rows):
            counts_file_rows.append({'format':format_name,'pmid':r['pmid'],'entry_date':r['entry_date'],'created_date':r['created_date'],
                                    'words':int(words[i]),'unicode_group':group[i],
                                    'P3_42K':int(tok['P3_42K'][i]),'P2_v2_42K':int(tok['P2_v2_42K'][i]),
                                    'BioGPT_published':int(tok['BioGPT_published'][i]),
                                    'P3_unknown':int(unks['P3_42K'][i]),'P2_unknown':int(unks['P2_v2_42K'][i]),
                                    'BioGPT_unknown':int(unks['BioGPT_published'][i])})
    tmp=COUNTS.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(counts_file_rows[0]));w.writeheader();w.writerows(counts_file_rows)
    os.replace(tmp,COUNTS)
    report['counts_csv_sha256']=sha(COUNTS)
    atomic_json(RESULTS,report)
    print('\n=== LOCKED PRIMARY NEW-PUBMED BENCHMARK ===',flush=True)
    for name,row in report['formats']['raw_whitespace_collapsed']['scores'].items():
        print(name,'fertility',f"{row['fertility']:.6f}",'tokens',row['tokens'],'UNK',row['unknown_ids'])
    for opponent,z in report['formats']['raw_whitespace_collapsed']['pairwise_vs_P3'].items():
        print('P3 vs',opponent,'gain %',round(z['gain_pct_P3_fewer_tokens'],4),
              '95% paired CI',z['bootstrap_95pct_CI_gain_pct'])
    print('SAVED:',RESULTS,COUNTS,flush=True)
    print('P3 NEW PUBMED INDEPENDENT EVALUATION COMPLETE',flush=True)

if __name__=='__main__':
    if MODE=='collect':collect()
    elif MODE=='evaluate':evaluate()
    else:raise ValueError("MODE must be 'collect' or 'evaluate'")
