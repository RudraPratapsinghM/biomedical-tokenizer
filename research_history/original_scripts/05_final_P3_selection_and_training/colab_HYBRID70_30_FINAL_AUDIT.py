"""HYBRID70_30 final targeted audit (exploratory, no retraining).
Colab: upload and %run /content/colab_HYBRID70_30_FINAL_AUDIT.py
Reads existing full-benchmark checkpoints when provenance matches. Does NOT change any model.
"""
import sys,subprocess,importlib.util
for package in ('sentencepiece','numpy','transformers','sacremoses'):
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
import os,re,csv,json,hashlib,random,collections,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import sentencepiece as spm
from transformers import AutoTokenizer
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError: pass
ROOT=Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
HY=ROOT/'HYBRID70_30_FULL/tokenizer.model'
P2=ROOT/'P2_v2_tokenizer/tokenizer.model'
FRESH=ROOT/'pubmed_2026_eval_sample.tsv'
HELD=ROOT/'full_corpus_heldout.txt'
BENCH=ROOT/'HYBRID70_30_FULL/EXPLORATORY_FULL_BENCHMARK'
OUT=ROOT/'HYBRID70_30_FULL/TARGETED_AUDIT'
MANIFEST=ROOT/'HYBRID70_30_FULL/build_manifest.json'
TERMS=ROOT/'HYBRID70_30_FULL/approved_100_terms.txt'
OUT.mkdir(parents=True,exist_ok=True)
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MARK_RE=re.compile('|'.join(map(re.escape,MARKERS)))
SYMBOLS=['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']
BATCH=256
for p in [HY,P2,FRESH,HELD,MANIFEST,TERMS]:
    if not p.is_file():raise FileNotFoundError(p)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def clean(t):return ' '.join(MARK_RE.sub(' ',t).split())
def save_json(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');os.replace(tmp,p)
manifest=json.loads(MANIFEST.read_text())
assert manifest['model_sha256']==sha(HY),'Hybrid model SHA mismatch'
terms=[x.strip() for x in TERMS.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
assert len(terms)==100 and hashlib.sha256('\n'.join(terms).encode()).hexdigest()==manifest['terms_sha256']
sp_h=spm.SentencePieceProcessor(model_file=str(HY));sp_p=spm.SentencePieceProcessor(model_file=str(P2))
assert sp_h.get_piece_size()==sp_p.get_piece_size()==42000
print('Validated model hashes, exact 100 phrases, and 42K vocabularies.',flush=True)
print('Loading BioGPT (sacremoses installed automatically if necessary)...',flush=True)
bio=AutoTokenizer.from_pretrained('microsoft/biogpt',use_fast=True)
models={'HYBRID70_30':sp_h,'P2_v2':sp_p,'BioGPT':bio}
# 2026 source is not pristine: prior evaluation examined it during development.
with FRESH.open('r',encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f,delimiter='\t')
    if not {'title_tok','abstract_tok'}.issubset(reader.fieldnames or []):
        raise RuntimeError('Unexpected fresh 2026 TSV columns')
    fresh=[clean((r.get('title_tok') or '')+' '+(r.get('abstract_tok') or '')) for r in reader]
fresh=[s for s in fresh if s]
assert fresh and all(len(s.split())>0 for s in fresh)
fresh_words=np.array([len(s.split()) for s in fresh],dtype=np.int64)
print(f'2026 evaluation: {len(fresh):,} docs, {int(fresh_words.sum()):,} whitespace words.',flush=True)

def encode_batch(name,part):
    m=models[name]
    if name=='BioGPT':
        return m(part,add_special_tokens=False,truncation=False,padding=False,return_attention_mask=False)['input_ids']
    return m.encode(part,out_type=int)

def count_set(name,items,verbose=False):
    tokens=np.empty(len(items),dtype=np.int64);unk=np.zeros(len(items),dtype=np.int64)
    m=models[name];ui=(m.unk_token_id if name=='BioGPT' else m.unk_id())
    for start in range(0,len(items),BATCH):
        for j,ids in enumerate(encode_batch(name,items[start:start+BATCH])):
            tokens[start+j]=len(ids)
            if ui is not None:unk[start+j]=ids.count(ui)
        if verbose and (start==0 or start//BATCH%25==0):print(f'  {name}: {min(start+BATCH,len(items)):,}/{len(items):,}',flush=True)
    return tokens,unk
fresh_counts={}
for name in models:
    print('Counting fresh 2026:',name,flush=True)
    vals,unk=count_set(name,fresh,True)
    fresh_counts[name]=(vals,unk)

# The existing full score's per-document arrays are useful for attribution without another 8-minute BioGPT run.
# Do not silently trust stale or mismatched caches: check the same exact signatures as full comparison script.
source_sig={'held_size':HELD.stat().st_size,'held_mtime':HELD.stat().st_mtime_ns,
            'mesh_size':(ROOT/'mesh_full_descriptors.tsv').stat().st_size,
            'mesh_mtime':(ROOT/'mesh_full_descriptors.tsv').stat().st_mtime_ns,
            'docs':200621,'mesh_count':27455,'quick':False,
            'eval_cleaning':'marker removal + whitespace collapse v1'}
counts={};cache_ok=True
for name in models:
    ident={'HYBRID70_30':sha(HY),'P2_v2':sha(P2),'BioGPT':'microsoft/biogpt:AutoTokenizer(use_fast=True)'}[name]
    signature=hashlib.sha256(json.dumps([source_sig,ident],sort_keys=True).encode()).hexdigest()
    meta=BENCH/(name+'_counts.json');npz=BENCH/(name+'_counts.npz')
    if not meta.is_file() or not npz.is_file() or json.loads(meta.read_text()).get('signature')!=signature:
        cache_ok=False;print('No matching full checkpoint for',name,flush=True);break
    with np.load(npz) as z: vals=z['docs_tokens'].copy()
    if len(vals)!=200621:cache_ok=False;break
    counts[name]=vals

# Read held-out just once; deterministic Unicode grouping mirrors the Step3A grouping.
# Unicode scripts: treat letters from outside Latin as non-Latin. One document may mix scripts.
NON_LATIN_RE=re.compile(r'')
def nonlatin_letter(c):
    if not unicodedata.category(c).startswith('L'):return False
    return 'LATIN' not in unicodedata.name(c,'')
import unicodedata

def unicode_group(s):
    if s.isascii():return 'A_ASCII_only'
    n=sum(nonlatin_letter(ch) for ch in s)
    if n==0:return 'B_nonASCII_no_nonLatin_letters'
    # Match Step 3A grouping as closely as possible; substantial if >25% of alphabetic letters.
    letters=sum(unicodedata.category(c).startswith('L') for c in s)
    if letters and n/letters>=0.25:return 'D_substantial_nonLatin_script'
    return 'C_nonASCII_with_some_nonLatin_letters'

group_tokens={name:collections.defaultdict(int) for name in models}
group_words=collections.Counter();group_docs=collections.Counter()
worst=[];best=[];regression=collections.Counter();total_docs=0;total_words=0
if cache_ok:
    print('Using provenance-verified full benchmark checkpoints for Unicode audit.',flush=True)
    with HELD.open('r',encoding='utf-8',errors='replace') as f:
        for raw in f:
            if not raw.strip():continue
            s=clean(raw)
            if not s:continue
            idx=total_docs;total_docs+=1;w=len(s.split());total_words+=w
            g=unicode_group(s);group_words[g]+=w;group_docs[g]+=1
            for name in models:group_tokens[name][g]+=int(counts[name][idx])
            delta=int(counts['HYBRID70_30'][idx]-counts['P2_v2'][idx])
            if delta>0:regression[g]+=1
            entry=(delta,idx,s[:220])
            if len(worst)<20:
                import heapq
                heapq.heappush(worst,entry)
            elif delta>worst[0][0]:heapq.heapreplace(worst,entry)
            be=(-delta,idx,s[:220])
            if len(best)<20:heapq.heappush(best,be)
            elif -delta>best[0][0]:heapq.heapreplace(best,be)
    assert total_docs==200621, 'Held-out text size differs from cached arrays'
else:
    print('Full checkpoints unavailable/mismatched: skip document-level Unicode attribution safely.',flush=True)

# Literal scientific snippets. These are DIAGNOSTICS, not representative fertility estimates.
SNIPPETS=[
 'The difference was statistically significant (p < 0.05; 95% CI, 1.2–3.4).',
 'Serum glucose ≥ 7.0 mmol/L; sodium ≤ 135 mmol/L; temperature 37 °C.',
 'The dose was 5 μg/mL, and the concentration was 10 μM.',
 'NF-κB, TNF-α, IL-6 and H2O2 were quantified by RT-PCR.',
 'Patients received 20 mg/kg/day (n = 250; 47.5% female).',
 'Fold-change (log2) = −1.25 ± 0.34; adjusted P-value < 0.01.',
 'We observed 5 × 10⁻³ mol/L and β-amyloid accumulation.',
 'Русский текст: Привет мир; Türkçe sonuçları: ölçüm değerlendirildi.',
 'No adverse events occurred in patients with severe COVID-19.',
 'Liquid chromatography-tandem mass spectrometry measured metabolites.',
]
snippet_rows=[]
for s in SNIPPETS:
    row={'text':s}
    for name in models:row[name]=len(encode_batch(name,[s])[0])
    snippet_rows.append(row)

# Exact encode/decode tests over 10k full held-out documents + all fresh docs,
# with deterministic reservoir selection to avoid selecting only early records.
rng=random.Random(20261026);reservoir=[];seen=0
with HELD.open('r',encoding='utf-8',errors='replace') as f:
    for raw in f:
        if not raw.strip():continue
        s=clean(raw)
        if not s:continue
        seen+=1
        if len(reservoir)<10000:reservoir.append(s)
        else:
            j=rng.randrange(seen)
            if j<len(reservoir):reservoir[j]=s
assert seen==200621
roundtrips={}
for name in ['HYBRID70_30','P2_v2']:
    proc=models[name];fail=0;examples=[];unk=0
    for s in reservoir+fresh:
        ids=proc.encode(s,out_type=int)
        unk+=ids.count(proc.unk_id())
        if proc.decode(ids)!=s:
            fail+=1
            if len(examples)<5:examples.append({'text':s[:200],'decoded':proc.decode(ids)[:200]})
    roundtrips[name]={'tested':len(reservoir)+len(fresh),'mismatches':fail,'unknown_count':unk,'mismatch_examples':examples}
    print(name,'round trips:',len(reservoir)+len(fresh),'mismatches:',fail,'unknown:',unk,flush=True)

symbols={}
for name in ['HYBRID70_30','P2_v2']:
    p=models[name]
    symbols[name]={s:bool(p.piece_to_id('▁'+s)!=p.unk_id()) for s in SYMBOLS}
missing=[s for s in SYMBOLS if symbols['P2_v2'][s] and not symbols['HYBRID70_30'][s]]
print('Monitored space-symbol pieces missing in HYBRID:',repr(missing))

report={'status':'complete','type':'EXPLORATORY development-informed audit, NOT independent validation',
 'created_utc':datetime.now(timezone.utc).isoformat(),
 'model_sha256':{'HYBRID70_30':sha(HY),'P2_v2':sha(P2)},
 'terms_sha256':manifest['terms_sha256'],
 'fresh_2026':{'path':str(FRESH),'sha256':sha(FRESH),'documents':len(fresh),'words':int(fresh_words.sum()),'models':{}},
 'cached_full_benchmark_validated':cache_ok,
 'unicode_groups':{},'doc_level_regressions':{},'monitored_symbols':symbols,
 'missing_hybrid_symbols':missing,'snippet_token_counts':snippet_rows,'round_trip':roundtrips,
 'cautions':['2026 sample has been examined before; not a pristine test',
             'Model-selected multiword user-defined symbols may affect decode behaviour at word boundaries',
             'Group D classification is heuristic and may differ from the prior Step3A grouping']}
for name,(tok,unk) in fresh_counts.items():
    report['fresh_2026']['models'][name]={
        'fertility':float(tok.sum()/fresh_words.sum()),'total_tokens':int(tok.sum()),
        'unknown_tokens':int(unk.sum())}
for rival in ['P2_v2','BioGPT']:
    h=fresh_counts['HYBRID70_30'][0];r=fresh_counts[rival][0]
    report['fresh_2026']['vs_'+rival]={'gain_pct':float((1-h.sum()/r.sum())*100),
                                        'net_tokens_saved':int(r.sum()-h.sum())}
if cache_ok:
    for g in sorted(group_words):
        w=group_words[g]
        report['unicode_groups'][g]={'documents':group_docs[g],'words':w,
                                    'fertility':{name:group_tokens[name][g]/w for name in models},
                                    'hybrid_worse_than_p2_docs':regression[g]}
    report['doc_level_regressions']={'hybrid_worst_20_vs_P2':[
        {'extra_tokens':d,'doc_index':i,'preview':s} for d,i,s in sorted(worst,reverse=True)],
        'hybrid_best_20_vs_P2':[
        {'tokens_saved':d,'doc_index':i,'preview':s} for d,i,s in sorted(best,reverse=True)]}
path=OUT/'targeted_audit_report.json';save_json(path,report)
print('\n=== FRESH 2026 SCOREBOARD (lower is better) ===')
for name,z in report['fresh_2026']['models'].items():
    print(f"{name:13} fertility {z['fertility']:.6f} tokens {z['total_tokens']:,} unknown {z['unknown_tokens']:,}")
print('VS P2_v2:',report['fresh_2026']['vs_P2_v2'])
print('VS BioGPT:',report['fresh_2026']['vs_BioGPT'])
print('\n=== DISJOINT UNICODE GROUPS (heuristic) ===')
for g,z in report['unicode_groups'].items():
    print(g,'docs',z['documents'],'HYBRID',round(z['fertility']['HYBRID70_30'],6),
          'P2',round(z['fertility']['P2_v2'],6),'BioGPT',round(z['fertility']['BioGPT'],6))
print('\n=== SCIENTIFIC SNIPPETS: Hybrid / P2 / BioGPT ===')
for x in snippet_rows:print(x['HYBRID70_30'],x['P2_v2'],x['BioGPT'],repr(x['text']))
print('\nSAVED:',path)
print('HYBRID70_30 TARGETED AUDIT COMPLETE',flush=True)
