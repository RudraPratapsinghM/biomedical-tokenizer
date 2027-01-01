# P2_v2 honest full benchmark — paste this entire file into ONE Google Colab cell.
# CPU (High-RAM preferred), no GPU required. Frozen corpus; no training performed.
# Full results cached per tokenizer, restart-safe. Never drops standalone ▁ tokens.
import os, sys, subprocess, importlib.util
for package, module in [('sentencepiece','sentencepiece'),('transformers','transformers'),('numpy','numpy')]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
import csv, json, re, time, hashlib, unicodedata
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import sentencepiece as spm
from transformers import AutoTokenizer
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

BASE = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
OUT = BASE/'FULL_TEST_RESULTS_v2_SAFE'
HELDOUT = BASE/'full_corpus_heldout.txt'
MESH = BASE/'mesh_full_descriptors.tsv'
FRESH = BASE/'pubmed_2026_eval_sample.tsv'
QUICK = False  # Set True for ~5,000-line smoke test FIRST; then False for full benchmark
QUICK_LINES = 5000
CHUNK = 512
BOOT = 1000
SEED = 1337
MARKERS = ['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MARK_RE = re.compile('|'.join(re.escape(s) for s in MARKERS))
SP_PATHS = {
    'P2_v2': BASE/'P2_v2_tokenizer'/'tokenizer.model',
    'old_P2': BASE/'P2_FINAL_tokenizer_with_wiki'/'tokenizer.model',
    'tok_0': BASE/'mixed_sample_models'/'tokenizer_0'/'tokenizer.model',
}
HF_REPOS = {
    'BioGPT':'microsoft/biogpt',
    'PubMedBERT':'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext',
    'SciBERT':'allenai/scibert_scivocab_uncased',
}
REQUIRED = ('P2_v2','BioGPT')
VERSION = 'P2_V2_HONEST_BENCH_2026_10_25_complete_v2'
OUT.mkdir(parents=True, exist_ok=True)
RUN_DIR=OUT/('quick' if QUICK else 'full'); RUN_DIR.mkdir(parents=True,exist_ok=True)

def fail(message): raise RuntimeError(message)
def stat_id(p):
    s=p.stat(); return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns}
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
for p in (HELDOUT,MESH,FRESH,SP_PATHS['P2_v2']):
    if not p.is_file():fail(f'Missing required file: {p}\nUpload it before running; refusing partial benchmark.')
print('INPUTS:')
for p in (HELDOUT,MESH,FRESH,SP_PATHS['P2_v2']):print(' ',p, f'({p.stat().st_size/1e6:.1f} MB)')

# Read all held-out docs as fixed text; never read the training sample here.
def canonical(text):return ' '.join(MARK_RE.sub(' ',text).split())
raw=[]
with open(HELDOUT,'r',encoding='utf-8') as f:
    for line in f:
        if line.strip():raw.append(line.rstrip('\r\n'))
        if QUICK and len(raw)>=QUICK_LINES:break
clean=[canonical(x) for x in raw]
if not clean or any(not x for x in clean):fail('Held-out text empty or marker-only after cleaning.')
words=np.asarray([len(x.split()) for x in clean],dtype=np.int64)
raw_words=np.asarray([len(x.split()) for x in raw],dtype=np.int64)
utf8=np.asarray([len(x.encode('utf-8')) for x in clean],dtype=np.int64)
print(f'HELD-OUT {len(clean):,} docs; {words.sum():,} marker-stripped whitespace words.')
with open(FRESH,'r',encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f,delimiter='\t')
    if not {'title_tok','abstract_tok'}.issubset(rd.fieldnames or []):fail(f'2026 TSV headers incorrect: {rd.fieldnames}')
    fresh=[canonical(f"{(row.get('title_tok') or '').strip()} {(row.get('abstract_tok') or '').strip()}") for row in rd]
fresh=[x for x in fresh if x]
if not fresh:fail('2026 TSV has no usable documents.')
with open(MESH,'r',encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f,delimiter='\t')
    if not {'original_term','deinverted_variant'}.intersection(rd.fieldnames or []):fail(f'MeSH headers incorrect: {rd.fieldnames}')
    mesh=[(row.get('deinverted_variant') or row.get('original_term') or '').strip() for row in rd]
mesh=[x for x in mesh if x]
if not mesh:fail('MeSH list empty.')
print(f'2026: {len(fresh):,} docs; MeSH: {len(mesh):,} terms.', flush=True)
print('>>> INPUT PREPARATION FINISHED. NEXT: LOAD TOKENIZERS AND COUNT TOKENS.', flush=True)
if not QUICK and len(clean)<100000:fail('Full held-out corpus unexpectedly small: check source file.')

# Cache keyed by benchmark version and source/model file fingerprints.
source_signature={'version':VERSION,'quick':QUICK,'heldout':stat_id(HELDOUT),'mesh':stat_id(MESH),'fresh':stat_id(FRESH),'num_docs':len(clean)}
model_cache_dir=RUN_DIR/'cached_counts';model_cache_dir.mkdir(exist_ok=True)

class Tokenizer:
    def __init__(self,name):
        self.name=name
        if name in SP_PATHS:
            self.kind='sentencepiece'; self.path=SP_PATHS[name]
            if not self.path.is_file():fail(f'Missing local model {name}: {self.path}')
            self.sp=spm.SentencePieceProcessor(model_file=str(self.path))
            self.unknown=self.sp.unk_id()
            self.identity=stat_id(self.path)
            self.vocab=self.sp.get_piece_size()
            self.marker_ids={m:self.sp.piece_to_id(m) for m in MARKERS}
            if name=='P2_v2':
                if self.vocab!=42000:fail(f'P2_v2 vocabulary should be 42000, got {self.vocab}')
                if len(set(self.marker_ids.values()))!=8 or any(i==self.unknown for i in self.marker_ids.values()):fail('P2_v2 control marker IDs incorrect')
                print('P2_v2 control markers verified:',self.marker_ids)
        else:
            self.kind='hf'; self.repo=HF_REPOS[name]
            self.hf=AutoTokenizer.from_pretrained(self.repo, use_fast=True)
            self.unknown=self.hf.unk_token_id
            self.vocab=len(self.hf)
            self.identity={'repo':self.repo,'class':type(self.hf).__name__,'vocab':self.vocab}
    def batch(self,strings):
        if self.kind=='sentencepiece':
            return self.sp.encode(strings,out_type=int)
        # No special tokens or padding: fair count of actual text pieces only.
        return self.hf(strings,add_special_tokens=False,padding=False,truncation=False,return_attention_mask=False)['input_ids']
    def decode(self,ids):
        if self.kind=='sentencepiece':return self.sp.decode(ids)
        return self.hf.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def alone(self,ids):
        if self.kind!='sentencepiece':return 0
        loneid=self.sp.piece_to_id('▁')
        return sum(i==loneid for i in ids)

def counts_for(tk,lines,verbose=False):
    n=len(lines);cnt=np.empty(n,dtype=np.int64);unks=np.empty(n,dtype=np.int64);lones=np.empty(n,dtype=np.int64)
    start=time.time()
    for s in range(0,n,CHUNK):
        batch=tk.batch(lines[s:s+CHUNK])
        for j,ids in enumerate(batch):
            cnt[s+j]=len(ids)
            unks[s+j]=sum(i==tk.unknown for i in ids) if tk.unknown is not None else 0
            lones[s+j]=tk.alone(ids)
        if verbose and (s//CHUNK)%20==0:
            print(f'    {tk.name}: {min(s+CHUNK,n):,}/{n:,} ({(time.time()-start)/60:.1f} min)',flush=True)
    return cnt,unks,lones

def fingerprint(payload):return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

def evaluate_model(name):
    tk=Tokenizer(name)
    sig=fingerprint({'src':source_signature,'model':tk.identity})
    fn=model_cache_dir/f'{name}.npz'; meta=model_cache_dir/f'{name}.json'
    cached=False
    if fn.exists() and meta.exists():
        try:
            if json.loads(meta.read_text())['fingerprint']==sig:
                z=np.load(fn)
                required=('held','unknown','lone','fresh','fresh_unknown','mesh','mesh_lower','raw_legacy')
                arrays={k:z[k] for k in required}
                if len(arrays['held'])==len(clean) and len(arrays['fresh'])==len(fresh) and len(arrays['mesh'])==len(mesh):cached=True
        except Exception as e:print('  Cache invalid:',e)
    if cached:
        print(f'  {name}: using verified cached counts')
    else:
        print(f'  {name}: computing held-out, 2026 and MeSH; saving checkpoint per model',flush=True)
        held,unknown,lone=counts_for(tk,clean,True)
        f,fu,_=counts_for(tk,fresh)
        m,_,_=counts_for(tk,mesh)
        ml,_,_=counts_for(tk,[t.lower() for t in mesh])
        # Legacy counts are diagnostic only; not used for rankings.
        legacy,_,legacy_lone=counts_for(tk,raw)
        raw_legacy=legacy-legacy_lone if tk.kind=='sentencepiece' else legacy
        arrays=dict(held=held,unknown=unknown,lone=lone,fresh=f,fresh_unknown=fu,mesh=m,mesh_lower=ml,raw_legacy=raw_legacy)
        tmp=fn.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**arrays)
        os.replace(tmp,fn)
        meta.write_text(json.dumps({'fingerprint':sig,'model_identity':tk.identity,'source_signature':source_signature},indent=2))
    return tk,arrays

print('>>> BEGINNING FULL TOKENIZER EVALUATION', flush=True)
order=['P2_v2','BioGPT','tok_0','old_P2','PubMedBERT','SciBERT']
models={}; arrays={}
for name in order:
    if name in SP_PATHS and not SP_PATHS[name].is_file():
        if name in REQUIRED:fail(f'Missing required tokenizer: {name}')
        print(f'OPTIONAL MODEL MISSING: {name}; will explicitly report omission')
        continue
    try:
        tk,r=evaluate_model(name)
        models[name]=tk;arrays[name]=r
    except Exception as e:
        if name in REQUIRED:raise
        print(f'OPTIONAL MODEL FAILED: {name}: {type(e).__name__}: {e}')

for req in REQUIRED:
    if req not in arrays:fail(f'Required benchmark tokenizer absent: {req}')

def ratio(a,b):return float(np.sum(a)/np.sum(b))
def comparison(a,b,den,seed=SEED,boot=BOOT):
    assert len(a)==len(b)==len(den)
    v=ratio(a,den);baseline=ratio(b,den)
    rng=np.random.default_rng(seed);n=len(den);draws=np.empty(boot)
    # paired doc bootstrap of difference in tokens per whitespace word
    for i in range(boot):
        sample=rng.integers(0,n,size=n)
        draws[i]=(a[sample].sum()-b[sample].sum())/den[sample].sum()
    return {'a':v,'b':baseline,'relative_pct':(v/baseline-1)*100,
            'difference':v-baseline,'difference_ci95':[float(x) for x in np.quantile(draws,[.025,.975])],
            'bootstrap_replicates':boot}

report={'version':VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
        'settings':source_signature,'tokenizers':{},'comparisons':{},'caveats':[
         'P2_v2 wrapper marker handling is separately self-tested; benchmark removes markers from all models.',
         'Fertility uses every text token ID, excluding no standalone-space token.',
         'Exact raw-text round-trip may fail under SentencePiece Unicode/whitespace normalization.',
         'Tokenizer scores do not establish downstream language-model performance.' ]}
for name, r in arrays.items():
    report['tokenizers'][name]={
        'heldout_fertility':ratio(r['held'],words),'heldout_total_tokens':int(r['held'].sum()),
        'heldout_unknown_tokens':int(r['unknown'].sum()),'heldout_lone_space_tokens':int(r['lone'].sum()),
        'heldout_bytes_per_token':float(utf8.sum()/r['held'].sum()),
        'fresh_2026_fertility':ratio(r['fresh'],np.array([len(x.split()) for x in fresh])),
        'fresh_2026_unknown_tokens':int(r['fresh_unknown'].sum()),
        'mesh_avg_pieces':float(r['mesh'].mean()),'mesh_lowercase_avg_pieces':float(r['mesh_lower'].mean()),
        'legacy_fertility_diagnostic_only':ratio(r['raw_legacy'],raw_words)}
    report['comparisons'][f'P2_v2_vs_{name}']={
        'heldout':comparison(arrays['P2_v2']['held'],r['held'],words),
        'fresh_2026':comparison(arrays['P2_v2']['fresh'],r['fresh'],np.array([len(x.split()) for x in fresh])),
        'mesh_original':comparison(arrays['P2_v2']['mesh'],r['mesh'],np.ones(len(mesh),dtype=np.int64)),
        'mesh_lowercase':comparison(arrays['P2_v2']['mesh_lower'],r['mesh_lower'],np.ones(len(mesh),dtype=np.int64))}

# Round trip: evaluate sample on actual P2_v2 tokenizer, report mismatches not just pass/fail.
sp=models['P2_v2']; samples=clean[:min(20000,len(clean))]; rt={'exact':0,'nfkc_equivalent':0,'other':0,'examples':[]}
for text in samples:
    decoded=sp.decode(sp.batch([text])[0])
    if decoded==text:rt['exact']+=1
    elif decoded==' '.join(unicodedata.normalize('NFKC',text).split()):rt['nfkc_equivalent']+=1
    else:
        rt['other']+=1
        if len(rt['examples'])<15:rt['examples'].append({'original':text[:300],'decoded':decoded[:300]})
rt['sample_size']=len(samples);rt['exact_pct']=100*rt['exact']/len(samples)
report['roundtrip_P2_v2']=rt

print('\nFINAL HONEST SCOREBOARD (lower fertility is better)')
print(f"{'Tokenizer':16} {'PubMed':>9} {'MeSH':>9} {'MeSH lc':>9} {'2026':>9} {'UNK':>9} {'lone ▁':>9}")
for name,r in report['tokenizers'].items():
    print(f"{name:16} {r['heldout_fertility']:9.4f} {r['mesh_avg_pieces']:9.3f} {r['mesh_lowercase_avg_pieces']:9.3f} {r['fresh_2026_fertility']:9.4f} {r['heldout_unknown_tokens']:9,d} {r['heldout_lone_space_tokens']:9,d}")
for name in report['tokenizers']:
    if name=='P2_v2':continue
    c=report['comparisons'][f'P2_v2_vs_{name}']
    print(f"P2_v2 vs {name}: PubMed {c['heldout']['relative_pct']:+.3f}% CI {c['heldout']['difference_ci95']} | MeSH {c['mesh_original']['relative_pct']:+.3f}% | 2026 {c['fresh_2026']['relative_pct']:+.3f}%")
print('P2_v2 roundtrip:',rt['exact_pct'],'% exact;',rt['nfkc_equivalent'],'NFKC-equivalent;',rt['other'],'other differences')

file=RUN_DIR/'P2_v2_full_benchmark_summary.json'
file.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
csvpath=RUN_DIR/'P2_v2_scoreboard.csv'
with csvpath.open('w',newline='',encoding='utf-8') as f:
    writer=csv.writer(f);writer.writerow(['tokenizer','pubmed_fertility','mesh','mesh_lowercase','fresh2026_fertility','unknown','lone_space'])
    for name,r in report['tokenizers'].items():writer.writerow([name,r['heldout_fertility'],r['mesh_avg_pieces'],r['mesh_lowercase_avg_pieces'],r['fresh_2026_fertility'],r['heldout_unknown_tokens'],r['heldout_lone_space_tokens']])
print('\nSAVED:',file,'\nSAVED:',csvpath)
print('BENCHMARK COMPLETED. Report missing optional models as omissions, not silently.', flush=True)
