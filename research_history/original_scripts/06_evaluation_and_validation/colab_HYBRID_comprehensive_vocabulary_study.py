"""HYBRID70_30 rigorous exploratory evaluation + controlled vocabulary scaling.
Colab High-RAM CPU: upload and %run /content/colab_HYBRID_comprehensive_vocabulary_study.py
Never changes corpus, old models or phrase lists. Main sizes: 48k and 64k;
set INCLUDE_96K=True for an additional 2 full training jobs.
All evaluation datasets used previously: exploratory, NOT independent confirmation.
"""
import os,sys,re,csv,json,time,hashlib,shutil,subprocess,importlib.util,unicodedata,random
from pathlib import Path
from datetime import datetime,timezone
for name in ('sentencepiece','numpy','transformers','sacremoses'):
    if importlib.util.find_spec(name) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',name])
import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
from transformers import AutoTokenizer
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError: pass

ROOT=Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
SOURCE=ROOT/'corpus_train_sample_mixed_with_wiki.txt'
HY42=ROOT/'HYBRID70_30_FULL/tokenizer.model'
P242=ROOT/'P2_v2_tokenizer/tokenizer.model'
TERMS=ROOT/'HYBRID70_30_FULL/approved_100_terms.txt'
HYMAN=ROOT/'HYBRID70_30_FULL/build_manifest.json'
HELD=ROOT/'full_corpus_heldout.txt'
FRESH=ROOT/'pubmed_2026_eval_sample.tsv'
MESH=ROOT/'mesh_full_descriptors.tsv'
OUT=ROOT/'HYBRID_VOCAB_SIZE_STUDY'
LOCAL=Path('/content/hybrid_vocab_study_work')
EXPECTED_SOURCE='e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
EXPECTED_CLEAN='dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
EXPECTED_TERMS='788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MARK_RE=re.compile('|'.join(map(re.escape,MARKERS)))
ANCHOR='▁'
# Four full-corpus training jobs by default. Set to True for six.
INCLUDE_96K=False
VOCAB_SIZES=[48000,64000]+([96000] if INCLUDE_96K else [])
# Stratified deterministic exploration from the ALREADY-EXAMINED held-out data.
# 2026 also already used in model-selection decisions; neither is independent.
DEV_DOCS=200621
BATCH=256
BOOTSTRAPS=500
SEED=20261026
# Training threads: can reduce on Colab if memory constrained.
THREADS=min(os.cpu_count() or 4,16)
OUT.mkdir(parents=True,exist_ok=True);LOCAL.mkdir(parents=True,exist_ok=True)
for p in [SOURCE,HY42,P242,TERMS,HYMAN,HELD,FRESH,MESH]:
    if not p.is_file():raise FileNotFoundError(f'Required input missing: {p}')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def atomic_json(p,v):
    p=Path(p);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8');os.replace(tmp,p)
def clean(t):return ' '.join(MARK_RE.sub(' ',t).split())
def nwords(t):return len(t.split())

terms=[x.strip() for x in TERMS.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
terms_sha=hashlib.sha256('\n'.join(terms).encode()).hexdigest()
assert len(terms)==100 and len(set(terms))==100 and terms_sha==EXPECTED_TERMS
approved_symbols=['▁'+x.replace(' ','▁') for x in terms]
hyman=json.loads(HYMAN.read_text())
assert hyman['terms_sha256']==terms_sha and hyman['model_sha256']==sha(HY42)
assert hyman['source_sha256']==EXPECTED_SOURCE and hyman['marker_free_sha256']==EXPECTED_CLEAN
p2proto=pb.ModelProto();p2proto.ParseFromString(P242.read_bytes());ts=p2proto.trainer_spec
assert ts.model_type==1 and ts.vocab_size==42000 and ts.byte_fallback
assert abs(ts.character_coverage-.9995)<1e-5 and ts.seed_sentencepiece_size==1000000
assert abs(ts.shrinking_factor-.75)<1e-5
assert not ts.user_defined_symbols and all(m in ts.control_symbols for m in MARKERS)
print('Provenance and frozen 42K models validated. Phrase SHA:',terms_sha,flush=True)

# Write marker-free corpus once; compare both SHA hashes and exact line count.
TRAIN=LOCAL/'train_markers_removed.txt'
src_hash=hashlib.sha256();clean_hash=hashlib.sha256();lines=0
with SOURCE.open('rb') as fin,TRAIN.open('wb') as fout:
    for raw in fin:
        src_hash.update(raw)
        text=clean(raw.decode('utf-8',errors='replace'))
        if text:
            block=(text+'\n').encode('utf-8');fout.write(block);clean_hash.update(block);lines+=1
            if lines%400000==0:print(f'  prepared {lines:,} lines',flush=True)
assert (src_hash.hexdigest(),clean_hash.hexdigest(),lines)==(EXPECTED_SOURCE,EXPECTED_CLEAN,1946904), 'FROZEN CORPUS CHANGED: STOP'
print('Frozen source and marker-free SHA256: VERIFIED; lines:',lines,flush=True)

# Validate any created model; require exact injected symbol list for hybrid and no injected symbols for plain.
def validate_model(path,size,kind):
    pr=pb.ModelProto();pr.ParseFromString(path.read_bytes());s=pr.trainer_spec
    assert s.model_type==1 and s.vocab_size==size and len(pr.pieces)==size
    assert abs(s.character_coverage-.9995)<1e-5 and s.byte_fallback
    assert s.seed_sentencepiece_size==1000000 and abs(s.shrinking_factor-.75)<1e-4
    assert list(s.user_defined_symbols)==(approved_symbols if kind=='HYBRID' else []), 'Injected phrases differ'
    assert all(m in s.control_symbols for m in ['<s>','</s>',*MARKERS]),'Control markers differ'
    proc=spm.SentencePieceProcessor(model_file=str(path))
    byte_ids={i for i in range(size) if re.fullmatch(r'<0x[0-9A-F]{2}>',proc.id_to_piece(i))}
    assert len(byte_ids)==256 and proc.unk_id()==1 and proc.pad_id()==0
    for example in ['≥ ≤ ± μg μM NF-κB','Привет мир; ölçüm sonuçları','patients with severe COVID-19']:
        ids=proc.encode(example,out_type=int)
        assert proc.unk_id() not in ids and proc.decode(ids)==example
    return proc,byte_ids

models={}
models['P2_v2_42K']=spm.SentencePieceProcessor(model_file=str(P242))
models['HYBRID_42K']=validate_model(HY42,42000,'HYBRID')[0]
manifest_hashes={'P2_v2_42K':sha(P242),'HYBRID_42K':sha(HY42)}
for size in VOCAB_SIZES:
    for kind in ['PLAIN','HYBRID']:
        tag=f'{kind}_{size//1000}K';folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True)
        model=folder/'tokenizer.model';manifest=folder/'build_manifest.json'
        cfg={'size':size,'kind':kind,'source_sha256':EXPECTED_SOURCE,'marker_free_sha256':EXPECTED_CLEAN,
             'terms_sha256':terms_sha if kind=='HYBRID' else None,
             'base_p2_sha256':manifest_hashes['P2_v2_42K'],
             'recipe':'unigram, coverage .9995, byte-fallback, 8 markers, default 1M seed/.75 shrink'}
        if model.exists() or manifest.exists():
            if not model.exists() or not manifest.exists():raise RuntimeError(f'Incomplete existing build at {folder}')
            saved=json.loads(manifest.read_text())
            if any(saved.get(k)!=v for k,v in cfg.items()) or saved.get('model_sha256')!=sha(model):
                raise RuntimeError(f'Existing build provenance mismatch at {folder}')
            proc,_=validate_model(model,size,kind)
            print('REUSE validated model:',tag,flush=True)
        else:
            prefix=LOCAL/tag
            for suffix in ('.model','.vocab'):
                old=Path(str(prefix)+suffix)
                if old.exists():old.unlink()
            print(f'\nTRAINING {tag}: {size:,} pieces, full frozen corpus, CPU High-RAM',flush=True)
            started=time.time()
            spm.SentencePieceTrainer.train(input=str(TRAIN),model_prefix=str(prefix),
                model_type='unigram',vocab_size=size,character_coverage=.9995,
                pad_id=0,unk_id=1,bos_id=-1,eos_id=-1,pad_piece='<pad>',unk_piece='<unk>',
                control_symbols=['<s>','</s>',*MARKERS],
                user_defined_symbols=approved_symbols if kind=='HYBRID' else [],
                byte_fallback=True,input_sentence_size=5000000,
                shuffle_input_sentence=True,num_threads=THREADS,
                train_extremely_large_corpus=True,minloglevel=2)
            generated=Path(str(prefix)+'.model');proc,_=validate_model(generated,size,kind)
            shutil.copy2(generated,model);shutil.copy2(Path(str(prefix)+'.vocab'),folder/'tokenizer.vocab')
            if kind=='HYBRID':shutil.copy2(TERMS,folder/'approved_100_terms.txt')
            atomic_json(manifest,{**cfg,'model_sha256':sha(model),'seconds':round(time.time()-started,2),
                                  'completed_utc':datetime.now(timezone.utc).isoformat()})
            print('TRAINED AND SAVED:',tag,'minutes:',round((time.time()-started)/60,2),flush=True)
        models[tag]=proc;manifest_hashes[tag]=sha(model)
print('\nAll requested vocabulary-size models verified.',flush=True)

# Load actual BioGPT (not an invented count); use no special tokens in comparisons.
print('Loading BioGPT tokenizer...',flush=True)
bio=AutoTokenizer.from_pretrained('microsoft/biogpt',use_fast=True)
models['BioGPT']=bio

# Deterministic document sample from held-out corpus; has already influenced experiments.
# Sample across the entire file without requiring all text in RAM.
rng=random.Random(SEED);held_sample=[];seen=0
with HELD.open('r',encoding='utf-8',errors='replace') as f:
    for line in f:
        if not line.strip():continue
        t=clean(line)
        if not t:continue
        seen+=1
        if len(held_sample)<DEV_DOCS:held_sample.append((seen-1,t))
        else:
            j=rng.randrange(seen)
            if j<DEV_DOCS:held_sample[j]=(seen-1,t)
assert seen==200621,f'Held-out corpus document count changed: {seen}'
held_sample.sort(key=lambda x:x[0]);held=[t for _,t in held_sample]
with FRESH.open('r',encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f,delimiter='\t')
    assert {'title_tok','abstract_tok'}.issubset(reader.fieldnames or [])
    fresh=[clean((r.get('title_tok') or '')+' '+(r.get('abstract_tok') or '')) for r in reader]
fresh=[x for x in fresh if x]
with MESH.open('r',encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f,delimiter='\t')
    assert {'deinverted_variant','original_term'}.intersection(rd.fieldnames or [])
    mesh=[(r.get('deinverted_variant') or r.get('original_term') or '').strip() for r in rd]
mesh=[x for x in mesh if x]
print(f'EVALUATION: sampled {len(held):,}/{seen:,} previously examined docs; 2026={len(fresh):,}; MeSH={len(mesh):,}',flush=True)
assert len(fresh)==4985 and len(mesh)==27455,'Evaluation inputs differ from recorded comparison'
sets={'held_development':held,'pubmed_2026':fresh,'mesh_original':mesh,'mesh_lowercase':[m.lower() for m in mesh]}
SAMPLES_FILE=OUT/'development_document_indices.json'
if SAMPLES_FILE.exists():
    assert json.loads(SAMPLES_FILE.read_text())==[i for i,_ in held_sample],'Sampling provenance mismatch'
else:atomic_json(SAMPLES_FILE,[i for i,_ in held_sample])

# Safe on rerun: per-model measured token arrays cached only with exact signatures and matching lengths.
CACHE=OUT/'evaluation_cache';CACHE.mkdir(exist_ok=True)
all_counts={};whitespace={k:np.array([nwords(t) for t in val],dtype=np.int64) for k,val in sets.items()}
input_hashes={'held_sha':sha(HELD),'fresh_sha':sha(FRESH),'mesh_sha':sha(MESH),'dev_idx_sha':sha(SAMPLES_FILE)}
for name,model in models.items():
    identity=manifest_hashes.get(name,'microsoft/biogpt:AutoTokenizer(use_fast=True)')
    signature=hashlib.sha256(json.dumps({'model':identity,**input_hashes,'cleaning':'remove markers then collapse whitespace',
        'samples':{k:len(v) for k,v in sets.items()}},sort_keys=True).encode()).hexdigest()
    path=CACHE/(name+'.npz');metadata=CACHE/(name+'.json')
    if path.exists() and metadata.exists() and json.loads(metadata.read_text()).get('signature')==signature:
        with np.load(path) as z:arrays={k:z[k].copy() for k in z.files}
        if all(len(arrays[k+'_tokens'])==len(val) for k,val in sets.items()):
            print('CACHED evaluations:',name,flush=True);all_counts[name]=arrays;continue
    print('EVALUATING:',name,flush=True)
    arrays={};is_bio=name=='BioGPT';unk=model.unk_token_id if is_bio else model.unk_id()
    byteset=set() if is_bio else {i for i in range(model.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>',model.id_to_piece(i))}
    lone_id=None if is_bio else model.piece_to_id(ANCHOR)
    for key,texts in sets.items():
        nt=np.zeros(len(texts),dtype=np.int32);nu=np.zeros(len(texts),dtype=np.int32)
        nb=np.zeros(len(texts),dtype=np.int32);nl=np.zeros(len(texts),dtype=np.int32)
        for start in range(0,len(texts),BATCH):
            part=texts[start:start+BATCH]
            sequences=(model(part,add_special_tokens=False,truncation=False,padding=False,
                             return_attention_mask=False)['input_ids'] if is_bio
                      else model.encode(part,out_type=int))
            for j,ids in enumerate(sequences):
                pos=start+j;nt[pos]=len(ids);nu[pos]=sum(i==unk for i in ids) if unk is not None else 0
                nb[pos]=sum(i in byteset for i in ids)
                if lone_id is not None:nl[pos]=sum(i==lone_id for i in ids)
        for suffix,arr in [('tokens',nt),('unknown',nu),('bytes',nb),('lone',nl)]:arrays[f'{key}_{suffix}']=arr
        print(' ',key,'fertility',round(float(nt.sum()/whitespace[key].sum()),6),'unknown',int(nu.sum()),flush=True)
    tmp=path.with_name(path.stem+'.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
    atomic_json(metadata,{'signature':signature,'model_identity':identity,'written_utc':datetime.now(timezone.utc).isoformat()})
    all_counts[name]=arrays

# Groups defined before inspection of these measured scores.
def nonlatin_letters(s):
    return sum(unicodedata.category(c).startswith('L') and 'LATIN' not in unicodedata.name(c,'') for c in s)
def group(s):
    if s.isascii():return 'A_ASCII'
    n=nonlatin_letters(s)
    if n==0:return 'B_NONASCII_LATIN_OR_SYMBOLS'
    letters=sum(unicodedata.category(c).startswith('L') for c in s)
    return 'D_HEAVY_NONLATIN' if letters and n/letters>=.25 else 'C_MIXED_SCRIPT'
held_groups=np.array([group(t) for t in held]);S=['A_ASCII','B_NONASCII_LATIN_OR_SYMBOLS','C_MIXED_SCRIPT','D_HEAVY_NONLATIN']
SNI=['The difference was statistically significant (p < 0.05; 95% CI, 1.2–3.4).',
     'Serum glucose ≥ 7.0 mmol/L; sodium ≤ 135 mmol/L; temperature 37 °C.',
     'The dose was 5 μg/mL, and the concentration was 10 μM.',
     'NF-κB, TNF-α, IL-6 and H2O2 were quantified by RT-PCR.',
     'Fold-change (log2) = −1.25 ± 0.34; adjusted P-value < 0.01.',
     'We observed 5 × 10⁻³ mol/L and β-amyloid accumulation.',
     'Русский текст: Привет мир; Türkçe sonuçları: ölçüm değerlendirildi.',
     'No adverse events occurred in patients with severe COVID-19.',
     'Liquid chromatography-tandem mass spectrometry measured metabolites.']

def confidence_interval(name,rival,key='held_development'):
    a=all_counts[name][key+'_tokens'].astype(np.int64)
    b=all_counts[rival][key+'_tokens'].astype(np.int64)
    w=whitespace[key];N=len(w);rng=np.random.default_rng(SEED+len(name)+len(rival)+len(key))
    # Paired document bootstrap, pooled fertility. 95% percentile CI for relative gain.
    samples=[]
    for _ in range(BOOTSTRAPS):
        ix=rng.integers(0,N,size=N)
        samples.append(100*(1-a[ix].sum()/b[ix].sum()))
    return [float(np.quantile(samples,.025)),float(np.quantile(samples,.975))]

def norm_class(a,b):
    if a==b:return 'exact'
    if unicodedata.normalize('NFKC',a)==unicodedata.normalize('NFKC',b):return 'nfkc_only'
    if ' '.join(a.split())==' '.join(b.split()):return 'whitespace_only'
    if ' '.join(unicodedata.normalize('NFKC',a).split())==' '.join(unicodedata.normalize('NFKC',b).split()):
        return 'nfkc_and_whitespace'
    return 'UNEXPLAINED'

def difference(a,b):
    pos=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    return {'position':pos,'original':repr(a[max(0,pos-30):pos+65]),'decoded':repr(b[max(0,pos-30):pos+65])}

report={'study':'Full-scale vocabulary sweep and targeted quality checks, exploratory only',
        'date_utc':datetime.now(timezone.utc).isoformat(),'vocabulary_sizes':VOCAB_SIZES,
        'train_corpus_sha256':EXPECTED_SOURCE,'train_marker_free_sha256':EXPECTED_CLEAN,
        'hybrid_terms_sha256':terms_sha,'methods':{
          'eval':'held-out previously examined; 2026 previously examined; neither is untouched',
          'sampling':'all 200,621 previously examined held-out documents, in original order',
          'fertility':'total encoded tokens / total whitespace-separated words, no special tokens',
          'bootstrap':'paired document bootstrap, 500 iterations, relative tokens saved',
          'normalization':'actual round-trip vs NFKC and whitespace-collapsed expectation'},
        'models':{},'comparisons':{},'roundtrips':{},'scientific_snippets':[],
        'limits':['Larger vocabularies are NOT size-matched comparisons with BioGPT 42K.',
                  'Corpus already examined in development, so not publication-grade independent validation.',
                  'Raw tokenizer token count is not downstream model quality.']}
for name,arr in all_counts.items():
    result={'vocabulary_size':None if name=='BioGPT' else int(models[name].get_piece_size()),'sets':{},'unicode_groups':{}}
    for scope,words in whitespace.items():
        tok=arr[scope+'_tokens']
        result['sets'][scope]={'fertility':float(tok.mean() if scope.startswith('mesh_') else tok.sum()/words.sum()),'tokens':int(tok.sum()),
            'unknown':int(arr[scope+'_unknown'].sum()),'byte_ids':int(arr[scope+'_bytes'].sum()),
            'lone_spaces':int(arr[scope+'_lone'].sum())}
    for g in S:
        mask=held_groups==g
        if mask.sum():
            result['unicode_groups'][g]={'docs':int(mask.sum()),'fertility':float(arr['held_development_tokens'][mask].sum()/whitespace['held_development'][mask].sum())}
    if name!='BioGPT':
        # Fixed diagnostic sample: includes only already-cleaned training-evaluation text.
        texts=held[:5000]+fresh[:2500]
        failures=[];categories={};nonexact=0
        for t in texts:
            dec=models[name].decode(models[name].encode(t,out_type=int))
            category=norm_class(t,dec);categories[category]=categories.get(category,0)+1
            if category!='exact':
                nonexact+=1
                if len(failures)<12:failures.append({'category':category,**difference(t,dec)})
        result['roundtrip']={'tested':len(texts),'exact':len(texts)-nonexact,
              'classes':categories,'examples':failures}
        result['symbol_piece_presence']={sym:(models[name].piece_to_id('▁'+sym)!=models[name].unk_id()) for sym in ['%','/',':','=',';','+','-','<','[',']','"','±','>']}
    report['models'][name]=result
    print('SCORE',name,'general',round(result['sets']['held_development']['fertility'],6),
          '2026',round(result['sets']['pubmed_2026']['fertility'],6),
          'MeSH',round(result['sets']['mesh_original']['fertility'],5),flush=True)

for left,right in [('HYBRID_42K','BioGPT'),('HYBRID_42K','P2_v2_42K')]+[(f'{kind}_{size//1000}K',rival)
    for size in VOCAB_SIZES for kind,rival in [('PLAIN', 'P2_v2_42K'),('HYBRID',f'PLAIN_{size//1000}K'),('HYBRID','BioGPT')]]:
    comparison={}
    for scope in ['held_development','pubmed_2026','mesh_original','mesh_lowercase']:
        a=all_counts[left][scope+'_tokens'];b=all_counts[right][scope+'_tokens']
        comparison[scope]={'relative_gain_pct':float(100*(1-a.sum()/b.sum())),
            'net_tokens_saved':int(b.sum()-a.sum())}
    for scope in ['held_development','pubmed_2026']:
        comparison[scope]['paired_bootstrap_gain_95pct_CI']=confidence_interval(left,right,scope)
    report['comparisons'][f'{left}_vs_{right}']=comparison

for t in SNI:
    counts={}
    for name,m in models.items():
        ids=(m(t,add_special_tokens=False)['input_ids'] if name=='BioGPT' else m.encode(t,out_type=int))
        counts[name]=len(ids)
    report['scientific_snippets'].append({'text':t,'tokens':counts})
# Model diagnostic examples: worst per-document regressions vs same-size baseline.
report['worst_regressions']={}
for size in VOCAB_SIZES:
    hy=f'HYBRID_{size//1000}K';plain=f'PLAIN_{size//1000}K'
    d=all_counts[hy]['held_development_tokens'].astype(np.int64)-all_counts[plain]['held_development_tokens']
    ix=np.argsort(d)[-15:][::-1]
    report['worst_regressions'][f'{hy}_vs_{plain}']=[{'delta_tokens':int(d[i]),'doc_index':held_sample[int(i)][0],
                      'sample':held[int(i)][:280]} for i in ix]

atomic_json(OUT/'study_report.json',report)
with (OUT/'scoreboard.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['model','vocab','held_fertility','2026_fertility','mesh','mesh_lower','held_unknown','held_byte_ids'])
    for name,v in report['models'].items():
        q=v['sets'];w.writerow([name,v['vocabulary_size'],q['held_development']['fertility'],
            q['pubmed_2026']['fertility'],q['mesh_original']['fertility'],q['mesh_lowercase']['fertility'],
            q['held_development']['unknown'],q['held_development']['byte_ids']])
print('\n=== STUDY SCOREBOARD (lower fertility better) ===')
for name,entry in report['models'].items():
    q=entry['sets'];print(f'{name:15s} vocab={str(entry["vocabulary_size"]):>6s} '
        f'held={q["held_development"]["fertility"]:.6f} '
        f'2026={q["pubmed_2026"]["fertility"]:.6f} '
        f'MeSH={q["mesh_original"]["fertility"]:.4f} '
        f'MeSH-lc={q["mesh_lowercase"]["fertility"]:.4f}',flush=True)
print('\n42K HYBRID vs BioGPT:',report['comparisons']['HYBRID_42K_vs_BioGPT'])
print('SAVED:',OUT/'study_report.json')
print('SAVED:',OUT/'scoreboard.csv')
print('COMPREHENSIVE VOCABULARY STUDY COMPLETE',flush=True)
