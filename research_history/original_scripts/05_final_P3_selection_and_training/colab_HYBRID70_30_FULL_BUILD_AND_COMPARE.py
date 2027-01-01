# Full-size HYBRID70_30 tokenizer build + exploratory benchmark.
# Colab CPU High-RAM; upload this file and run %run /content/colab_HYBRID70_30_FULL_BUILD_AND_COMPARE.py
# Does not modify the frozen corpus, existing tokenizers, or screening models.
import sys, subprocess, importlib.util
for package in ('sentencepiece','numpy','transformers'):
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
import os, re, csv, time, json, hashlib, shutil, unicodedata
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
from transformers import AutoTokenizer
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

ROOT=Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
SOURCE=ROOT/'corpus_train_sample_mixed_with_wiki.txt'
BASE=ROOT/'P2_v2_tokenizer/tokenizer.model'
SCREEN=ROOT/'HYBRID100_INJECTION_SCREEN'
TERMS=SCREEN/'HYBRID70_30/terms.txt'
SCREEN_RESULT=SCREEN/'results.json'
HELD=ROOT/'full_corpus_heldout.txt'
MESH=ROOT/'mesh_full_descriptors.tsv'
OUT=ROOT/'HYBRID70_30_FULL'
LOCAL=Path('/content/hybrid70_30_full_work')
MODEL=OUT/'tokenizer.model'
MANIFEST=OUT/'build_manifest.json'
BENCH=OUT/'EXPLORATORY_FULL_BENCHMARK'
EXPECTED_SOURCE_SHA='e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
EXPECTED_CLEAN_SHA='dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
EXPECTED_SCREEN_TRAIN_SHA='904666d7022f25ec65b72fb161d13e7445c16523a73113a257cc8f7d4818dd27'
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MARK_RE=re.compile('|'.join(map(re.escape,MARKERS)))
ANCHOR='▁'
SEED_INPUT_SENTENCES=5000000
BATCH=256
# Full exploratory benchmark, 200,621 documents. Change only to True for a diagnostic run.
QUICK=False

for p in (SOURCE, BASE, TERMS, SCREEN_RESULT, HELD, MESH):
    if not p.is_file():raise FileNotFoundError(f'Missing required input: {p}')
OUT.mkdir(parents=True,exist_ok=True)
LOCAL.mkdir(parents=True,exist_ok=True)
BENCH.mkdir(parents=True,exist_ok=True)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic_json(path,obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(tmp,path)

proto=pb.ModelProto();proto.ParseFromString(BASE.read_bytes());s=proto.trainer_spec
assert s.model_type==1 and s.vocab_size==42000 and len(proto.pieces)==42000
assert abs(s.character_coverage-0.9995)<1e-5 and s.byte_fallback
assert not s.user_defined_symbols and all(x in s.control_symbols for x in ['<s>','</s>',*MARKERS])
if s.seed_sentencepiece_size!=1000000 or abs(s.shrinking_factor-0.75)>0.0001:
    raise RuntimeError('P2_v2 baseline seed/shrinking settings differ from the validated recipe')
terms=[x.strip() for x in TERMS.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
if len(terms)!=100 or len(set(terms))!=100 or any(len(x.split())<2 for x in terms):
    raise RuntimeError('Expected exactly 100 unique multi-word phrases')
screen=json.loads(SCREEN_RESULT.read_text(encoding='utf-8'))
if screen.get('status')!='complete' or screen.get('training_sha256')!=EXPECTED_SCREEN_TRAIN_SHA:
    raise RuntimeError('Screening provenance mismatch')
if not screen['models']['HYBRID70_30'].get('preferred_pass'):
    raise RuntimeError('Screening hybrid did not pass the predetermined selection rule')
terms_sha=hashlib.sha256('\n'.join(terms).encode('utf-8')).hexdigest()
screen_manifest=json.loads((SCREEN/'HYBRID70_30/manifest.json').read_text())
if screen_manifest.get('terms_sha256')!=terms_sha:
    raise RuntimeError('Phrase list is not the exact approved screening list')
# Additional check: preserve the original 70/30 composition, not merely the list name.
saved=[x.strip() for x in (ROOT/'STEP5_multiword_injection/SAVED_top100_terms.txt').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
ebm=[x.strip() for x in (ROOT/'STEP5_multiword_injection/EBM_top100_terms.txt').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
expected=saved[:70];used=set(expected)
for x in ebm:
    if len(expected)>=100:break
    if x not in used:expected.append(x);used.add(x)
if expected!=terms:raise RuntimeError('70 SAVED / 30 EBM composition differs from screen')
print('Validated P2_v2 recipe, 70/30 term composition, screening results, and phrase-list hash.',flush=True)
print('Terms hash:',terms_sha,'\nSamples:',repr(terms[:3]),repr(terms[70:73]),flush=True)

# Recreate exactly the marker-free 1.95M-line training text used for P2_v2/U100.
TRAIN=LOCAL/'train_markers_removed.txt'
h_src=hashlib.sha256();h_clean=hashlib.sha256();n=0
with SOURCE.open('rb') as fin, TRAIN.open('wb') as fout:
    for raw in fin:
        h_src.update(raw)
        line=' '.join(MARK_RE.sub(' ',raw.decode('utf-8',errors='replace')).split())
        if line:
            b=(line+'\n').encode('utf-8');fout.write(b);h_clean.update(b);n+=1
            if n%400000==0:print(f'  prepared {n:,} lines',flush=True)
source_sha=h_src.hexdigest();clean_sha=h_clean.hexdigest()
print(f'Training input: {n:,} lines; source SHA {source_sha}; marker-free SHA {clean_sha}',flush=True)
if (source_sha,clean_sha,n)!=(EXPECTED_SOURCE_SHA,EXPECTED_CLEAN_SHA,1946904):
    raise RuntimeError('Frozen full training sample differs from previous approved builds; refusing to train')

expected_manifest={
    'recipe':'P2_v2 except 100 exact anchored HYBRID70_30 user-defined multiword phrases',
    'source_sha256':source_sha,'marker_free_sha256':clean_sha,'lines':n,
    'base_model_sha256':sha(BASE),'screen_training_sha256':EXPECTED_SCREEN_TRAIN_SHA,
    'terms_sha256':terms_sha,'vocab_size':42000,'character_coverage':0.9995,
    'input_sentence_size':SEED_INPUT_SENTENCES,'model_type':'unigram','byte_fallback':True,
    'phrase_count':100,'marker_count':8,
}

def validate_model(path):
    p=pb.ModelProto();p.ParseFromString(path.read_bytes());t=p.trainer_spec
    assert len(p.pieces)==42000 and t.vocab_size==42000 and t.model_type==1
    assert t.byte_fallback and abs(t.character_coverage-0.9995)<1e-5
    assert t.seed_sentencepiece_size==1000000 and abs(t.shrinking_factor-0.75)<1e-4
    expected_syms=[ANCHOR+x.replace(' ',ANCHOR) for x in terms]
    if list(t.user_defined_symbols)!=expected_syms:
        raise RuntimeError('Trained model does not contain the 100 exact anchored injected phrases')
    if not all(m in t.control_symbols for m in ['<s>','</s>',*MARKERS]):
        raise RuntimeError('Reserved marker failure')
    sp=spm.SentencePieceProcessor(model_file=str(path))
    bytes_={i for i in range(sp.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>',sp.id_to_piece(i))}
    assert len(bytes_)==256
    for m in MARKERS:
        assert sp.piece_to_id(m)!=sp.unk_id()
    for txt in ['≥ ≤ ± μg μM NF-κB','Baden-Württemberg Löffler & Smith ?',
                'Russian: Привет мир; Turkish: ölçüm sonuçları','patients with gastric cancer']:
        ids=sp.encode(txt,out_type=int)
        if sp.unk_id() in ids or sp.decode(ids)!=txt:raise RuntimeError(f'Self-test failed: {txt}')
    return sp,bytes_

if MODEL.exists() or MANIFEST.exists():
    if not MODEL.exists() or not MANIFEST.exists():
        raise RuntimeError('Incomplete existing build found. Will not overwrite. Inspect output folder.')
    metadata=json.loads(MANIFEST.read_text())
    if any(metadata.get(k)!=v for k,v in expected_manifest.items()) or metadata.get('model_sha256')!=sha(MODEL):
        raise RuntimeError('Existing build has different provenance; refusing reuse and overwrite')
    sp,byte_ids=validate_model(MODEL)
    print('Reusing provenance-verified, self-tested full-size hybrid model.',flush=True)
else:
    prefix=LOCAL/'hybrid_full'
    for ext in ('.model','.vocab'):
        p=Path(str(prefix)+ext)
        if p.exists():p.unlink()
    print('TRAINING FULL HYBRID70_30: CPU High-RAM, frozen 1.95M-line corpus...',flush=True)
    started=time.time()
    spm.SentencePieceTrainer.train(
        input=str(TRAIN),model_prefix=str(prefix),model_type='unigram',
        vocab_size=42000,character_coverage=0.9995,
        pad_id=0,unk_id=1,bos_id=-1,eos_id=-1,pad_piece='<pad>',unk_piece='<unk>',
        control_symbols=['<s>','</s>',*MARKERS],
        user_defined_symbols=[ANCHOR+t.replace(' ',ANCHOR) for t in terms],
        byte_fallback=True,input_sentence_size=SEED_INPUT_SENTENCES,
        shuffle_input_sentence=True,num_threads=os.cpu_count() or 4,
        train_extremely_large_corpus=True,minloglevel=2)
    print('Training finished in',round((time.time()-started)/60,2),'minutes',flush=True)
    generated=Path(str(prefix)+'.model')
    sp,byte_ids=validate_model(generated)
    shutil.copy2(generated,MODEL)
    shutil.copy2(Path(str(prefix)+'.vocab'),OUT/'tokenizer.vocab')
    shutil.copy2(TERMS,OUT/'approved_100_terms.txt')
    wrapper=ROOT/'P2_v2_tokenizer/manual_encode_wrapper.py'
    if wrapper.is_file():shutil.copy2(wrapper,OUT/'manual_encode_wrapper.py')
    atomic_json(MANIFEST,{**expected_manifest,'model_sha256':sha(MODEL),
                          'completed_utc':datetime.now(timezone.utc).isoformat(),
                          'self_tests_passed':True})
print('FULL HYBRID MODEL VERIFIED:',MODEL,flush=True)

# The full held-out set and MeSH have already been used in development.
# This is an EXPLORATORY regression check, NOT a fresh final independent test.
base=spm.SentencePieceProcessor(model_file=str(BASE))
print('Loading BioGPT reference tokenizer...',flush=True)
bio=AutoTokenizer.from_pretrained('microsoft/biogpt',use_fast=True)
models={'HYBRID70_30':sp,'P2_v2':base,'BioGPT':bio}

def clean(t):return ' '.join(MARK_RE.sub(' ',t).split())
texts=[]
with HELD.open('r',encoding='utf-8',errors='replace') as f:
    for line in f:
        if line.strip():
            x=clean(line)
            if x:texts.append(x)
            if QUICK and len(texts)>=20000:break
words=np.array([len(x.split()) for x in texts],dtype=np.int64)
ascii_mask=np.array([x.isascii() for x in texts],dtype=bool)
with MESH.open('r',encoding='utf-8-sig',newline='') as f:
    r=csv.DictReader(f,delimiter='\t')
    if not {'deinverted_variant','original_term'}.intersection(r.fieldnames or []):
        raise RuntimeError('Unexpected MeSH TSV schema')
    mesh=[(row.get('deinverted_variant') or row.get('original_term') or '').strip() for row in r]
mesh=[x for x in mesh if x]
print(f'EXPLORATORY comparison: {len(texts):,} docs, {int(words.sum()):,} words, {len(mesh):,} MeSH.',flush=True)
SYMBOLS=['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']

def count_one(name,model,path,signature):
    cache=BENCH/(name+'_counts.npz');meta=BENCH/(name+'_counts.json')
    if cache.exists() and meta.exists() and json.loads(meta.read_text()).get('signature')==signature:
        with np.load(cache) as z:
            if len(z['docs_tokens'])==len(texts) and len(z['mesh_tokens'])==len(mesh):
                print(name,': using verified cached count arrays',flush=True)
                return {k:z[k].copy() for k in z.files}
    is_bio=name=='BioGPT'
    byte_set=set() if is_bio else {i for i in range(model.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>',model.id_to_piece(i))}
    lone_id=-1 if is_bio else model.piece_to_id(ANCHOR)
    unk=model.unk_token_id if is_bio else model.unk_id()
    result={}
    for scope,items in [('docs',texts),('mesh',mesh),('mesh_lower',[x.lower() for x in mesh])]:
        tok=np.zeros(len(items),dtype=np.int64)
        unks=np.zeros(len(items),dtype=np.int64)
        bytes_=np.zeros(len(items),dtype=np.int64)
        lone=np.zeros(len(items),dtype=np.int64)
        started=time.time()
        for start in range(0,len(items),BATCH):
            part=items[start:start+BATCH]
            sequences=(model(part,add_special_tokens=False,truncation=False,padding=False,
                             return_attention_mask=False)['input_ids'] if is_bio
                       else model.encode(part,out_type=int))
            for j,ids in enumerate(sequences):
                i=start+j;tok[i]=len(ids)
                unks[i]=sum(k==unk for k in ids) if unk is not None else 0
                bytes_[i]=sum(k in byte_set for k in ids)
                lone[i]=sum(k==lone_id for k in ids) if lone_id>=0 else 0
            if scope=='docs' and (start==0 or start//BATCH%60==0 or start+BATCH>=len(items)):
                print(f'  {name}: {min(start+BATCH,len(items)):,}/{len(items):,} ({(time.time()-started)/60:.1f} min)',flush=True)
        for field,array in [('tokens',tok),('unknown',unks),('bytes',bytes_),('lone',lone)]:
            result[scope+'_'+field]=array
    tmp=BENCH/(name+'_counts.tmp.npz')
    np.savez_compressed(tmp,**result);os.replace(tmp,cache)
    atomic_json(meta,{'signature':signature,'model':name,'docs':len(texts),'mesh':len(mesh)})
    print(name,': completed, saved checkpoint',flush=True)
    return result

# SHA-based model identity; input file stats used for cache freshness, with exact docs count.
source_signature={'held_size':HELD.stat().st_size,'held_mtime':HELD.stat().st_mtime_ns,
                  'mesh_size':MESH.stat().st_size,'mesh_mtime':MESH.stat().st_mtime_ns,
                  'docs':len(texts),'mesh_count':len(mesh),'quick':QUICK,
                  'eval_cleaning':'marker removal + whitespace collapse v1'}
all_counts={}
for name,model in models.items():
    identity={'HYBRID70_30':sha(MODEL),'P2_v2':sha(BASE),'BioGPT':'microsoft/biogpt:AutoTokenizer(use_fast=True)'}[name]
    signature=hashlib.sha256(json.dumps([source_signature,identity],sort_keys=True).encode()).hexdigest()
    all_counts[name]=count_one(name,model,BENCH,signature)

def f(t,w):return float(np.sum(t,dtype=np.int64)/np.sum(w,dtype=np.int64))
report={'type':'EXPLORATORY previously examined data, NOT a pristine independent test',
        'timestamp_utc':datetime.now(timezone.utc).isoformat(),
        'full_build_manifest':str(MANIFEST),'training_terms_sha256':terms_sha,
        'evaluation':source_signature,'models':{},'comparisons':{},'rules':{},'symbol_checks':{}}
for name,data in all_counts.items():
    a=data['docs_tokens'];m=data['mesh_tokens'];ml=data['mesh_lower_tokens']
    report['models'][name]={
        'fertility':f(a,words),'total_tokens':int(a.sum()),
        'ascii_fertility':f(a[ascii_mask],words[ascii_mask]),
        'nonascii_fertility':f(a[~ascii_mask],words[~ascii_mask]),
        'mesh':float(m.mean()),'mesh_lowercase':float(ml.mean()),
        'unknown_tokens':int(data['docs_unknown'].sum()),
        'byte_ids':int(data['docs_bytes'].sum()),
        'lone_per_100_words':float(data['docs_lone'].sum()*100/words.sum())}
    if name!='BioGPT':
        report['symbol_checks'][name]={x:models[name].piece_to_id(ANCHOR+x)!=models[name].unk_id() for x in SYMBOLS}
        report['models'][name]['symbol_pieces_retained']=sum(report['symbol_checks'][name].values())
h=report['models']['HYBRID70_30'];p=report['models']['P2_v2'];b=report['models']['BioGPT']
for rival in ['P2_v2','BioGPT']:
    r=report['models'][rival]
    report['comparisons']['HYBRID_vs_'+rival]={
      'general_fertility_gain_pct':(1-h['fertility']/r['fertility'])*100,
      'meSH_regression_pct':(h['mesh']/r['mesh']-1)*100,
      'lowercase_meSH_regression_pct':(h['mesh_lowercase']/r['mesh_lowercase']-1)*100,
      'net_tokens_saved':int((all_counts[rival]['docs_tokens']-all_counts['HYBRID70_30']['docs_tokens']).sum())}
gain=report['comparisons']['HYBRID_vs_P2_v2']['general_fertility_gain_pct']
mesh_reg=report['comparisons']['HYBRID_vs_P2_v2']['meSH_regression_pct']
report['rules']={'preferred':bool(gain>=0.5 and mesh_reg<=0.5 and h['unknown_tokens']==0),
                 'conditional':bool(gain>=1.0 and mesh_reg<1.0 and h['unknown_tokens']==0),
                 'beats_biogpt_on_general_fertility':bool(h['fertility']<b['fertility']),
                 'beats_biogpt_on_original_case_mesh':bool(h['mesh']<b['mesh']),
                 'warning':'Pass rules are exploratory only; symbol and lowercase MeSH regressions require separate scrutiny.'}
print('\n=== FULL-SIZE EXPLORATORY SCOREBOARD (lower better) ===')
for name,z in report['models'].items():
    print(f"{name:13} fertility {z['fertility']:.6f} ASCII {z['ascii_fertility']:.6f} nonASCII {z['nonascii_fertility']:.6f} MeSH {z['mesh']:.4f} MeSH-lc {z['mesh_lowercase']:.4f} UNK {z['unknown_tokens']:,} byte {z['byte_ids']:,} lone {z['lone_per_100_words']:.2f}")
print('VS P2_v2:',report['comparisons']['HYBRID_vs_P2_v2'])
print('VS BioGPT:',report['comparisons']['HYBRID_vs_BioGPT'])
print('RULES:',report['rules'])
print('SYMBOLS:',{k:sum(v.values()) for k,v in report['symbol_checks'].items()},'of 13')
output=BENCH/'full_hybrid_vs_p2_vs_biogpt_report.json'
atomic_json(output,report)
print('SAVED:',output)
print('HYBRID70_30 FULL BUILD + COMPARISON COMPLETE',flush=True)
