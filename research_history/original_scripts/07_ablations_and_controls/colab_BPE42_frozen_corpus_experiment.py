# BPE42: one-variable SentencePiece BPE vs P2_v2 Unigram.
# Google Colab CPU + HIGH-RAM; upload the .py and run: %run /content/colab_BPE42_frozen_corpus_experiment.py
# Existing frozen corpus, 42k pieces, byte fallback, control markers, no injected terms.
# Evaluation uses a preselected subset of the ALREADY INSPECTED held-out corpus: exploratory only.
import importlib.util, subprocess, sys
if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece'])
import csv, hashlib, json, os, re, shutil, time, unicodedata
from pathlib import Path
import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

ROOT=Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
SOURCE=ROOT/'corpus_train_sample_mixed_with_wiki.txt'
BASE=ROOT/'P2_v2_tokenizer/tokenizer.model'
HELD=ROOT/'full_corpus_heldout.txt'
MESH=ROOT/'mesh_full_descriptors.tsv'
OUT=ROOT/'BPE42_EXPERIMENT'
WORK=Path('/content/bpe42_work')
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MR=re.compile('|'.join(map(re.escape,MARKERS)))
DEV_STRIDE=10            # 20,063 docs, fixed before evaluation
MIN_TRAIN_LINES=1_000_000
EXPECTED_TRAIN_SHA='dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
EXPECTED_SOURCE_SHA='e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
for p in (SOURCE,BASE,HELD,MESH):
    if not p.is_file(): raise FileNotFoundError(f'Missing {p}')
OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
original=pb.ModelProto();original.ParseFromString(BASE.read_bytes())
b=original.trainer_spec
assert b.model_type==1 and b.vocab_size==42000 and abs(b.character_coverage-0.9995)<1e-5
assert b.byte_fallback and len(original.pieces)==42000 and not b.user_defined_symbols
assert all(m in b.control_symbols for m in MARKERS)
print('Baseline validated: Unigram, 42000, 0.9995 coverage, byte fallback, 8 marker IDs.',flush=True)

# Write source-derived marker-free training file afresh, never trust leftover /content files.
train=WORK/'training_marker_free.txt'
h1=hashlib.sha256();h2=hashlib.sha256();lines=0
with SOURCE.open('rb') as fin,train.open('wb') as fout:
    for raw in fin:
        h1.update(raw)
        line=' '.join(MR.sub(' ',raw.decode('utf-8',errors='replace')).split())
        if not line:continue
        data=(line+'\n').encode('utf-8');fout.write(data);h2.update(data);lines+=1
        if lines%400000==0:print('  Prepared',f'{lines:,}','training lines',flush=True)
src_hash=h1.hexdigest();train_hash=h2.hexdigest()
print('Training lines:',lines,'Source SHA:',src_hash,'Marker-free SHA:',train_hash,flush=True)
if lines<MIN_TRAIN_LINES or src_hash!=EXPECTED_SOURCE_SHA or train_hash!=EXPECTED_TRAIN_SHA:
    raise RuntimeError('Frozen training source differs from the verified U100 run. STOP; do not train.')

mpath=OUT/'tokenizer.model';vpath=OUT/'tokenizer.vocab';manifest=OUT/'build_info.json'
if mpath.exists():
    if not manifest.exists():raise RuntimeError('Existing BPE model lacks provenance file. Refusing reuse.')
    meta=json.loads(manifest.read_text())
    if meta.get('source_sha256')!=src_hash or meta.get('train_sha256')!=train_hash or meta.get('recipe')!='BPE42_v1':
        raise RuntimeError('Existing BPE model is from different settings/source. Refusing reuse.')
    if meta.get('model_sha256')!=hashlib.sha256(mpath.read_bytes()).hexdigest():
        raise RuntimeError('Existing model checksum mismatch.')
    print('Verified existing model; no retraining.',flush=True)
else:
    prefix=WORK/'bpe42'
    for ext in ('.model','.vocab'):
        old=Path(str(prefix)+ext)
        if old.exists():old.unlink()
    print('TRAINING BPE42 now (CPU + High-RAM; no GPU used)...',flush=True)
    t=time.time()
    spm.SentencePieceTrainer.train(
        input=str(train),model_prefix=str(prefix),model_type='bpe',
        vocab_size=42000,character_coverage=0.9995,
        pad_id=0,unk_id=1,bos_id=-1,eos_id=-1,
        pad_piece='<pad>',unk_piece='<unk>',
        control_symbols='<s>,</s>,'+','.join(MARKERS),
        byte_fallback=True,input_sentence_size=5_000_000,
        shuffle_input_sentence=True,num_threads=os.cpu_count() or 4,
        train_extremely_large_corpus=True)
    print('Training minutes:',round((time.time()-t)/60,1),flush=True)
    # Validate locally BEFORE putting the model in the finished Drive folder.
    local_m=Path(str(prefix)+'.model');test_pb=pb.ModelProto();test_pb.ParseFromString(local_m.read_bytes())
    assert test_pb.trainer_spec.model_type==2 and len(test_pb.pieces)==42000
    shutil.copy2(local_m,mpath);shutil.copy2(Path(str(prefix)+'.vocab'),vpath)
    meta=dict(recipe='BPE42_v1',source_sha256=src_hash,train_sha256=train_hash,training_lines=lines,
              model_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(),
              vocab_size=42000,character_coverage=.9995,byte_fallback=True,injected_terms=0)
    manifest.write_text(json.dumps(meta,indent=2))

sp=spm.SentencePieceProcessor(model_file=str(mpath))
base=spm.SentencePieceProcessor(model_file=str(BASE))
proto=pb.ModelProto();proto.ParseFromString(mpath.read_bytes());assert proto.trainer_spec.model_type==2
assert len(proto.pieces)==42000 and proto.trainer_spec.byte_fallback and not proto.trainer_spec.user_defined_symbols
assert all(m in proto.trainer_spec.control_symbols for m in MARKERS)
assert len({sp.piece_to_id(m) for m in MARKERS})==8
byteids={i for i in range(sp.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>',sp.id_to_piece(i))}
assert len(byteids)==256
for s in ['We measured 45 % ( n = 12 )','Baden-Württemberg Löffler & Smith ?',
          '≥ ≤ ± μg μM NF-κB','Russian: Привет мир; Turkish: ölçüm sonuçları']:
    ids=sp.encode(s,out_type=int)
    assert sp.unk_id() not in ids
    print('SELFTEST:',len(ids),'vs P2_v2',len(base.encode(s,out_type=int)),
          'byte IDs',sum(i in byteids for i in ids),'round trip',sp.decode(ids)==s,repr(s),flush=True)
# Reuse wrapper only if actual file exists; it is identical marker API.
wrapper=ROOT/'P2_v2_tokenizer/manual_encode_wrapper.py'
if not wrapper.is_file():raise FileNotFoundError('Missing manual wrapper: '+str(wrapper))
shutil.copy2(wrapper,OUT/'manual_encode_wrapper.py')
print('BPE42 MODEL BUILT AND VALIDATED. Starting exploratory comparison.',flush=True)

# Development subset sampled deterministically by source row number. This heldout has already
# informed previous project decisions; DO NOT call this independent final test.
texts=[];word_counts=[];is_ascii=[]
with HELD.open('r',encoding='utf-8') as f:
    for ix,line in enumerate(f):
        if ix%DEV_STRIDE!=0:continue
        t=' '.join(MR.sub(' ',line).split())
        if not t:continue
        texts.append(t);word_counts.append(len(t.split()));is_ascii.append(t.isascii())
print('Exploratory development documents:',len(texts),flush=True)
with MESH.open('r',encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f,delimiter='\t');
    if not {'original_term','deinverted_variant'}.intersection(rd.fieldnames or []):raise ValueError('Unexpected MeSH columns')
    mesh=[(r.get('deinverted_variant') or r.get('original_term') or '').strip() for r in rd]
mesh=[x for x in mesh if x]
print('MeSH terms:',len(mesh),flush=True)

def measure(model):
    cnt=[];unk=0;byt=0
    model_bytes={i for i in range(model.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>',model.id_to_piece(i))}
    for j in range(0,len(texts),512):
        for ids in model.encode(texts[j:j+512],out_type=int):
            cnt.append(len(ids));unk+=ids.count(model.unk_id());byt+=sum(x in model_bytes for x in ids)
    m=np.array([len(x) for x in model.encode(mesh,out_type=int)],dtype=np.int64)
    lower=np.array([len(x) for x in model.encode([s.lower() for s in mesh],out_type=int)],dtype=np.int64)
    return np.array(cnt,dtype=np.int64),dict(unknown=unk,bytes=byt,mesh=float(m.mean()),mesh_lower=float(lower.mean()))

old,oldstats=measure(base);new,newstats=measure(sp)
ww=np.asarray(word_counts);asc=np.asarray(is_ascii,dtype=bool)
def fert(a,mask=None):return float(np.sum(a if mask is None else a[mask])/np.sum(ww if mask is None else ww[mask]))
results={
  'evaluation':'EXPLORATORY previously inspected heldout, every 10th document',
  'source_sha256':src_hash,'train_sha256':train_hash,
  'documents':len(texts),'words':int(ww.sum()),'ascii_documents':int(asc.sum()),
  'P2_v2':dict(fertility=fert(old),ASCII=fert(old,asc),nonASCII=fert(old,~asc),**oldstats),
  'BPE42':dict(fertility=fert(new),ASCII=fert(new,asc),nonASCII=fert(new,~asc),**newstats),
}
results['relative_fertility_pct']=100*(results['BPE42']['fertility']/results['P2_v2']['fertility']-1)
results['relative_mesh_pct']=100*(newstats['mesh']/oldstats['mesh']-1)
results['pass_rule']={
    'overall_fertility_better':results['BPE42']['fertility']<results['P2_v2']['fertility'],
    'mesh_no_worse':newstats['mesh']<=oldstats['mesh'],
    'unknown_zero':newstats['unknown']==0,
}
results['pass']=all(results['pass_rule'].values())
np.savez_compressed(OUT/'exploratory_document_counts.npz',bpe=new,p2=old,words=ww,ascii=asc)
(OUT/'exploratory_comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print('\nEXPLORATORY BPE42 vs P2_v2 SCOREBOARD (lower better)')
for name in ['P2_v2','BPE42']:
    r=results[name]
    print(f"{name:7} fertility {r['fertility']:.5f}  ASCII {r['ASCII']:.5f}  nonASCII {r['nonASCII']:.5f}  MeSH {r['mesh']:.4f}  MeSH-lc {r['mesh_lower']:.4f}  UNK {r['unknown']}  byte IDs {r['bytes']}")
print('BPE fertility change:',f"{results['relative_fertility_pct']:+.3f}%",'MeSH change:',f"{results['relative_mesh_pct']:+.3f}%")
print('PASS RULE:',results['pass_rule'],'OVERALL:', 'PASS' if results['pass'] else 'FAIL')
print('SAVED:',OUT/'exploratory_comparison.json')
print('BPE42 BUILD + EXPLORATORY COMPARISON COMPLETE',flush=True)
