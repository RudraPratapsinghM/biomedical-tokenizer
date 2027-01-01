"""Paper 1, full-corpus 42K Unigram controls: RANDOM100 and FREQUENCY100.
Run on Colab High-RAM CPU: %run /content/P3_PAPER1_FULL42K_ABLATION_RANDOM_FREQUENCY.py
Default MODE=all: freeze term manifests, then train both models (existing verified models reused).
MODE=preflight: create immutable selection lists/manifests and validate data, no training.
MODE=train: require existing saved selection manifests; train/reuse models.
Does NOT evaluate on the already-viewed frozen test and does NOT change P3.
"""
import os, re, csv, json, hashlib, random, shutil, time, sys, subprocess, importlib.util
from pathlib import Path
from datetime import datetime, timezone

if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece'])
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

MODE=os.environ.get('P3_ABLATION_MODE','all').lower()
assert MODE in ('preflight','train','all')
DRIVES=['/content/gdrive_p3/MyDrive/TRANSFER/tokenizer_ready','/content/drive/MyDrive/TRANSFER/tokenizer_ready']
ROOT=next((Path(x) for x in DRIVES if (Path(x)/'HYBRID70_30_FULL/tokenizer.model').is_file()),None)
if ROOT is None:raise RuntimeError('Drive not found; mount at /content/gdrive_p3 before running')
SOURCE=ROOT/'corpus_train_sample_mixed_with_wiki.txt'
BASE=ROOT/'P2_v2_tokenizer/tokenizer.model'
HYBRID=ROOT/'HYBRID70_30_FULL/tokenizer.model'
CANDIDATES=ROOT/'STEP5_multiword_injection/eligible_terms.tsv'
SAVED=ROOT/'STEP5_multiword_injection/SAVED_top100_terms.txt'
EBM=ROOT/'STEP5_multiword_injection/EBM_top100_terms.txt'
OUT=ROOT/'P3_PAPER1_FULL42K_SELECTION_ABLATIONS_V1'
WORK=Path('/content/P3_PAPER1_FULL42K_ABLATION_WORK')
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
RX=re.compile('|'.join(map(re.escape,MARKERS)))
RAW_SHA='e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
CLEAN_SHA='dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
PHRASES_SHA='788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'
SEED=20261027

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def terms_hash(xs):return hashlib.sha256('\n'.join(xs).encode('utf-8')).hexdigest()
def dump_new(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    blob=(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode('utf-8')
    if path.exists():
        if path.read_bytes()!=blob:raise RuntimeError('Refusing to overwrite changed frozen data: '+str(path))
    else:
        with path.open('xb') as f:f.write(blob)

def freeze_lines(path,lines):
    blob=('\n'.join(lines)+'\n').encode('utf-8')
    if path.exists():
        if path.read_bytes()!=blob:raise RuntimeError('Refusing to overwrite changed term list: '+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:f.write(blob)

def load_lines(p):return [x.strip() for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]

for p in (SOURCE,BASE,HYBRID,CANDIDATES,SAVED,EBM):
    if not p.is_file():raise FileNotFoundError(str(p))
assert terms_hash(load_lines(ROOT/'HYBRID70_30_FULL/approved_100_terms.txt'))==PHRASES_SHA
proto=pb.ModelProto();proto.ParseFromString(BASE.read_bytes())
s=proto.trainer_spec
assert s.model_type==1 and s.vocab_size==42000 and len(proto.pieces)==42000
assert not s.user_defined_symbols and s.byte_fallback and abs(s.character_coverage-0.9995)<1e-7
assert s.seed_sentencepiece_size==1000000 and abs(s.shrinking_factor-.75)<1e-6
print('VERIFIED source paths, P2 plain recipe, P3 100-term hash.',flush=True)

# Limit pool to the exact same prefiltered, EBM-gated eligible.tsv table for both controls.
rows=[]; seen=set()
with CANDIDATES.open('r',encoding='utf-8-sig',newline='') as f:
    r=csv.DictReader(f,delimiter='\t')
    expected={'form','term','ebm','freq','pieces_without','saved'}
    if set(r.fieldnames or [])!=expected:raise RuntimeError('Unknown candidate TSV schema: '+str(r.fieldnames))
    for z in r:
        t=z['form'].strip()
        if t in seen or len(t.split())<2:continue
        try:freq=int(z['freq']);pieces=int(z['pieces_without']);ebm=float(z['ebm']);saved=int(z['saved'])
        except ValueError:continue
        if freq<30 or pieces<2 or saved!=freq*(pieces-1):continue
        seen.add(t);rows.append({'term':t,'freq':freq,'pieces':pieces,'ebm':ebm})
if len(rows)<100:raise RuntimeError('Fewer than 100 eligible terms')
# Original SAVED ranker applied median EBM gate; reproduce for matched candidate pool.
cut=sorted(x['ebm'] for x in rows)[len(rows)//2]
pool=[x for x in rows if x['ebm']>=cut]
if len(pool)<100:raise RuntimeError('Fewer than 100 upper-half eligible candidates')
# Frequency control must not implicitly incorporate fragmentation in its selection score.
freq100=[x['term'] for x in sorted(pool,key=lambda x:(-x['freq'],x['term']))[:100]]
rng=random.Random(SEED)
rand100=rng.sample(sorted(x['term'] for x in pool),100)
controls={'RANDOM100':rand100,'FREQUENCY100':freq100}
meta={'version':'P3_PAPER1_FULL42K_SELECTION_ABLATIONS_V1',
      'scope':'Same eligible.tsv candidate pool and median EBM score gate for both controls',
      'seed':SEED,'selection_pool_size':len(pool),'eligible_rows':len(rows),
      'median_ebm_gate':cut,'candidate_sha256':digest(CANDIDATES),
      'source_sha256':RAW_SHA,'marker_free_sha256':CLEAN_SHA,
      'plain_model_sha256':digest(BASE),'p3_model_sha256':digest(HYBRID),
      'hybrid_terms_sha256':PHRASES_SHA,
      'training':'SentencePiece Unigram fresh training; 42K; same P3 recipe except user_defined_symbols'}
OUT.mkdir(parents=True,exist_ok=True)
for name,terms in controls.items():
    assert len(terms)==100 and len(set(terms))==100
    d=OUT/name
    freeze_lines(d/'terms.txt',terms)
    dump_new(d/'selection_manifest.json',{**meta,'control':name,
          'algorithm':('Uniform sample without replacement from eligible EBM-gated pool' if name=='RANDOM100' else '100 highest exact experimental-sample phrase frequencies in eligible EBM-gated pool'),
          'terms_sha256':terms_hash(terms),'terms_count':100})
    print(f'FROZEN {name}: {terms_hash(terms)}; first five {terms[:5]}',flush=True)
print('Candidate pool:',len(rows),'EBM-gated pool:',len(pool),'median gate:',cut,flush=True)
if MODE=='preflight':print('PREFLIGHT COMPLETE. No training performed.');raise SystemExit(0)

# Verify frozen source and exact text preprocessing; use local runtime disk, never Drive for temp input.
WORK.mkdir(parents=True,exist_ok=True)
TRAIN=WORK/'train_markers_removed.txt'
if not TRAIN.is_file():
    h0=hashlib.sha256();h1=hashlib.sha256();n=0
    with SOURCE.open('rb') as fin,TRAIN.open('wb') as fout:
        for raw in fin:
            h0.update(raw)
            line=' '.join(RX.sub(' ',raw.decode('utf-8',errors='replace')).split())
            if line:
                b=(line+'\n').encode('utf-8');fout.write(b);h1.update(b);n+=1
                if n%400000==0:print('Prepared',n,'lines',flush=True)
    if (h0.hexdigest(),h1.hexdigest(),n)!=(RAW_SHA,CLEAN_SHA,1946904):
        TRAIN.unlink(missing_ok=True)
        raise RuntimeError('Frozen corpus mismatch; no training performed')
else:
    if digest(TRAIN)!=CLEAN_SHA:raise RuntimeError('Existing local clean corpus hash mismatch')
print('VERIFIED complete marker-free corpus:',CLEAN_SHA,flush=True)

for name,terms in controls.items():
    folder=OUT/name;path=folder/'tokenizer.model';manifest=folder/'training_manifest.json'
    expected_syms=['▁'+t.replace(' ','▁') for t in terms]
    def validate(modelpath):
        z=pb.ModelProto();z.ParseFromString(modelpath.read_bytes());v=z.trainer_spec
        if not(len(z.pieces)==42000 and v.vocab_size==42000 and v.model_type==1 and v.byte_fallback and
               abs(v.character_coverage-.9995)<1e-6 and v.seed_sentencepiece_size==1000000 and
               abs(v.shrinking_factor-.75)<1e-5 and list(v.user_defined_symbols)==expected_syms and
               all(x in v.control_symbols for x in ['<s>','</s>',*MARKERS])):
            raise RuntimeError('Trained model settings mismatch: '+str(modelpath))
        sp=spm.SentencePieceProcessor(model_file=str(modelpath))
        if sp.pad_id()!=0 or sp.unk_id()!=1 or sp.bos_id()!=-1 or sp.eos_id()!=-1:
            raise RuntimeError('Token ID mismatch')
        return sp
    if path.exists() or manifest.exists():
        if not path.is_file() or not manifest.is_file():raise RuntimeError('Incomplete existing output for '+name)
        m=json.loads(manifest.read_text())
        if m['model_sha256']!=digest(path) or m['terms_sha256']!=terms_hash(terms) or m['source_sha256']!=RAW_SHA:
            raise RuntimeError('Existing model does not match provenance: '+name)
        validate(path)
        print('REUSED provenance-verified model:',name,flush=True)
        continue
    prefix=WORK/name.lower()
    for ext in ('.model','.vocab'):
        Path(str(prefix)+ext).unlink(missing_ok=True)
    print('TRAINING',name,'on frozen corpus. May take roughly one CPU-hour.',flush=True)
    start=time.time()
    spm.SentencePieceTrainer.train(
        input=str(TRAIN),model_prefix=str(prefix),model_type='unigram',
        vocab_size=42000,character_coverage=.9995,
        pad_id=0,unk_id=1,bos_id=-1,eos_id=-1,pad_piece='<pad>',unk_piece='<unk>',
        control_symbols=['<s>','</s>',*MARKERS],user_defined_symbols=expected_syms,
        byte_fallback=True,input_sentence_size=5000000,shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 4,train_extremely_large_corpus=True,minloglevel=2)
    generated=Path(str(prefix)+'.model');validate(generated)
    shutil.copy2(generated,path)
    shutil.copy2(Path(str(prefix)+'.vocab'),folder/'tokenizer.vocab')
    dump_new(manifest,{'control':name,'terms_sha256':terms_hash(terms),
             'source_sha256':RAW_SHA,'marker_free_sha256':CLEAN_SHA,
             'model_sha256':digest(path),'plain_model_sha256':digest(BASE),
             'p3_model_sha256':digest(HYBRID),'training_minutes':round((time.time()-start)/60,3),
             'config':'same P3 full 42K training arguments, except chosen 100 symbols',
             'completed_utc':datetime.now(timezone.utc).isoformat()})
    print('COMPLETED',name,'model SHA256',digest(path),flush=True)
print('PAPER 1 RANDOM100/FREQUENCY100 FULL-CORPUS ABLATION TRAINING COMPLETE')
print('Models and manifests at:',OUT)
print('IMPORTANT: Not yet evaluated; do not tune or replace P3 using viewed benchmark scores.')
