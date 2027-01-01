# Small-scale anchored multiword injection: SAVED100 vs HYBRID70/30.
# Colab CPU, preferably High RAM. This is a screening experiment, NOT a production build.
import sys, subprocess, importlib.util
if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece'])
import csv, json, hashlib, re, os, time, shutil, random
from pathlib import Path
import numpy as np
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

ROOT = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
S3 = ROOT/'STEP3_fixed_recipe'
S5 = ROOT/'STEP5_multiword_injection'
TRAIN = S3/'train_sample_no_markers.txt'
BASE = S3/'L_I_byte_fallback.model'
HELD = ROOT/'full_corpus_heldout.txt'
MESH = ROOT/'mesh_full_descriptors.tsv'
OUT = ROOT/'HYBRID100_INJECTION_SCREEN'
OUT.mkdir(parents=True, exist_ok=True)
LOCAL = Path('/content/hybrid100_screen')
LOCAL.mkdir(parents=True, exist_ok=True)
SEED = 1337
EVAL_LINES = 20000
SYMS = ['%', '/', ':', '=', ';', '+', '-', '<', '[', ']', '"', '±', '>']
MARKERS = ['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MR = re.compile('|'.join(map(re.escape,MARKERS)))
ANCHOR = '\u2581'
for p in [TRAIN, BASE, HELD, MESH, S5/'SAVED_top100_terms.txt', S5/'EBM_top100_terms.txt']:
    if not p.is_file():
        raise FileNotFoundError(f'Missing required input: {p}')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def read_terms(path):
    items=[x.strip() for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if len(items)!=100 or len(set(items))!=100: raise RuntimeError(f'{path.name} must contain 100 unique terms; found {len(items)}')
    if any(len(t.split())<2 for t in items): raise RuntimeError(f'{path.name} contains non-multiword terms')
    return items

saved=read_terms(S5/'SAVED_top100_terms.txt')
ebm=read_terms(S5/'EBM_top100_terms.txt')
hybrid=list(saved[:70]); seen=set(hybrid)
for t in ebm:
    if t not in seen and len(hybrid)<100:
        hybrid.append(t);seen.add(t)
if len(hybrid)!=100: raise RuntimeError('Not enough unique EBM phrases to complete hybrid 70/30')
# The 70 SAVED + 30 EBM design is deliberately frozen before scoring.
assert hybrid[:70]==saved[:70]
configs={'SAVED100':saved,'HYBRID70_30':hybrid}
training_sha=sha(TRAIN)
base_sha=sha(BASE)
print('Training sample:',TRAIN,'size:',round(TRAIN.stat().st_size/1e9,3),'GB, SHA256:',training_sha,flush=True)
print('Base model:',BASE,'SHA256:',base_sha,flush=True)
print('SAVED100 example:',saved[:6]);print('HYBRID70_30 EBM part:',hybrid[70:76])
spbase=spm.SentencePieceProcessor(model_file=str(BASE))
bproto=pb.ModelProto();bproto.ParseFromString(BASE.read_bytes());spec=bproto.trainer_spec
if not (spec.model_type==1 and spec.vocab_size==42000 and spec.byte_fallback and abs(spec.character_coverage-0.9995)<1e-5):
    raise RuntimeError('Step 3 L baseline has unexpected training settings')
if spec.user_defined_symbols or any(x not in spec.control_symbols for x in MARKERS):
    raise RuntimeError('Step 3 L baseline has unexpected special symbols')
print('L baseline verified: 42K Unigram, byte fallback, control markers, no injection',flush=True)
# Input sampling mirrors Step 5 (random 20k unseen-to-training held-out documents).
random_gen=random.Random(SEED)
with HELD.open('r',encoding='utf-8',errors='replace') as f:
    all_lines=[line.rstrip('\r\n') for line in f if line.strip()]
if len(all_lines)<EVAL_LINES:raise RuntimeError('Insufficient evaluation lines')
chosen=random_gen.sample(range(len(all_lines)),EVAL_LINES)
texts=[' '.join(MR.sub(' ',all_lines[i]).split()) for i in chosen]
if any(not s for s in texts):raise RuntimeError('Marker-only evaluation document')
wc=np.array([len(s.split()) for s in texts],dtype=np.int64)
asc=np.array([s.isascii() for s in texts],dtype=bool)
with MESH.open('r',encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f,delimiter='\t')
    if not {'deinverted_variant','original_term'}.intersection(rd.fieldnames or []):
        raise RuntimeError(f'Unexpected MeSH columns: {rd.fieldnames}')
    mesh=[(r.get('deinverted_variant') or r.get('original_term') or '').strip() for r in rd]
mesh=[s for s in mesh if s]
print('Evaluation: ',len(texts),'documents;',len(mesh),'MeSH terms; exploratory only',flush=True)

def score(label,sp,terms):
    piece_bytes={i for i in range(sp.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>',sp.id_to_piece(i))}
    if len(piece_bytes)!=256:raise RuntimeError(f'{label}: byte fallback not configured correctly')
    lone_id=sp.piece_to_id(ANCHOR)
    inj_ids={sp.piece_to_id(ANCHOR+t.replace(' ',ANCHOR)) for t in terms}
    counts=np.zeros(len(texts),dtype=np.int64)
    unknown=lone=byte=hits=0
    for i in range(0,len(texts),512):
        for j,ids in enumerate(sp.encode(texts[i:i+512],out_type=int)):
            counts[i+j]=len(ids)
            unknown+=ids.count(sp.unk_id())
            lone+=ids.count(lone_id)
            byte+=sum(k in piece_bytes for k in ids)
            hits+=sum(k in inj_ids for k in ids)
    m=np.array([len(s) for s in sp.encode(mesh,out_type=int)],dtype=np.int32)
    ml=np.array([len(s) for s in sp.encode([s.lower() for s in mesh],out_type=int)],dtype=np.int32)
    result={'fertility':float(counts.sum()/wc.sum()),'ascii_fertility':float(counts[asc].sum()/wc[asc].sum()),
      'non_ascii_fertility':float(counts[~asc].sum()/wc[~asc].sum()),'mesh':float(m.mean()),
      'mesh_lowercase':float(ml.mean()),'unknown_tokens':int(unknown),'byte_ids':int(byte),
      'lone_per_100_words':float(100*lone/wc.sum()),'symbol_pieces_kept':int(sum(sp.piece_to_id(ANCHOR+c)!=sp.unk_id() for c in SYMS)),
      'phrase_hits_per_1000_words':float(1000*hits/wc.sum()),'total_tokens':int(counts.sum())}
    print(f"{label:14} fert {result['fertility']:.6f} MeSH {result['mesh']:.4f} MeSH-lc {result['mesh_lowercase']:.4f} ASCII {result['ascii_fertility']:.6f} nonASCII {result['non_ascii_fertility']:.6f} lone {result['lone_per_100_words']:.2f} symbol {result['symbol_pieces_kept']}/13 byte {byte} unk {unknown}",flush=True)
    return result

results={'status':'running','evaluation':'EXPLORATORY previously examined held-out dataset; not independent final test',
 'training_sha256':training_sha,'base_sha256':base_sha,'eval_seed':SEED,'eval_docs':len(texts),
 'criteria':{'preferred_min_fertility_gain_pct':0.5,'preferred_max_mesh_regression_pct':0.5,
  'conditional_min_fertility_gain_pct':1.0,'conditional_max_mesh_regression_pct':1.0,
  'unknown_must_be_zero':True},'models':{}}
path=OUT/'results.json'
def save():
    p=OUT/'results.json.tmp';p.write_text(json.dumps(results,indent=2,ensure_ascii=False));os.replace(p,path)
results['models']['L']=score('L',spbase,[]);save()

# Same small-sample recipe as original Step 5. Only injected phrases change.
for label,terms in configs.items():
    fold=OUT/label;fold.mkdir(exist_ok=True)
    (fold/'terms.txt').write_text('\n'.join(terms)+'\n',encoding='utf-8')
    prefix=LOCAL/label
    model=fold/'tokenizer.model'
    metadata=fold/'manifest.json'
    expected={'training_sha256':training_sha,'base_sha256':base_sha,
              'terms_sha256':hashlib.sha256('\n'.join(terms).encode()).hexdigest(),
              'version':'hybrid100_screen_v1'}
    if model.exists():
        if not metadata.exists():raise RuntimeError(f'{label}: model exists without manifest')
        meta=json.loads(metadata.read_text())
        if any(meta.get(k)!=v for k,v in expected.items()) or meta.get('model_sha256')!=sha(model):
            raise RuntimeError(f'{label}: model provenance conflict. Refusing reuse.')
        print('REUSING verified',label,flush=True)
    else:
        print('\nTRAINING',label,'on historical Step-5 sample',flush=True)
        st=time.time()
        spm.SentencePieceTrainer.train(input=str(TRAIN),model_prefix=str(prefix),model_type='unigram',vocab_size=42000,
           character_coverage=0.9995,pad_id=0,unk_id=1,bos_id=-1,eos_id=-1,pad_piece='<pad>',unk_piece='<unk>',
           control_symbols=['<s>','</s>',*MARKERS],
           user_defined_symbols=[ANCHOR+t.replace(' ',ANCHOR) for t in terms],byte_fallback=True,
           input_sentence_size=1000000,shuffle_input_sentence=True,num_threads=os.cpu_count() or 4,
           train_extremely_large_corpus=True,minloglevel=2)
        print('TRAINED',label,'minutes',round((time.time()-st)/60,2),flush=True)
        localmodel=Path(str(prefix)+'.model');localvocab=Path(str(prefix)+'.vocab')
        tmp=pb.ModelProto();tmp.ParseFromString(localmodel.read_bytes())
        if len(tmp.pieces)!=42000 or not tmp.trainer_spec.byte_fallback or len(tmp.trainer_spec.user_defined_symbols)!=100:
            raise RuntimeError(f'{label}: trained tokenizer invalid')
        shutil.copy2(localmodel,model);shutil.copy2(localvocab,fold/'tokenizer.vocab')
        metadata.write_text(json.dumps({**expected,'model_sha256':sha(model)},indent=2))
    sp=spm.SentencePieceProcessor(model_file=str(model))
    if any(sp.piece_to_id(ANCHOR+t.replace(' ',ANCHOR))==sp.unk_id() for t in terms):
        raise RuntimeError(f'{label}: injected terms missing')
    for test in ['Baden-Württemberg Löffler & Smith ?', '≥ ≤ ± μg μM NF-κB']:
        ids=sp.encode(test,out_type=int)
        if sp.unk_id() in ids or sp.decode(ids)!=test:raise RuntimeError(f'{label}: smoke test failed: {test}')
    result=score(label,sp,terms)
    baseline=results['models']['L']
    gain=(1-result['fertility']/baseline['fertility'])*100
    meshreg=(result['mesh']/baseline['mesh']-1)*100
    result.update(fertility_gain_pct=gain,mesh_regression_pct=meshreg)
    result['preferred_pass']=gain>=0.5 and meshreg<=0.5 and result['unknown_tokens']==0
    result['conditional_pass']=gain>=1 and meshreg<1 and result['unknown_tokens']==0
    results['models'][label]=result;save()
    print('DECISION:',label,'gain',f'{gain:.3f}%','MeSH regression',f'{meshreg:+.3f}%',
          'preferred',result['preferred_pass'],'conditional',result['conditional_pass'],flush=True)
results['status']='complete';save()
print('\nFINAL COMPARISON')
for name,r in results['models'].items():
    print(name,'fert',round(r['fertility'],6),'MeSH',round(r['mesh'],4),'symbol',str(r['symbol_pieces_kept'])+'/13',
          'gain',round(r.get('fertility_gain_pct',0),3),'mesh_reg',round(r.get('mesh_regression_pct',0),3))
print('SAVED:',path)
print('HYBRID100 SCREEN COMPLETE',flush=True)
