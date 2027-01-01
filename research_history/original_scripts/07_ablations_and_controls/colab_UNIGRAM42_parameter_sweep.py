# Controlled SentencePiece Unigram parameter sweep — Google Colab CPU + High-RAM.
# Frozen PubMed+Wikipedia corpus. No changes to injection, corpus, coverage, or vocabulary.
# Two sequential experiments. Each completed model is checkpointed on Drive and reused safely.
import sys, subprocess, importlib.util
if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','sentencepiece'])
import csv, hashlib, json, os, re, shutil, time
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
SOURCE = ROOT/'corpus_train_sample_mixed_with_wiki.txt'
BASE = ROOT/'P2_v2_tokenizer/tokenizer.model'
HELD = ROOT/'full_corpus_heldout.txt'
MESH = ROOT/'mesh_full_descriptors.tsv'
OUT = ROOT/'UNIGRAM42_PARAMETER_SWEEP'
LOCAL = Path('/content/unigram42_sweep_work')
MARKERS = ['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MR = re.compile('|'.join(map(re.escape,MARKERS)))
# Test candidate-search breadth, then pruning. DO NOT revise the pass rule after seeing results.
VARIANTS = [
    ('seed_2m', {'seed_sentencepiece_size': 2000000}),
    ('shrink_06', {'shrinking_factor': 0.6}),
]
# P2_v2 uses default seed_sentencepiece_size and shrinking_factor (verified from its model).
DEV_STRIDE = 10  # exploratory, previously inspected heldout; NOT an independent final test
MIN_GAIN_PCT = 0.10
EXPECTED_SOURCE_SHA = 'e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
EXPECTED_CLEAN_SHA = 'dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
for p in (SOURCE,BASE,HELD,MESH):
    if not p.is_file(): raise FileNotFoundError(str(p))
OUT.mkdir(parents=True,exist_ok=True)
LOCAL.mkdir(parents=True,exist_ok=True)

bp=pb.ModelProto();bp.ParseFromString(BASE.read_bytes());bs=bp.trainer_spec
assert bs.model_type==1 and bs.vocab_size==42000 and bs.byte_fallback
assert abs(bs.character_coverage-0.9995)<1e-5
assert not bs.user_defined_symbols and all(m in bs.control_symbols for m in MARKERS)
print('BASELINE', 'seed_sentencepiece_size=',bs.seed_sentencepiece_size,
      'shrinking_factor=',bs.shrinking_factor, flush=True)
# Fail if settings assumed as defaults have actually been customized in the baseline.
assert bs.seed_sentencepiece_size == 1000000, 'Baseline seed setting unexpected; stop.'
assert abs(bs.shrinking_factor-0.75)<1e-5, 'Baseline shrink setting unexpected; stop.'

# Regenerate verified temporary training input, not a stale /content copy.
TRAIN = LOCAL/'marker_free.txt'
h1=hashlib.sha256();h2=hashlib.sha256();n=0
with SOURCE.open('rb') as src, TRAIN.open('wb') as dest:
    for raw in src:
        h1.update(raw)
        line=' '.join(MR.sub(' ',raw.decode('utf-8',errors='replace')).split())
        if not line:continue
        b=(line+'\n').encode('utf-8')
        dest.write(b);h2.update(b);n+=1
        if n%400000==0:print('Prepared',f'{n:,}','lines',flush=True)
source_hash=h1.hexdigest();train_hash=h2.hexdigest()
print('Training lines:',n,'SOURCE SHA:',source_hash,'MARKER-FREE SHA:',train_hash,flush=True)
if source_hash != EXPECTED_SOURCE_SHA or train_hash != EXPECTED_CLEAN_SHA:
    raise RuntimeError('Frozen source hash mismatch. Refusing to train from changed data.')

# Use matching 20,063-document exploratory evaluation and external MeSH list.
texts=[];wc=[];ascii_flags=[]
with HELD.open('r',encoding='utf-8') as f:
    for index,line in enumerate(f):
        if index%DEV_STRIDE: continue
        s=' '.join(MR.sub(' ',line).split())
        if s:
            texts.append(s);wc.append(len(s.split()));ascii_flags.append(s.isascii())
with MESH.open('r',encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f,delimiter='\t')
    if not {'deinverted_variant','original_term'}.intersection(rd.fieldnames or []):
        raise ValueError('Unexpected MeSH columns: '+str(rd.fieldnames))
    mesh=[(row.get('deinverted_variant') or row.get('original_term') or '').strip() for row in rd]
mesh=[m for m in mesh if m]
print('EXPLORATORY:',len(texts),'documents,',len(mesh),'MeSH terms',flush=True)
ww=np.asarray(wc,dtype=np.int64);aa=np.asarray(ascii_flags,dtype=bool)

def measure(label,model):
    piece_byte_ids={j for j in range(model.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>', model.id_to_piece(j))}
    assert len(piece_byte_ids)==256
    all_counts=np.empty(len(texts),dtype=np.int64)
    unknown=byte_count=0
    for i in range(0,len(texts),512):
        for j,seq in enumerate(model.encode(texts[i:i+512],out_type=int)):
            all_counts[i+j]=len(seq)
            unknown+=seq.count(model.unk_id())
            byte_count+=sum(t in piece_byte_ids for t in seq)
    mesh_counts=np.array([len(ids) for ids in model.encode(mesh,out_type=int)],dtype=np.int64)
    mesh_lc_counts=np.array([len(ids) for ids in model.encode([m.lower() for m in mesh],out_type=int)],dtype=np.int64)
    result={'fertility':float(all_counts.sum()/ww.sum()),
            'ASCII':float(all_counts[aa].sum()/ww[aa].sum()),
            'nonASCII':float(all_counts[~aa].sum()/ww[~aa].sum()),
            'MeSH':float(mesh_counts.mean()),'MeSH_lower':float(mesh_lc_counts.mean()),
            'unknown':int(unknown),'byte_IDs':int(byte_count),
            'total_tokens':int(all_counts.sum())}
    print(f"{label}: fert {result['fertility']:.6f} ASCII {result['ASCII']:.6f} nonASCII {result['nonASCII']:.6f} MeSH {result['MeSH']:.4f} MeSH-lc {result['MeSH_lower']:.4f} unk {unknown} byte {byte_count}",flush=True)
    return result

baseline=spm.SentencePieceProcessor(model_file=str(BASE))
baseline_result=measure('P2_v2',baseline)
results={'experiment':'Unigram 42K parameter sweep','evaluation':'EXPLORATORY, reused previously inspected held-out; NOT locked final test',
         'source_sha256':source_hash,'marker_free_sha256':train_hash,
         'threshold_pct':MIN_GAIN_PCT,'baseline':baseline_result,'variants':{},'status':'in_progress'}
report_path=OUT/'sweep_results.json'
report_path.write_text(json.dumps(results,indent=2))

for name,change in VARIANTS:
    sub=OUT/name;sub.mkdir(exist_ok=True)
    mp=sub/'tokenizer.model';vp=sub/'tokenizer.vocab';info=sub/'build_info.json'
    expected={'source_sha256':source_hash,'marker_free_sha256':train_hash,'name':name,
              'changed_params':change,'base_sha256':hashlib.sha256(BASE.read_bytes()).hexdigest()}
    if mp.exists():
        if not info.is_file():raise RuntimeError(f'{name}: model exists without manifest; refusing unsafe reuse')
        stored=json.loads(info.read_text())
        if any(stored.get(k)!=v for k,v in expected.items()):
            raise RuntimeError(f'{name}: existing model provenance mismatch')
        if hashlib.sha256(mp.read_bytes()).hexdigest()!=stored.get('model_sha256'):
            raise RuntimeError(f'{name}: stored model hash mismatch')
        print('REUSING validated model:',name,flush=True)
    else:
        prefix=LOCAL/name
        for ext in ('.model','.vocab'):
            pp=Path(str(prefix)+ext)
            if pp.exists():pp.unlink()
        kwargs=dict(input=str(TRAIN),model_prefix=str(prefix),model_type='unigram',vocab_size=42000,
                    character_coverage=.9995,pad_id=0,unk_id=1,bos_id=-1,eos_id=-1,
                    pad_piece='<pad>',unk_piece='<unk>',control_symbols='<s>,</s>,'+','.join(MARKERS),
                    byte_fallback=True,input_sentence_size=5000000,shuffle_input_sentence=True,
                    num_threads=os.cpu_count() or 4,train_extremely_large_corpus=True)
        kwargs.update(change)
        print('\nTRAINING',name,change,flush=True);start=time.time()
        spm.SentencePieceTrainer.train(**kwargs)
        print('Finished',name,'in',round((time.time()-start)/60,1),'min',flush=True)
        local_mp=Path(str(prefix)+'.model');local_vp=Path(str(prefix)+'.vocab')
        cand=pb.ModelProto();cand.ParseFromString(local_mp.read_bytes())
        assert len(cand.pieces)==42000 and cand.trainer_spec.model_type==1
        assert cand.trainer_spec.byte_fallback and not cand.trainer_spec.user_defined_symbols
        assert all(m in cand.trainer_spec.control_symbols for m in MARKERS)
        for k,v in change.items():
            observed=getattr(cand.trainer_spec,k)
            assert abs(observed-v)<1e-4,f'{name}: {k} mismatch: {observed} != {v}'
        shutil.copy2(local_mp,mp);shutil.copy2(local_vp,vp)
        info.write_text(json.dumps({**expected,'model_sha256':hashlib.sha256(mp.read_bytes()).hexdigest()},indent=2))
    sp=spm.SentencePieceProcessor(model_file=str(mp))
    assert sp.get_piece_size()==42000
    assert len({sp.piece_to_id(m) for m in MARKERS})==8
    for sample in ['Baden-Württemberg Löffler & Smith ?', '≥ ≤ ± μg μM NF-κB', 'Russian: Привет мир']:
        token_ids=sp.encode(sample,out_type=int)
        assert sp.unk_id() not in token_ids
        assert sp.decode(token_ids)==sample, f'Round trip failed on {sample!r}'
    if (ROOT/'P2_v2_tokenizer/manual_encode_wrapper.py').exists():
        shutil.copy2(ROOT/'P2_v2_tokenizer/manual_encode_wrapper.py',sub/'manual_encode_wrapper.py')
    trial=measure(name,sp)
    improvement=100*(1-trial['fertility']/baseline_result['fertility'])
    mesh_ok=trial['MeSH']<=baseline_result['MeSH']
    passed=(improvement>=MIN_GAIN_PCT and mesh_ok and trial['unknown']==0)
    trial.update({'fertility_improvement_pct':improvement,'mesh_no_worse':mesh_ok,'pass':passed})
    results['variants'][name]=trial
    report_path.write_text(json.dumps(results,indent=2))
    print('PASS RULE:',name,'PASS' if passed else 'FAIL',f'fertility gain={improvement:+.3f}%',flush=True)

results['status']='completed'
report_path.write_text(json.dumps(results,indent=2))
print('\n=== FINAL EXPLORATORY SWEEP ===')
for name,r in [('P2_v2',baseline_result)]+list(results['variants'].items()):
    print(f"{name:12} fertility {r['fertility']:.6f} MeSH {r['MeSH']:.4f} MeSH-lc {r['MeSH_lower']:.4f}",flush=True)
print('SAVED:',report_path)
print('UNIGRAM42 PARAMETER SWEEP COMPLETE',flush=True)
