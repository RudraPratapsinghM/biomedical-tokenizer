"""Paper 1: full-corpus, fresh SentencePiece 42K SAVED100 and EBM100 controls.
Colab CPU High-RAM: upload then %run /content/P3_PAPER1_FULL42K_SAVED100_EBM100_COLAB.py
Modes: P3_ABLATION_MODE=all (default), preflight, train.
Preflight freezes both lists and validates provenance; train reuses frozen lists.
No evaluation, no changes to P3, P2 or previous ablation results.
"""
import os, sys, re, json, hashlib, shutil, time, subprocess, importlib.util
from pathlib import Path
from datetime import datetime, timezone

MODE=os.environ.get('P3_ABLATION_MODE','all').strip().lower()
if MODE not in ('all','preflight','train'): raise ValueError('MODE must be all/preflight/train')

def ensure_mount():
    candidates=[Path('/content/gdrive_p3/MyDrive/TRANSFER/tokenizer_ready'),Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')]
    root=next((p for p in candidates if (p/'HYBRID70_30_FULL/tokenizer.model').is_file()),None)
    if root:print('Using existing Drive:',root,flush=True);return root
    from google.colab import drive
    for mount in ('/content/gdrive_p3','/content/drive'):
        mp=Path(mount)
        if mp.exists() and any(mp.iterdir()) and not os.path.ismount(mount):
            print('Skipping nonempty unmounted path:',mount,flush=True);continue
        try:
            drive.mount(mount)
        except (ValueError,RuntimeError) as e:
            print('Mount attempt failed:',mount,str(e),flush=True);continue
        test=Path(mount)/'MyDrive/TRANSFER/tokenizer_ready'
        if (test/'HYBRID70_30_FULL/tokenizer.model').is_file():return test
    raise RuntimeError('Could not find correct Drive; confirm account and P3 model. No training started.')
ROOT=ensure_mount()
if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','sentencepiece'])
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

SOURCE=ROOT/'corpus_train_sample_mixed_with_wiki.txt'
BASE=ROOT/'P2_v2_tokenizer/tokenizer.model'
P3=ROOT/'HYBRID70_30_FULL/tokenizer.model'
PHRASES=ROOT/'HYBRID70_30_FULL/approved_100_terms.txt'
SAVED=ROOT/'STEP5_multiword_injection/SAVED_top100_terms.txt'
EBM=ROOT/'STEP5_multiword_injection/EBM_top100_terms.txt'
OUT=ROOT/'P3_PAPER1_FULL42K_SELECTION_ABLATIONS_V1'
WORK=Path('/content/P3_PAPER1_FULL42K_ABLATION_WORK')
TRAIN=WORK/'train_markers_removed.txt'
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
RX=re.compile('|'.join(map(re.escape,MARKERS)))
RAW_SHA='e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
CLEAN_SHA='dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
P3_TERMS_SHA='788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'

def sha_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_terms(p):return [x.strip() for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def terms_sha(t):return hashlib.sha256('\n'.join(t).encode('utf-8')).hexdigest()

def write_immutable(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=content:raise RuntimeError('Existing frozen file differs: '+str(path))
    else:
        with path.open('xb') as f:f.write(content)

def write_json_immutable(p,obj):
    write_immutable(p,(json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True)+'\n').encode('utf-8'))

for p in (SOURCE,BASE,P3,PHRASES,SAVED,EBM):
    if not p.is_file():raise FileNotFoundError('Required source missing: '+str(p))
if terms_sha(load_terms(PHRASES))!=P3_TERMS_SHA:raise RuntimeError('P3 phrase list hash mismatch')
plain=pb.ModelProto();plain.ParseFromString(BASE.read_bytes());ps=plain.trainer_spec
if not (len(plain.pieces)==42000 and ps.vocab_size==42000 and ps.model_type==1 and ps.byte_fallback
        and abs(ps.character_coverage-.9995)<1e-6 and ps.seed_sentencepiece_size==1000000
        and abs(ps.shrinking_factor-.75)<1e-6 and len(ps.user_defined_symbols)==0
        and (ps.pad_id,ps.unk_id,ps.bos_id,ps.eos_id)==(0,1,-1,-1)):
    raise RuntimeError('Plain baseline recipe mismatch')
reference=pb.ModelProto();reference.ParseFromString(P3.read_bytes())
if len(reference.pieces)!=42000 or reference.trainer_spec.model_type!=1:
    raise RuntimeError('P3 model mismatch')
print('VERIFIED P2 recipe, P3 model and 100-term hash.',flush=True)

controls={'SAVED100':load_terms(SAVED),'EBM100':load_terms(EBM)}
for name,terms in controls.items():
    if len(terms)!=100 or len(set(terms))!=100 or any(len(t.split())<2 for t in terms):
        raise RuntimeError(f'{name} must contain 100 distinct multiword phrases')
    folder=OUT/name
    write_immutable(folder/'terms.txt',('\n'.join(terms)+'\n').encode('utf-8'))
    write_json_immutable(folder/'selection_manifest.json',{
        'control':name,'version':'P3_PAPER1_FULL42K_SELECTION_ABLATIONS_V1',
        'selection_method':'Original P2 STEP5 '+name+' frozen ranking, top 100 (no adjustments)',
        'original_ranking_path':str(SAVED if name=='SAVED100' else EBM),
        'original_ranking_sha256':sha_file(SAVED if name=='SAVED100' else EBM),
        'terms_count':100,'terms_sha256':terms_sha(terms),
        'source_sha256':RAW_SHA,'marker_free_sha256':CLEAN_SHA,
        'plain_model_sha256':sha_file(BASE),'p3_model_sha256':sha_file(P3),
        'p3_terms_sha256':P3_TERMS_SHA,
        'training_recipe':'Fresh SentencePiece Unigram 42000 with 100 anchored user-defined symbols; same training corpus/settings as P3'} )
    print('FROZEN',name,'terms hash',terms_sha(terms),'first five',terms[:5],flush=True)
print('Frozen selection manifests at:',OUT,flush=True)
if MODE=='preflight':print('PREFLIGHT COMPLETE. No training performed.');raise SystemExit(0)

# Prepare the exact existing full-corpus normalized input; preserve it on reruns.
WORK.mkdir(parents=True,exist_ok=True)
if TRAIN.exists():
    if sha_file(TRAIN)!=CLEAN_SHA:raise RuntimeError('Cached marker-free corpus hash differs; refusing to train')
    print('REUSED validated marker-free local corpus',flush=True)
else:
    tmp=TRAIN.with_suffix('.partial')
    if tmp.exists():print('Removing partial *local* preparation file; frozen source unchanged',flush=True);tmp.unlink()
    rawhash=hashlib.sha256();cleanhash=hashlib.sha256();n=0
    with SOURCE.open('rb') as fin,tmp.open('wb') as fout:
        for raw in fin:
            rawhash.update(raw)
            line=' '.join(RX.sub(' ',raw.decode('utf-8',errors='replace')).split())
            if line:
                b=(line+'\n').encode('utf-8');fout.write(b);cleanhash.update(b);n+=1
                if n%400000==0:print('Prepared',n,'lines',flush=True)
    if (rawhash.hexdigest(),cleanhash.hexdigest(),n)!=(RAW_SHA,CLEAN_SHA,1946904):
        tmp.unlink(missing_ok=True);raise RuntimeError('TRAINING CORPUS HASH/COUNT MISMATCH')
    tmp.rename(TRAIN)
print('VERIFIED marker-free corpus SHA256:',CLEAN_SHA,flush=True)


def validate_model(modelpath,expected_syms):
    z=pb.ModelProto();z.ParseFromString(modelpath.read_bytes());s=z.trainer_spec
    tests={
        '42K unigram':len(z.pieces)==42000 and s.vocab_size==42000 and s.model_type==1,
        'byte fallback':s.byte_fallback,
        'coverage':abs(s.character_coverage-.9995)<1e-6,
        'seed':s.seed_sentencepiece_size==1000000,
        'shrink':abs(s.shrinking_factor-.75)<1e-6,
        'trainer IDs':(s.pad_id,s.unk_id,s.bos_id,s.eos_id)==(0,1,-1,-1),
        'user symbols exact':list(s.user_defined_symbols)==expected_syms,
        'control symbols':all(x in s.control_symbols for x in ['<s>','</s>',*MARKERS]),
    }
    sp=spm.SentencePieceProcessor(model_file=str(modelpath))
    tests['runtime PAD UNK']=(sp.pad_id(),sp.unk_id())==(0,1)
    tests['runtime size']=sp.get_piece_size()==42000
    if not all(tests.values()):raise RuntimeError('Invalid trained model: '+str(modelpath)+' '+str(tests))
    return tests

for name,terms in controls.items():
    folder=OUT/name
    path=folder/'tokenizer.model';vocab_out=folder/'tokenizer.vocab';manifest=folder/'training_manifest.json'
    frozen=json.loads((folder/'selection_manifest.json').read_text(encoding='utf-8'))
    if frozen['terms_sha256']!=terms_sha(terms) or frozen['plain_model_sha256']!=sha_file(BASE) or frozen['p3_model_sha256']!=sha_file(P3):
        raise RuntimeError('Frozen selection provenance differs for '+name)
    syms=['▁'+t.replace(' ','▁') for t in terms]
    localprefix=WORK/name.lower()
    generated=Path(str(localprefix)+'.model');generated_vocab=Path(str(localprefix)+'.vocab')
    if manifest.exists():
        m=json.loads(manifest.read_text())
        if not path.is_file() or m.get('model_sha256')!=sha_file(path) or m.get('terms_sha256')!=terms_sha(terms):
            raise RuntimeError('Existing manifest/model conflict: '+name)
        validate_model(path,syms)
        print('REUSED provenance-verified completed model:',name,sha_file(path),flush=True)
        continue
    if path.exists():
        # Possible interrupted save: recover ONLY if it agrees with local validated model.
        validate_model(path,syms)
        if generated.exists() and sha_file(path)!=sha_file(generated):
            raise RuntimeError('Drive/local model conflict; manual investigation required: '+name)
        if not vocab_out.exists() and generated_vocab.is_file():shutil.copy2(generated_vocab,vocab_out)
        elapsed=None
        print('Recovering validated Drive model without a manifest:',name,flush=True)
    else:
        if generated.exists() and generated_vocab.exists():
            validate_model(generated,syms)
            print('RECOVERED completed local trainer output:',name,flush=True)
            elapsed=None
        else:
            if generated.exists() or generated_vocab.exists():
                raise RuntimeError('Partial local trainer outputs detected for '+name+'; inspect before rerun: '+str(generated))
            print('TRAINING',name,'on frozen corpus (full-size CPU run).',flush=True)
            started=time.monotonic()
            spm.SentencePieceTrainer.train(
                input=str(TRAIN),model_prefix=str(localprefix),model_type='unigram',
                vocab_size=42000,character_coverage=.9995,
                pad_id=0,unk_id=1,bos_id=-1,eos_id=-1,pad_piece='<pad>',unk_piece='<unk>',
                control_symbols=['<s>','</s>',*MARKERS],user_defined_symbols=syms,
                byte_fallback=True,input_sentence_size=5000000,shuffle_input_sentence=True,
                num_threads=os.cpu_count() or 4,train_extremely_large_corpus=True,minloglevel=2)
            elapsed=round((time.monotonic()-started)/60,3)
            validate_model(generated,syms)
        shutil.copy2(generated,path)
        if not vocab_out.exists():shutil.copy2(generated_vocab,vocab_out)
    validate_model(path,syms)
    saved_sha=sha_file(path)
    write_json_immutable(manifest,{
        'control':name,'terms_sha256':terms_sha(terms),
        'source_sha256':RAW_SHA,'marker_free_sha256':CLEAN_SHA,
        'plain_model_sha256':sha_file(BASE),'p3_model_sha256':sha_file(P3),
        'model_sha256':saved_sha,'training_minutes':elapsed,
        'config':'same P3 full 42K training arguments except selected 100 symbols',
        'completed_utc':datetime.now(timezone.utc).isoformat(),
        'recovery_note':'validated existing output' if elapsed is None else None,
    })
    print('COMPLETED',name,'SHA256',saved_sha,'SAVED TO',path,flush=True)

print('\nPAPER 1 SAVED100/EBM100 FULL-CORPUS TRAINING COMPLETE')
print('Models and manifests:',OUT)
print('No evaluation performed. P3 and existing reference results unchanged.')
