"""Paper 1: evaluate existing frozen RANDOM100/FREQUENCY100 tokenizers on unchanged V4 corpus.
Reuse locked P3/P2/BioGPT per-document outcomes. Does not recompute or overwrite primary benchmark.
Run in Colab CPU after mounting Drive: %run /content/P3_PAPER1_EVALUATE_RANDOM_FREQUENCY_V1.py
"""
import csv, json, hashlib, os, sys, subprocess, importlib.util
from pathlib import Path
from datetime import datetime,timezone
if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','sentencepiece'])
if importlib.util.find_spec('numpy') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','-q','numpy'])
import sentencepiece as spm
import numpy as np
from sentencepiece import sentencepiece_model_pb2 as pb

ROOT=next((p for p in [Path('/content/gdrive_p3/MyDrive/TRANSFER/tokenizer_ready'),Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')] if (p/'HYBRID70_30_FULL/tokenizer.model').is_file()),None)
if ROOT is None:raise RuntimeError('Mount Google Drive; cannot locate verified HYBRID70_30_FULL model')
LOCKED=ROOT/'P3_PUBMED_RETROSPECTIVE_OCT20_26_V4_LOCKED'
DOC=LOCKED/'frozen_documents.jsonl'; LOCK=LOCKED/'frozen_manifest.json'; OLD=LOCKED/'per_document_counts.csv'; ORIGINAL=LOCKED/'independent_results.json'
AB=ROOT/'P3_PAPER1_FULL42K_SELECTION_ABLATIONS_V1'
OUT=AB/'POSTHOC_V4_EVAL_RANDOM_FREQUENCY_V1'
MARKERS=['<s>','</s>','<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
 return h.hexdigest()
def terms_hash(z):return hashlib.sha256('\n'.join(z).encode()).hexdigest()
def require(a,s):
 if not a:raise RuntimeError(s)

for p in [DOC,LOCK,OLD,ORIGINAL]:require(p.is_file(),f'Missing frozen benchmark asset: {p}')
lock=json.loads(LOCK.read_text(encoding='utf-8')); original=json.loads(ORIGINAL.read_text(encoding='utf-8'))
require(lock['status']=='FROZEN_NEVER_RETUNE','Unexpected lock status')
require(sha(DOC)==lock['data_sha256'],'Frozen test altered')
require(original['dataset_sha256']==sha(DOC) and original['counts_csv_sha256']==sha(OLD),'Original evaluation files altered or mismatched')
require(original['frozen_manifest_sha256']==sha(LOCK),'Frozen manifest changed since original scoring')
rows=[json.loads(line) for line in DOC.read_text(encoding='utf-8').splitlines() if line.strip()]
require(len(rows)==lock['num_documents']==2000,'Frozen cohort size changed')
base={}
with OLD.open(encoding='utf-8',newline='') as f:
 for row in csv.DictReader(f):
  key=(row['format'],row['pmid'])
  require(key not in base,'Duplicate per-document reference key')
  base[key]=row
require(len(base)==4000,'Reference per-document row count != 4000')

models={};model_provenance={}
for name in ['RANDOM100','FREQUENCY100']:
 folder=AB/name; path=folder/'tokenizer.model'; manifest=folder/'training_manifest.json'; terms_path=folder/'terms.txt'; selection=folder/'selection_manifest.json'
 for p in [path,manifest,terms_path,selection]:require(p.is_file(),f'Missing {name} file: {p}')
 m=json.loads(manifest.read_text());sel=json.loads(selection.read_text());terms=[line.strip() for line in terms_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
 require(len(terms)==len(set(terms))==100,f'{name}: invalid terms')
 require(m['model_sha256']==sha(path),f'{name}: model digest inconsistent')
 require(sel['terms_sha256']==m['terms_sha256']==terms_hash(terms),f'{name}: terms inconsistent')
 require(m['source_sha256']=='e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056',f'{name}: wrong source')
 proto=pb.ModelProto();proto.ParseFromString(path.read_bytes());s=proto.trainer_spec
 syms=['▁'+term.replace(' ','▁') for term in terms]
 require(len(proto.pieces)==s.vocab_size==42000 and s.model_type==1 and s.byte_fallback and abs(s.character_coverage-.9995)<1e-6,f'{name}: architecture mismatch')
 require(list(s.user_defined_symbols)==syms and all(q in s.control_symbols for q in MARKERS),f'{name}: symbols mismatch')
 require(tuple([s.pad_id,s.unk_id,s.bos_id,s.eos_id])==(0,1,-1,-1),f'{name}: trainer special IDs unexpected')
 sp=spm.SentencePieceProcessor(model_file=str(path));require(sp.get_piece_size()==42000 and sp.pad_id()==0 and sp.unk_id()==1,f'{name}: runtime mismatch')
 models[name]=sp;model_provenance[name]={'model_sha256':sha(path),'terms_sha256':terms_hash(terms),'training_manifest_sha256':sha(manifest),'selection_manifest_sha256':sha(selection)}
 print('VERIFIED',name,'model',sha(path))

formats={};perdoc=[]
RNG_SEED=20261028
for fi,(fmt,col) in enumerate([('raw_whitespace_collapsed','text_raw'),('moses_style','text_moses')]):
 words=np.asarray([len(r[col].split()) for r in rows],dtype=np.int64)
 require(np.all(words>0),'Empty frozen document')
 ref={}
 for name in ['P3_42K','P2_v2_42K','BioGPT_published']:
  ref[name]=np.asarray([int(base[(fmt,r['pmid'])][name]) for r in rows],dtype=np.int64)
  require(int(ref[name].sum())==original['formats'][fmt]['scores'][name]['tokens'],f'{fmt} old {name} totals no longer match')
 require(int(words.sum())==original['formats'][fmt]['n_words'],f'{fmt} denominator mismatch')
 new={}
 for name,sp in models.items():
  vals=np.zeros(len(rows),dtype=np.int64);unks=np.zeros(len(rows),dtype=np.int64)
  for start in range(0,len(rows),100):
   ids_list=sp.encode([r[col] for r in rows[start:start+100]],out_type=int)
   for j,ids in enumerate(ids_list,start):vals[j]=len(ids);unks[j]=ids.count(sp.unk_id())
  new[name]=vals
  require(int(unks.sum())==0,f'{name}: unexpected unknown IDs, inspect before reporting')
  print(fmt,name,'tokens',int(vals.sum()),'fertility',round(float(vals.sum()/words.sum()),6),'unknowns',int(unks.sum()),flush=True)
 allc={**ref,**new};rng=np.random.default_rng(RNG_SEED+fi)
 paired={}
 for name in new:
  for against in ['P3_42K','P2_v2_42K','BioGPT_published']:
   a=new[name];b=ref[against]
   draws=[]
   for _ in range(20):
    idx=rng.integers(0,len(rows),size=(100,len(rows)))
    aa=a[idx].sum(axis=1);bb=b[idx].sum(axis=1)
    draws.extend((100*(1-aa/bb)).tolist())
   delta=b-a
   paired[f'{name}_vs_{against}']={'pct_fewer_tokens_new_model':float(100*(1-a.sum()/b.sum())),'new_model_tokens_saved':int(delta.sum()),'ci_95pct':list(map(float,np.quantile(draws,[.025,.975]))),'new_model_wins':int(np.count_nonzero(delta>0)),'ties':int(np.count_nonzero(delta==0)),'new_model_losses':int(np.count_nonzero(delta<0))}
   print(f'  {name} vs {against}: {paired[f"{name}_vs_{against}"]["pct_fewer_tokens_new_model"]:+.4f}% 95%CI {paired[f"{name}_vs_{against}"]["ci_95pct"]}',flush=True)
 # Positive hybrid gain vs control is what paper's selection comparison requires
 for name in new:
  a=ref['P3_42K'];b=new[name];delta=b-a
  paired[f'P3_42K_vs_{name}']={'pct_fewer_tokens_P3':float(100*(1-a.sum()/b.sum())),'P3_tokens_saved':int(delta.sum()),'P3_wins':int(np.count_nonzero(delta>0)),'ties':int(np.count_nonzero(delta==0)),'P3_losses':int(np.count_nonzero(delta<0))}
  print('  P3 vs',name,':',f'{paired[f"P3_42K_vs_{name}"]["pct_fewer_tokens_P3"]:+.4f}%',flush=True)
 for i,r in enumerate(rows):
  perdoc.append({'format':fmt,'pmid':r['pmid'],'words':int(words[i]),**{name:int(v[i]) for name,v in allc.items()}})
 formats[fmt]={'words':int(words.sum()),'tokens':{name:int(x.sum()) for name,x in allc.items()},'fertility':{name:float(x.sum()/words.sum()) for name,x in allc.items()},'paired':paired}

report={'experiment':'P3_PAPER1_FULL42K_SELECTION_ABLATIONS_POSTHOC_V4_V1','created_utc':datetime.now(timezone.utc).isoformat(),'interpretation':'POST HOC: V4 reference P3-vs-BioGPT/P2 results were viewed before these ablations were evaluated. Do not call this an untouched confirmatory comparison of ablation strategies.','frozen_documents_sha256':sha(DOC),'frozen_manifest_sha256':sha(LOCK),'original_counts_sha256':sha(OLD),'control_models':model_provenance,'bootstrap_seed':RNG_SEED,'bootstrap_resamples':2000,'formats':formats}
OUT.mkdir(parents=True,exist_ok=True)
json_out=OUT/'ablation_results.json';csv_out=OUT/'per_document_counts_ablation.csv'
require(not json_out.exists() and not csv_out.exists(),f'Results already exist. Refusing to overwrite {OUT}; preserve first ablation run.')
with csv_out.open('x',encoding='utf-8',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(perdoc[0]));writer.writeheader();writer.writerows(perdoc)
report['ablation_counts_sha256']=sha(csv_out)
with json_out.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
print('\nPOST-HOC ABLATION EVALUATION COMPLETE')
print('SAVED:',json_out,csv_out)
