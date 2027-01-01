# P2_v2 / BioGPT / tok_0 loss map. No training and no corpus changes.
# Run as an entire file in Google Colab: %run /content/colab_STEP3_BioGPT_LOSS_MAP.py
# Full doc comparison is exact on the marker-stripped input; word diagnostics are ISOLATED-word probes.
import os, sys, subprocess, importlib.util, csv, json, re, time, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
for pkg,mod in [('sentencepiece','sentencepiece'),('transformers','transformers'),('numpy','numpy')]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])
import numpy as np
import sentencepiece as spm
from transformers import AutoTokenizer
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

BASE = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
SOURCE = BASE/'full_corpus_heldout.txt'
FRESH = BASE/'pubmed_2026_eval_sample.tsv'
P2_MODEL = BASE/'P2_v2_tokenizer/tokenizer.model'
T0_MODEL = BASE/'mixed_sample_models/tokenizer_0/tokenizer.model'
OUT = BASE/'STEP3_BIOGPT_LOSS_MAP'
OUT.mkdir(parents=True,exist_ok=True)
QUICK = False                   # True = first 5,000 documents; False = all 200,621
LIMIT = 5000 if QUICK else None
CHUNK_DOCS = 512               # each chunk saved independently, resuming after disconnection
WORD_PROBE_DOCS = 12000        # representative evenly spaced doc sample, not a second full corpus pass
MAX_WORD_TYPES = 30000         # cap isolated-word vocabulary probes to keep runtime bounded
TOP_N = 200                    # output 200 worst/best documents and words
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MARK_RE=re.compile('|'.join(map(re.escape,MARKERS)))
VERSION='P2_LOSSMAP_2026_10_25_V1'
for p in (SOURCE,FRESH,P2_MODEL,T0_MODEL):
    if not p.is_file(): raise FileNotFoundError(f'Missing required input: {p}')

def canon(s):
    return ' '.join(MARK_RE.sub(' ',s).split())

def identity(p):
    st=p.stat()
    return {'path':str(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns}

def save_json_atomic(p,obj):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    os.replace(temp,p)

def to_csv(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

print('Loading tokenizers...',flush=True)
p2=spm.SentencePieceProcessor(model_file=str(P2_MODEL))
t0=spm.SentencePieceProcessor(model_file=str(T0_MODEL))
bio=AutoTokenizer.from_pretrained('microsoft/biogpt',use_fast=True)
assert p2.get_piece_size()==42000
print('Loaded: P2_v2, tok_0, BioGPT. P2 vocab:',p2.get_piece_size(),flush=True)

print('Reading marker-stripped held-out documents...',flush=True)
docs=[]
with SOURCE.open('r',encoding='utf-8') as f:
    for line in f:
        if line.strip():
            txt=canon(line)
            if txt:docs.append(txt)
            if LIMIT is not None and len(docs)>=LIMIT:break
if len(docs)<1000:raise RuntimeError('Held-out data unexpectedly short.')
print(f'Loaded {len(docs):,} documents.',flush=True)

# A chunk is valid only if the corpus/model/config input identities match.
run = OUT/('quick' if QUICK else 'full')
chunks=run/'chunks';chunks.mkdir(parents=True,exist_ok=True)
settings={'version':VERSION,'quick':QUICK,'corpus':identity(SOURCE),'p2':identity(P2_MODEL),
          'tok0':identity(T0_MODEL),'biogpt_repo':'microsoft/biogpt',
          'bio_class':type(bio).__name__,'bio_vocab':len(bio),'doc_count':len(docs),'chunk_docs':CHUNK_DOCS}
# Checks file timestamps/size; does not detect changed HF revision, so pin revision for archival work.
key=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
metadata=run/'run_metadata.json'
if metadata.exists() and json.loads(metadata.read_text(encoding='utf8')).get('key')!=key:
    raise RuntimeError(f'Existing cached run uses different files/settings. Use new output folder or archive {run} first.')
save_json_atomic(metadata,{'key':key,**settings})

def batch_count(lines):
    # No additional special tokens / padding / truncation. All IDs counted.
    a=p2.encode(lines,out_type=int)
    b=bio(lines,add_special_tokens=False,padding=False,truncation=False,
          return_attention_mask=False)['input_ids']
    c=t0.encode(lines,out_type=int)
    return (np.asarray([len(x) for x in a],dtype=np.int32),
            np.asarray([len(x) for x in b],dtype=np.int32),
            np.asarray([len(x) for x in c],dtype=np.int32),
            np.asarray([sum(v==p2.unk_id() for v in x) for x in a],dtype=np.int32),
            np.asarray([sum(v==bio.unk_token_id for v in x) for x in b],dtype=np.int32),
            np.asarray([sum(v==t0.unk_id() for v in x) for x in c],dtype=np.int32))

N=len(docs)
p2counts=np.empty(N,dtype=np.int32);biocounts=np.empty(N,dtype=np.int32);t0counts=np.empty(N,dtype=np.int32)
p2unks=np.empty(N,dtype=np.int32);biounks=np.empty(N,dtype=np.int32);t0unks=np.empty(N,dtype=np.int32)
print('Counting exact document-level tokens with resumable chunk files...',flush=True)
t0clock=time.time()
for start in range(0,N,CHUNK_DOCS):
    end=min(start+CHUNK_DOCS,N)
    fn=chunks/f'docs_{start:07d}_{end:07d}.npz'
    if fn.is_file():
        z=np.load(fn,allow_pickle=False)
        if z['data'].shape!=(6,end-start):raise RuntimeError('Malformed cache: '+str(fn))
        batch=z['data']
    else:
        batch=np.stack(batch_count(docs[start:end]))
        tmp=fn.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,data=batch)
        os.replace(tmp,fn)
    for target, values in zip((p2counts,biocounts,t0counts,p2unks,biounks,t0unks),batch):
        target[start:end]=values
    if start==0 or (start//CHUNK_DOCS)%20==0 or end==N:
        print(f'  {end:,}/{N:,} docs, elapsed {(time.time()-t0clock)/60:.1f} min',flush=True)

words=np.asarray([len(x.split()) for x in docs],dtype=np.int32)
delta=p2counts.astype(np.int64)-biocounts.astype(np.int64)
delta_t0=p2counts.astype(np.int64)-t0counts.astype(np.int64)

def fert(v):return float(v.sum()/words.sum())
summary={'version':VERSION,'docs':N,'words':int(words.sum()),'tokenizers':{
    'P2_v2':{'tokens':int(p2counts.sum()),'fertility':fert(p2counts),'unknown':int(p2unks.sum())},
    'BioGPT':{'tokens':int(biocounts.sum()),'fertility':fert(biocounts),'unknown':int(biounks.sum())},
    'tok_0':{'tokens':int(t0counts.sum()),'fertility':fert(t0counts),'unknown':int(t0unks.sum())}},
    'p2_minus_biogpt_tokens':int(delta.sum()),
    'p2_minus_tok0_tokens':int(delta_t0.sum()),
    'p2_worse_docs':int((delta>0).sum()),'p2_better_docs':int((delta<0).sum()),'equal_docs':int((delta==0).sum()),
    'doc_fertility_measure':'sum of all token ids / sum of marker-stripped whitespace words'}
summary['p2_vs_biogpt_pct']=(p2counts.sum()/biocounts.sum()-1)*100
save_json_atomic(run/'summary.json',summary)
print('Exact held-out P2_v2 / BioGPT:',summary['tokenizers']['P2_v2']['fertility'],
      summary['tokenizers']['BioGPT']['fertility'],f"({summary['p2_vs_biogpt_pct']:+.3f}%)",flush=True)

# Top documents are ranked by absolute wasted tokens, not by % on tiny documents.
def docrow(i):
    return {'document_index_zero_based':int(i),'whitespace_words':int(words[i]),
      'p2_tokens':int(p2counts[i]),'biogpt_tokens':int(biocounts[i]),'tok0_tokens':int(t0counts[i]),
      'p2_minus_biogpt':int(delta[i]),'p2_minus_tok0':int(delta_t0[i]),
      'p2_unk':int(p2unks[i]),'biogpt_unk':int(biounks[i]),'tok0_unk':int(t0unks[i]),
      'text_excerpt':docs[i][:450]}
fields=list(docrow(0))
worst=np.argsort(-delta,kind='stable')[:TOP_N]
best=np.argsort(delta,kind='stable')[:TOP_N]
to_csv(run/'top_200_P2_worse_documents.csv',[docrow(int(i)) for i in worst],fields)
to_csv(run/'top_200_P2_better_documents.csv',[docrow(int(i)) for i in best],fields)

# Documents grouped by surface features; groups overlap, intentionally.
PATTERNS={
  'contains_digit':re.compile(r'\d'),
  'contains_percent':re.compile('%'),
  'contains_math_symbols':re.compile(r'[±≤≥<>+=]'),
  'contains_slash':re.compile('/'),
  'contains_hyphen':re.compile(r'[-‐‑–—]'),
  'contains_nonascii':re.compile(r'[^\x00-\x7f]'),
  'contains_parentheses':re.compile(r'[()]'),
  'contains_brackets':re.compile(r'[\[\]]'),
}
category_rows=[]
for name,rx in PATTERNS.items():
    mask=np.fromiter((bool(rx.search(x)) for x in docs),dtype=bool,count=N)
    if mask.sum()==0:continue
    d=int(delta[mask].sum());v=int(biocounts[mask].sum())
    category_rows.append({'feature':name,'documents':int(mask.sum()),'P2_tokens':int(p2counts[mask].sum()),
      'BioGPT_tokens':v,'P2_minus_BioGPT':d,
      'P2_vs_BioGPT_pct':100*d/v if v else 0,
      'warning':'Overlapping document groups: do not sum category contributions.'})
to_csv(run/'document_feature_groups.csv',category_rows,list(category_rows[0]))

# Probe individual whitespace-delimited words OUTSIDE their sentence context.
# Never add these isolated-token deltas and present them as an explanation of document token differences.
print('Probing isolated word forms (diagnostic only; not an additive attribution)...',flush=True)
if N<=WORD_PROBE_DOCS:sample_idxs=np.arange(N)
else:sample_idxs=np.unique(np.linspace(0,N-1,WORD_PROBE_DOCS,dtype=np.int64))
frequencies=Counter()
for idx in sample_idxs:
    frequencies.update(docs[int(idx)].split())
# Exclude one-off forms and cap to most common forms.
candidates=[w for w,n in frequencies.most_common() if n>=2][:MAX_WORD_TYPES]
word_rows=[]
for j in range(0,len(candidates),512):
    batch=candidates[j:j+512]
    aa,bb,cc,au,bu,cu=batch_count(batch)
    for w,x,y,z,ux,uy,uz in zip(batch,aa,bb,cc,au,bu,cu):
        n=frequencies[w]
        word_rows.append({'form':w,'sample_occurrences':n,'P2_isolated_pieces':int(x),
          'BioGPT_isolated_pieces':int(y),'tok0_isolated_pieces':int(z),
          'isolated_P2_minus_BioGPT':int(x-y),'isolated_P2_minus_tok0':int(x-z),
          'estimated_isolated_excess':int(n*(x-y)),
          'P2_unknown':int(ux),'BioGPT_unknown':int(uy),'tok0_unknown':int(uz)})
    if j==0 or (j//512)%20==0:
        print(f'  isolated forms {min(j+512,len(candidates)):,}/{len(candidates):,}',flush=True)
if word_rows:
    cols=list(word_rows[0])
    to_csv(run/'isolated_word_probes_all.csv',word_rows,cols)
    to_csv(run/'isolated_words_P2_worse_top200.csv',sorted(word_rows,key=lambda r:r['estimated_isolated_excess'],reverse=True)[:TOP_N],cols)
    to_csv(run/'isolated_words_P2_better_top200.csv',sorted(word_rows,key=lambda r:r['estimated_isolated_excess'])[:TOP_N],cols)

# On a few worst documents, show token-piece strings for directly inspectable differences.
examples=[]
for ix in worst[:12]:
    idx=int(ix);s=docs[idx]
    examples.append({'document_index':idx,'p2_minus_biogpt':int(delta[idx]),'text':s[:3000],
      'P2_pieces':p2.encode(s,out_type=str)[:350],
      'BioGPT_tokens':bio.convert_ids_to_tokens(bio(s,add_special_tokens=False)['input_ids'][:350]),
      'tok0_pieces':t0.encode(s,out_type=str)[:350]})
save_json_atomic(run/'worst_document_piece_examples.json',examples)

# 2026 generalization: separate report, no candidate tuning should use this set.
print('Counting 2026 documents (report-only, keep out of tuning)...',flush=True)
with FRESH.open('r',encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f,delimiter='\t')
    if not {'title_tok','abstract_tok'}.issubset(reader.fieldnames or []):
        raise ValueError('Unexpected 2026 headers: '+str(reader.fieldnames))
    fresh=[canon((r.get('title_tok') or '')+' '+(r.get('abstract_tok') or '')) for r in reader]
fresh=[s for s in fresh if s]
fa=[];fb=[];fc=[]
for pos in range(0,len(fresh),512):
    a,b,c,*_=batch_count(fresh[pos:pos+512]);fa.extend(a);fb.extend(b);fc.extend(c)
fw=sum(len(s.split()) for s in fresh)
summary['fresh_2026_report_only']={'docs':len(fresh),'P2_fertility':sum(fa)/fw,
   'BioGPT_fertility':sum(fb)/fw,'tok0_fertility':sum(fc)/fw}
save_json_atomic(run/'summary.json',summary)
print('\n=== FINAL LOSS MAP SUMMARY ===')
print('Held-out P2_v2 fertility:',f"{summary['tokenizers']['P2_v2']['fertility']:.4f}")
print('Held-out BioGPT fertility:',f"{summary['tokenizers']['BioGPT']['fertility']:.4f}")
print('P2 minus BioGPT extra tokens:',f"{summary['p2_minus_biogpt_tokens']:+,}")
print('P2 worse / better / equal docs:',summary['p2_worse_docs'],summary['p2_better_docs'],summary['equal_docs'])
print('Fresh 2026 (report only):',summary['fresh_2026_report_only'])
print('Output folder:',run)
print('LOSS MAP COMPLETED',flush=True)
