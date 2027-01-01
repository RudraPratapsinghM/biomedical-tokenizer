# STEP 3A FIXED: Unicode/non-ASCII loss attribution, for Google Colab.
# Frozen corpus; NO training; reuses previous Step 3 exact document counts.
# Upload script to Colab and run: %run /content/colab_STEP3A_UNICODE_ATTRIBUTION.py
import sys, subprocess, importlib.util
for pkg in ('numpy','sentencepiece'):
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, '-m','pip','install','-q',pkg])
import os, re, csv, json, hashlib, unicodedata
from pathlib import Path
from collections import Counter
import numpy as np
import sentencepiece as spm
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

BASE=Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
SRC=BASE/'full_corpus_heldout.txt'
P2=BASE/'P2_v2_tokenizer/tokenizer.model'
OLD=BASE/'STEP3_BIOGPT_LOSS_MAP/full'
CHUNKS=OLD/'chunks'
OUT=BASE/'STEP3A_UNICODE_ATTRIBUTION'
OUT.mkdir(parents=True,exist_ok=True)
MARKERS=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
MARK_RE=re.compile('|'.join(map(re.escape,MARKERS)))
EXPECTED_DOCS=200621
BATCH=512

def canonical(s):
    return ' '.join(MARK_RE.sub(' ',s).split())

def unicode_group(s):
    # Disjoint *character-script* buckets, not asserted language detection.
    chars=[c for c in s if ord(c)>127]
    if not chars:
        return 'A_ASCII_only'
    # Latin extended: à, ü, ö, accented scientific prose; symbols and punctuation separately.
    nonlatin_letters=sum(unicodedata.category(c).startswith('L') and 'LATIN' not in unicodedata.name(c,'') for c in s)
    letters=sum(unicodedata.category(c).startswith('L') for c in s)
    if letters and nonlatin_letters/letters>=0.20 and nonlatin_letters>=20:
        return 'D_substantial_nonLatin_script'
    if nonlatin_letters:
        return 'C_nonASCII_with_some_nonLatin_letters'
    return 'B_nonASCII_no_nonLatin_letters'

def sig(p):
    v=p.stat();return {'path':str(p),'size':v.st_size,'mtime_ns':v.st_mtime_ns}

for p in (SRC,P2,CHUNKS,OLD/'run_metadata.json'):
    if not p.exists():raise FileNotFoundError(f'Missing required previous result/input: {p}')
meta=json.loads((OLD/'run_metadata.json').read_text(encoding='utf8'))
if meta.get('corpus')!=sig(SRC) or meta.get('p2')!=sig(P2):
    raise RuntimeError('Previous Step 3 cache does not match the current corpus/tokenizer fingerprint. Refusing to mix results.')
if meta.get('quick') or meta.get('doc_count')!=EXPECTED_DOCS:
    raise RuntimeError('Expected full Step 3 run over 200,621 documents, not quick mode.')
chunk_size=meta.get('chunk_docs',512)
print('Previous loss-map cache verified. Reading held-out text...',flush=True)
docs=[]
with SRC.open('r',encoding='utf8') as f:
    for line in f:
        if line.strip():
            txt=canonical(line)
            if txt:docs.append(txt)
assert len(docs)==EXPECTED_DOCS,(len(docs),EXPECTED_DOCS)
N=len(docs)
p2counts=np.empty(N,dtype=np.int32)
biocounts=np.empty(N,dtype=np.int32)
tok0counts=np.empty(N,dtype=np.int32)
for start in range(0,N,chunk_size):
    end=min(start+chunk_size,N)
    path=CHUNKS/f'docs_{start:07d}_{end:07d}.npz'
    if not path.is_file():raise FileNotFoundError('Missing count cache: '+str(path))
    with np.load(path,allow_pickle=False) as z:
        a=z['data']
        if a.shape!=(6,end-start):raise RuntimeError(f'Bad chunk shape: {path}: {a.shape}')
        p2counts[start:end],biocounts[start:end],tok0counts[start:end]=a[:3]
print('Exact cached P2/BioGPT/tok0 counts loaded.',flush=True)
delta=p2counts.astype(np.int64)-biocounts
words=np.asarray([len(s.split()) for s in docs],dtype=np.int32)
groups=np.asarray([unicode_group(s) for s in docs])
sp=spm.SentencePieceProcessor(model_file=str(P2))
byte_ids={i for i in range(sp.get_piece_size()) if re.fullmatch(r'<0x[0-9A-Fa-f]{2}>',sp.id_to_piece(i))}
if len(byte_ids)!=256:
    raise RuntimeError(f'Expected 256 byte fallback pieces; found {len(byte_ids)}')
print('P2_v2 byte fallback pieces verified: 256.',flush=True)

# Re-encode all documents, including ASCII-only text, to count actual byte-fallback IDs.
# ASCII text can still trigger byte fallback when certain characters are absent from the learned vocabulary.
byte_counts=np.zeros(N,dtype=np.int32)
nonascii_idx=np.flatnonzero(groups!='A_ASCII_only')
print(f'Re-encoding {len(nonascii_idx):,} non-ASCII documents to count actual byte pieces...',flush=True)
for start in range(0,len(nonascii_idx),BATCH):
    ids=nonascii_idx[start:start+BATCH]
    seq=sp.encode([docs[int(i)] for i in ids],out_type=int)
    for i,token_ids in zip(ids,seq):
        if len(token_ids)!=int(p2counts[i]):
            raise RuntimeError(f'Token count mismatch at document {i}: cached {p2counts[i]} vs new {len(token_ids)}')
        byte_counts[i]=sum(t in byte_ids for t in token_ids)
    if start==0 or (start//BATCH)%20==0 or start+BATCH>=len(nonascii_idx):
        print(f'  {min(start+BATCH,len(nonascii_idx)):,}/{len(nonascii_idx):,}',flush=True)

# Count byte fallback in ALL ASCII-only documents rather than assuming there are none.
ascii_idx=np.flatnonzero(groups=='A_ASCII_only')
print(f'Re-encoding {len(ascii_idx):,} ASCII-only documents to count actual byte pieces...',flush=True)
for start in range(0,len(ascii_idx),BATCH):
    ids=ascii_idx[start:start+BATCH]
    seqs=sp.encode([docs[int(i)] for i in ids],out_type=int)
    for i,token_ids in zip(ids,seqs):
        if len(token_ids)!=int(p2counts[i]):
            raise RuntimeError(f'Token count mismatch at ASCII document {i}: cached {p2counts[i]} vs new {len(token_ids)}')
        byte_counts[i]=sum(t in byte_ids for t in token_ids)
    if start==0 or (start//BATCH)%40==0 or start+BATCH>=len(ascii_idx):
        print(f'  {min(start+BATCH,len(ascii_idx)):,}/{len(ascii_idx):,}',flush=True)

rows=[]
for label in ('A_ASCII_only','B_nonASCII_no_nonLatin_letters','C_nonASCII_with_some_nonLatin_letters','D_substantial_nonLatin_script'):
    ix=groups==label
    nc=int(ix.sum()); wt=int(words[ix].sum()); a=int(p2counts[ix].sum()); b=int(biocounts[ix].sum()); c=int(tok0counts[ix].sum())
    d=a-b; byte=int(byte_counts[ix].sum())
    rows.append({'group':label,'documents':nc,'words':wt,'p2_tokens':a,'biogpt_tokens':b,'tok0_tokens':c,
                 'p2_minus_biogpt':d,'p2_vs_biogpt_pct':100*d/b if b else None,
                 'p2_fertility':a/wt if wt else None,'biogpt_fertility':b/wt if wt else None,
                 'p2_byte_fallback_ids':byte,'p2_byte_ids_pct_all_p2_tokens':100*byte/a if a else None})
with (OUT/'disjoint_unicode_groups.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Top byte-consuming documents; avoid writing full abstracts.
idx=np.lexsort((-delta,-byte_counts))[:200]  # rank primarily by highest byte count
with (OUT/'top_byte_fallback_documents.csv').open('w',encoding='utf8',newline='') as f:
    fields=['index','script_bucket','p2_minus_biogpt','p2_tokens','biogpt_tokens','byte_piece_count','excerpt']
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for i in idx:
        w.writerow({'index':int(i),'script_bucket':groups[i],'p2_minus_biogpt':int(delta[i]),
                    'p2_tokens':int(p2counts[i]),'biogpt_tokens':int(biocounts[i]),
                    'byte_piece_count':int(byte_counts[i]),'excerpt':docs[i][:300]})

all_delta=int(delta.sum()); byte_total=int(byte_counts.sum())
summary={'documents':N,'overall_extra_P2_tokens':all_delta,'overall_P2_fertility':float(p2counts.sum()/words.sum()),
         'overall_BioGPT_fertility':float(biocounts.sum()/words.sum()),
         'total_P2_byte_fallback_pieces_all_docs':byte_total,
         'total_P2_byte_fallback_pieces_in_nonASCII_docs':int(byte_counts[nonascii_idx].sum()),
         'total_P2_byte_fallback_pieces_in_ASCII_docs':int(byte_counts[ascii_idx].sum()),
         'nonASCII_doc_count':len(nonascii_idx),'disjoint_groups':rows,
         'cautions':[
             'Groups are mutually exclusive character-script heuristics, NOT validated language identification.',
             'Group excess token counts sum to overall excess, but do not causally attribute losses to characters.',
             'Byte fallback pieces are actual P2 token counts; this does NOT imply each byte piece is avoidable or that BioGPT encodes the same characters without losses.',
             'Byte fallback IDs have been directly counted in both ASCII and non-ASCII groups; zero is never assumed.',
             'Training-corpus composition, parameters, and script are not modified. No final-test tuning should use the 2026 evaluation set.'
          ]}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
print('\nDISJOINT UNICODE GROUPS (positive token difference = P2 worse):',flush=True)
for r in rows:
    print(f"{r['group']:42} docs={r['documents']:7,d} extra={r['p2_minus_biogpt']:+10,d} gap={r['p2_vs_biogpt_pct']:+7.3f}% byte_IDs={r['p2_byte_fallback_ids']:8,d}",flush=True)
print(f'\nTOTAL extra P2 tokens: {all_delta:+,}; sum across groups: {sum(r["p2_minus_biogpt"] for r in rows):+,}')
print(f'TOTAL observed byte fallback IDs across ALL documents: {byte_total:,}')
print(f'  ASCII-only documents: {int(byte_counts[ascii_idx].sum()):,}; non-ASCII documents: {int(byte_counts[nonascii_idx].sum()):,}')
print('Outputs:', OUT)
print('STEP 3A COMPLETE',flush=True)
