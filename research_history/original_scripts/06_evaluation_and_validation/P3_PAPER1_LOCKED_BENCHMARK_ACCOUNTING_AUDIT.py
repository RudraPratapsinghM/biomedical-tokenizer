"""Read-only, CPU-only audit of P3 V4 frozen PubMed benchmark.

No PubMed calls, model downloads, tokenizer reruns, or file modifications to V4.
Run in Colab: %run /content/P3_PAPER1_LOCKED_BENCHMARK_ACCOUNTING_AUDIT.py
Optional P3_DRIVE_ROOT=/content/gdrive_p3/MyDrive/TRANSFER/tokenizer_ready
"""
import csv, json, hashlib, os, math, collections, statistics
from pathlib import Path

DEFAULTS = [
 '/content/gdrive_p3/MyDrive/TRANSFER/tokenizer_ready',
 '/content/drive/MyDrive/TRANSFER/tokenizer_ready',
]
root_env=os.environ.get('P3_DRIVE_ROOT')
roots=[root_env] if root_env else DEFAULTS
base=next((Path(x) for x in roots if (Path(x)/'P3_PUBMED_RETROSPECTIVE_OCT20_26_V4_LOCKED'/'frozen_manifest.json').is_file()),None)
if base is None: raise RuntimeError('Could not locate V4 lock. Set P3_DRIVE_ROOT to tokenizer_ready folder.')
folder=base/'P3_PUBMED_RETROSPECTIVE_OCT20_26_V4_LOCKED'
paths={k:folder/v for k,v in {'manifest':'frozen_manifest.json','documents':'frozen_documents.jsonl','results':'independent_results.json','counts':'per_document_counts.csv'}.items()}
for k,p in paths.items():
 if not p.is_file(): raise FileNotFoundError(f'{k}: {p}')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
 return h.hexdigest()

def near(a,b,tol=1e-9):return math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0)

lock=json.loads(paths['manifest'].read_text(encoding='utf-8'))
results=json.loads(paths['results'].read_text(encoding='utf-8'))
assert sha(paths['documents'])==lock['data_sha256'],'Frozen documents hash mismatch!'
assert sha(paths['counts'])==results['counts_csv_sha256'],'CSV hash mismatch!'
assert sha(paths['manifest'])==results['frozen_manifest_sha256'],'Manifest changed since evaluation!'
assert results['dataset_sha256']==lock['data_sha256'],'Result dataset hash mismatch!'
assert lock['status']=='FROZEN_NEVER_RETUNE','Not locked'
with paths['documents'].open(encoding='utf-8') as f:
 docs=[json.loads(s) for s in f if s.strip()]
with paths['counts'].open(encoding='utf-8',newline='') as f:
 scores=list(csv.DictReader(f))
assert len(docs)==lock['num_documents']==2000, 'Expected locked 2000 docs'
assert len(scores)==2*len(docs), 'Expected one CSV row per format per document'
ids=[str(d['pmid']) for d in docs]
assert len(set(ids))==len(ids),'Duplicate PMIDs in frozen cohort'
assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==lock['sample_pmids_sha256'],'PMID order changed'
formats={'raw_whitespace_collapsed':'text_raw','moses_style':'text_moses'}
models=['P3_42K','P2_v2_42K','BioGPT_published']
rows_by_format=collections.defaultdict(list)
for r in scores:rows_by_format[r['format']].append(r)
issues=[]
summary={}
for fmt,col in formats.items():
 rr=rows_by_format[fmt]
 assert len(rr)==len(docs),f'{fmt} CSV rows count mismatch'
 reference=results['formats'][fmt]
 words_total=0; byte_total=0
 sums={m:0 for m in models}
 unks={'P3_42K':0,'P2_v2_42K':0,'BioGPT_published':0}
 wins={m:collections.Counter() for m in models if m!='P3_42K'}
 for idx,(d,r) in enumerate(zip(docs,rr)):
  assert str(d['pmid'])==str(r['pmid']),f'{fmt} order mismatch at {idx}'
  text=d[col];w=len(text.split());b=len(text.encode('utf-8'))
  assert w==int(r['words']),f'{fmt} incorrect word count at {idx}'
  assert hashlib.sha256(text.encode('utf-8')).hexdigest()==d['sha256_raw' if fmt.startswith('raw') else 'sha256_moses'],f'{fmt} text hash mismatch at {idx}'
  words_total+=w;byte_total+=b
  for m in models:sums[m]+=int(r[m])
  for m,key in [('P3_42K','P3_unknown'),('P2_v2_42K','P2_unknown'),('BioGPT_published','BioGPT_unknown')]:unks[m]+=int(r[key])
  for m in wins:
   delta=int(r[m])-int(r['P3_42K'])
   wins[m]['P3_better' if delta>0 else 'P3_worse' if delta<0 else 'equal']+=1
 assert words_total==reference['n_words'],f'{fmt} word total wrong'
 assert byte_total==reference['n_utf8_bytes'],f'{fmt} byte total wrong'
 for m in models:
  s=reference['scores'][m]
  assert sums[m]==s['tokens'],f'{fmt} {m} count wrong'
  assert near(sums[m]/words_total,s['fertility']),f'{fmt} {m} fertility wrong'
  assert near(byte_total/sums[m],s['utf8_bytes_per_token']),f'{fmt} {m} bytes/token wrong'
  assert unks[m]==s['unknown_ids'],f'{fmt} {m} unknown count wrong'
 gains={}
 for m in wins:
  source=reference['pairwise_vs_P3'][m]
  pct=100*(1-sums['P3_42K']/sums[m]);saved=sums[m]-sums['P3_42K']
  assert near(pct,source['gain_pct_P3_fewer_tokens']),f'{fmt} {m} gain wrong'
  assert saved==source['tokens_saved_by_P3'],f'{fmt} {m} saved-token count wrong'
  for k,s in [('P3_better','documents_P3_better'),('P3_worse','documents_P3_worse'),('equal','documents_equal')]:
   assert wins[m][k]==source[s],f'{fmt} {m} document win counts wrong'
  gains[m]=round(pct,6)
 summary[fmt]={'n_docs':len(docs),'n_words':words_total,'utf8_bytes':byte_total,'emitted_tokens':sums,'unknown_ids':unks,'relative_gain_pct':gains,'document_wins':{k:dict(v) for k,v in wins.items()}}

print('V4 FILE HASHES, MANIFEST, DOC ORDER, PER-DOC TOKENS, DENOMINATORS, GAINS: ALL PASS')
for fmt,s in summary.items():
 print('\n',fmt)
 print(' documents',s['n_docs'],'words',s['n_words'],'bytes',s['utf8_bytes'])
 for m in models:print(' ',m,'tokens',s['emitted_tokens'][m],'fertility',round(s['emitted_tokens'][m]/s['n_words'],6),'unknowns',s['unknown_ids'][m])
 for m,x in s['relative_gain_pct'].items():print('  P3 relative savings against',m,x,'%')
 print(' document wins:',s['document_wins'])

r=summary['raw_whitespace_collapsed'];m=summary['moses_style']
print('\nRAW VS MOSES ACCOUNTING:')
print(' Change in word denominator:',m['n_words']-r['n_words'],'(',round(100*(m['n_words']/r['n_words']-1),3),'%)')
print(' Change in UTF-8 bytes:',m['utf8_bytes']-r['utf8_bytes'])
for model in models:
 print(' ',model,'token change',m['emitted_tokens'][model]-r['emitted_tokens'][model])
print('\nCI NOTE: Existing bootstrap CIs are preserved as original published run outputs; this audit recomputes arithmetic, not random resampling.')
print('CAVEATS: no independent re-encoding, no near-duplicate detection and no 38GB full corpus overlap screening.')
print('\nP3 V4 LOCKED BENCHMARK ACCOUNTING AUDIT COMPLETE')
