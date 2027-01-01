#!/usr/bin/env python3
"""Focused follow-up to P3_CPU_Normalization_and_Marker_Audit.py.

Recreates the original deterministic 10k held-out + 4,985 2026 sample,
extracts ALL 'requires_manual_review' strings, compares P3 with P2_v2,
and writes full source/decoded strings plus short human-readable differences.
No retraining; read-only input; executable on Colab CPU or local PC.
"""
import csv
import difflib
import json
import random
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import sentencepiece as spm

ROOT = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
MARKERS = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>',
           '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
MARK_RE = re.compile('|'.join(re.escape(x) for x in MARKERS))
SEED = 20261026
RESERVOIR_N = 10000


def clean(t):
    return ' '.join(MARK_RE.sub(' ', t).split())


def norm_ws(t):
    return ' '.join(t.split())


def classify(a, b):
    if a == b: return 'exact'
    if unicodedata.normalize('NFKC', a) == unicodedata.normalize('NFKC', b):
        return 'NFKC_equivalent'
    if norm_ws(a) == norm_ws(b): return 'whitespace_only'
    if norm_ws(unicodedata.normalize('NFKC', a)) == norm_ws(unicodedata.normalize('NFKC', b)):
        return 'NFKC_plus_whitespace'
    return 'requires_manual_review'


def first_diff(a, b, context=110):
    i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    def desc(t):
        if i >= len(t): return {'char': 'END', 'codepoint': None, 'name': 'END'}
        c = t[i]
        return {'char': c, 'codepoint': f'U+{ord(c):04X}',
                'name': unicodedata.name(c, 'UNASSIGNED/CONTROL')}
    lo = max(0, i-context)
    hi = i+context
    return {'offset': i, 'source_excerpt':repr(a[lo:hi]),
            'decoded_excerpt':repr(b[lo:hi]),
            'source_character': desc(a), 'decoded_character': desc(b)}


def changed_spans(a, b, max_spans=15):
    """Show edits locally; SequenceMatcher heuristics can combine nearby edits."""
    result = []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal': continue
        result.append({'operation':tag,'source_offset':[i1,i2],
                       'decoded_offset':[j1,j2],
                       'source':repr(a[i1:i2][:140]),'decoded':repr(b[j1:j2][:140])})
        if len(result) == max_spans: break
    return result


def load_documents():
    held = ROOT/'full_corpus_heldout.txt'
    fresh = ROOT/'pubmed_2026_eval_sample.tsv'
    for path in (held,fresh):
        if not path.is_file(): raise FileNotFoundError(path)
    rng = random.Random(SEED)
    reservoir=[]
    total=0
    with held.open('r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip(): continue
            s=clean(line)
            if not s: continue
            total += 1
            entry=('held_out',total-1,s)
            if len(reservoir) < RESERVOIR_N: reservoir.append(entry)
            else:
                j=rng.randrange(total)
                if j < RESERVOIR_N: reservoir[j]=entry
    if total != 200621:
        raise RuntimeError(f'Held-out source changed: expected 200621, got {total}')
    fresh_rows=[]
    with fresh.open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,delimiter='\t')
        if not {'title_tok','abstract_tok'}.issubset(reader.fieldnames or []):
            raise RuntimeError('2026 TSV missing expected columns')
        for idx,row in enumerate(reader):
            s=clean((row.get('title_tok') or '')+' '+(row.get('abstract_tok') or ''))
            if s:fresh_rows.append(('pubmed_2026',idx,s))
    if len(fresh_rows) != 4985:
        raise RuntimeError(f'2026 source changed: expected 4985, got {len(fresh_rows)}')
    return reservoir+fresh_rows


def main():
    if not ROOT.exists():
        from google.colab import drive
        drive.mount('/content/drive')
    paths={
       'HYBRID70_30':ROOT/'HYBRID70_30_FULL/tokenizer.model',
       'P2_v2':ROOT/'P2_v2_tokenizer/tokenizer.model',
    }
    models={}
    for name,path in paths.items():
        if not path.is_file():raise FileNotFoundError(path)
        models[name]=spm.SentencePieceProcessor(model_file=str(path))
    docs=load_documents()
    print('Replicated audit sample:',len(docs),'documents',flush=True)
    unresolved=[]
    mismatch_counts={k:0 for k in models}
    for k,(source,index,s) in enumerate(docs):
        decoded={name:p.decode(p.encode(s,out_type=int)) for name,p in models.items()}
        classes={name:classify(s,ss) for name,ss in decoded.items()}
        if decoded['HYBRID70_30'] != s: mismatch_counts['HYBRID70_30']+=1
        if decoded['P2_v2'] != s: mismatch_counts['P2_v2']+=1
        if 'requires_manual_review' in classes.values():
            a=decoded['HYBRID70_30']; b=decoded['P2_v2']
            rec={
                'source_collection':source, 'source_index_zero_based':index,
                'categories':classes, 'p3_p2_decoded_identical':a==b,
                'first_difference_p3':first_diff(s,a),
                'changed_spans_p3':changed_spans(s,a),
                'source_text':s,'p3_decoded_text':a,'p2_decoded_text':b,
            }
            unresolved.append(rec)
            print(f'\nCase {len(unresolved)}: {source}[{index}] | labels {classes} | decoded equal: {a==b}')
            diff=rec['first_difference_p3']
            print(' OFFSET:',diff['offset'])
            print(' SOURCE: ',diff['source_excerpt'])
            print(' DECODED:',diff['decoded_excerpt'])
            print(' CHARACTERS:',diff['source_character'],'=>',diff['decoded_character'])
            for edit in rec['changed_spans_p3'][:5]:
                print(' EDIT:',edit['operation'],edit['source'],'=>',edit['decoded'])
        if (k+1)%5000==0: print('Progress:',k+1,'/',len(docs),flush=True)
    if mismatch_counts != {'HYBRID70_30':423,'P2_v2':423}:
        raise RuntimeError(f'Audit mismatch counts unexpectedly changed: {mismatch_counts}')
    if len(unresolved)!=11:
        raise RuntimeError(f'Expected 11 unresolved cases, got {len(unresolved)}; review input provenance')
    outdir=ROOT/'P3_CPU_ENGINEERING_AUDIT'
    outdir.mkdir(parents=True,exist_ok=True)
    report={'created_utc':datetime.now(timezone.utc).isoformat(),
            'source':'Deterministic reproduction of previous 14985-document audit',
            'sample_seed':SEED,'cases':unresolved,'total_manual_review_cases':len(unresolved),
            'mismatch_counts':mismatch_counts,
            'warning':'Manual interpretation required; NFKC or tokenizer normalization can alter scientific notation.'}
    dest=outdir/'P3_11_unresolved_decoding_cases_FULL.json'
    tmp=outdir/'P3_11_unresolved_decoding_cases_FULL.tmp'
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(dest)
    print('\nSAVED:',dest)
    print('FOCUSED 11-CASE DIAGNOSTIC COMPLETE')

if __name__=='__main__':
    main()
