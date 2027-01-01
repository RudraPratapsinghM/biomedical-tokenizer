#!/usr/bin/env python3
"""P3 tokenizer engineering audit: no model training, no BioGPT dependency.

Colab: upload file, then `%run /content/P3_CPU_Normalization_and_Marker_Audit.py`
Local: python P3_CPU_Normalization_and_Marker_Audit.py --root PATH_TO_tokenizer_ready

Inputs are read-only. Reports saved under ROOT/P3_CPU_ENGINEERING_AUDIT/.
All corpus-derived evidence is exploratory; this does not create a fresh holdout.
"""
import argparse, csv, hashlib, json, random, re, sys, subprocess, unicodedata
from pathlib import Path
from datetime import datetime, timezone

try:
    import sentencepiece as spm
except ImportError:
    print('Installing sentencepiece...')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece'])
    import sentencepiece as spm

MARKERS = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>',
           '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
MARK_RE = re.compile('|'.join(re.escape(x) for x in MARKERS))
EXPECTED_TERMS_SHA = '788760ab3b4bfb6d1cbe9982336f86146bb5929369304cb7e1034dfc22c87d93'
SAMPLE_SEED = 20261026
RESERVOIR_N = 10000

def clean(t):
    return ' '.join(MARK_RE.sub(' ', t).split())

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(4*1024*1024), b''):
            h.update(buf)
    return h.hexdigest()

def first_diff(a, b):
    i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    def charinfo(s):
        if i >= len(s): return {'char': 'END', 'codepoint': None, 'name': 'END'}
        c = s[i]
        return {'char': c, 'codepoint': f'U+{ord(c):04X}', 'name': unicodedata.name(c, 'UNKNOWN')}
    return {'offset': i, 'original': repr(a[max(0,i-55):i+90]),
            'decoded': repr(b[max(0,i-55):i+90]),
            'original_char': charinfo(a), 'decoded_char': charinfo(b)}

def whitespace_normalize(s):
    return ' '.join(s.split())

def classify(a, b):
    if a == b: return 'exact'
    if unicodedata.normalize('NFKC', a) == unicodedata.normalize('NFKC', b):
        return 'NFKC_equivalent'
    if whitespace_normalize(a) == whitespace_normalize(b):
        return 'whitespace_only'
    if whitespace_normalize(unicodedata.normalize('NFKC', a)) == whitespace_normalize(unicodedata.normalize('NFKC', b)):
        return 'NFKC_plus_whitespace'
    return 'requires_manual_review'

def run():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/content/drive/MyDrive/TRANSFER/tokenizer_ready',
                    help='Path containing HYBRID70_30_FULL, P2_v2_tokenizer, and evaluation files')
    ap.add_argument('--max-examples', type=int, default=100)
    args, unknown = ap.parse_known_args()
    if unknown: print('Note: ignored notebook arguments:', unknown)
    root = Path(args.root)
    if not root.exists() and '/content/drive' in str(root):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except ImportError: pass
    hybrid = root/'HYBRID70_30_FULL/tokenizer.model'
    p2 = root/'P2_v2_tokenizer/tokenizer.model'
    terms = root/'HYBRID70_30_FULL/approved_100_terms.txt'
    manifest = root/'HYBRID70_30_FULL/build_manifest.json'
    held = root/'full_corpus_heldout.txt'
    fresh = root/'pubmed_2026_eval_sample.tsv'
    for path in (hybrid, p2, terms, manifest, held, fresh):
        if not path.is_file(): raise FileNotFoundError(f'Required file missing: {path}')
    manifest_data = json.loads(manifest.read_text(encoding='utf-8'))
    assert sha256(hybrid) == manifest_data['model_sha256'], 'Hybrid SHA mismatch!'
    term_list = [s.strip() for s in terms.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    term_sha = hashlib.sha256('\n'.join(term_list).encode('utf-8')).hexdigest()
    assert len(term_list) == 100 and len(set(term_list)) == 100
    assert term_sha == EXPECTED_TERMS_SHA == manifest_data['terms_sha256'], 'Terms hash changed!'
    procs = { 'HYBRID70_30': spm.SentencePieceProcessor(model_file=str(hybrid)),
              'P2_v2': spm.SentencePieceProcessor(model_file=str(p2)) }
    assert all(p.get_piece_size() == 42000 for p in procs.values())
    ids_by_model = {k: {m: p.piece_to_id(m) for m in MARKERS} for k,p in procs.items()}
    for name, m_ids in ids_by_model.items():
        for m, i in m_ids.items():
            assert i != procs[name].unk_id() and procs[name].id_to_piece(i) == m, (name, m, i)
    print('Verified 42K models, control markers, P3 model hash, and 100-phrase hash.', flush=True)

    # Same deterministic actual-text selection used by the earlier targeted audit.
    rng = random.Random(SAMPLE_SEED)
    reservoir = []
    n_held = 0
    with held.open('r', encoding='utf-8', errors='replace') as f:
        for raw in f:
            if not raw.strip(): continue
            s = clean(raw)
            if not s: continue
            n_held += 1
            entry = ('held_out', n_held - 1, s)
            if len(reservoir) < RESERVOIR_N: reservoir.append(entry)
            else:
                j = rng.randrange(n_held)
                if j < RESERVOIR_N: reservoir[j] = entry
    print('Held-out documents read:', n_held, '| sampled:', len(reservoir), flush=True)
    assert n_held == 200621, 'Held-out input changed; do not compare counts with historical audit'
    fresh_rows = []
    with fresh.open('r', encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f, delimiter='\t')
        if not {'title_tok', 'abstract_tok'}.issubset(rd.fieldnames or []):
            raise ValueError('Expected title_tok and abstract_tok columns')
        for idx, row in enumerate(rd):
            s = clean((row.get('title_tok') or '') + ' ' + (row.get('abstract_tok') or ''))
            if s: fresh_rows.append(('pubmed_2026', idx, s))
    assert len(fresh_rows) == 4985, 'Fresh source changed; do not silently compare counts'
    docs = reservoir + fresh_rows
    counts = {name: {'exact':0, 'NFKC_equivalent':0, 'whitespace_only':0,
                     'NFKC_plus_whitespace':0, 'requires_manual_review':0, 'unknown_ids':0}
              for name in procs}
    examples = {k:[] for k in procs}
    failed_doc_keys = {k:set() for k in procs}
    hybrid_only_examples = []
    p2_only_examples = []
    same_but_different_decoding = 0
    for k, (source, index, s) in enumerate(docs):
        decoded_map = {}
        for name, proc in procs.items():
            ids = proc.encode(s, out_type=int)
            decoded = proc.decode(ids)
            decoded_map[name] = decoded
            counts[name]['unknown_ids'] += ids.count(proc.unk_id())
            label = classify(s, decoded)
            counts[name][label] += 1
            if label != 'exact':
                failed_doc_keys[name].add((source,index))
                if len(examples[name]) < max(1,args.max_examples):
                    examples[name].append({'source':source,'index':index,'category':label,
                                           'first_difference':first_diff(s,decoded),
                                           'original_length':len(s),'decoded_length':len(decoded)})
        hf = decoded_map['HYBRID70_30'] != s
        pf = decoded_map['P2_v2'] != s
        if hf and not pf and len(hybrid_only_examples) < 25:
            hybrid_only_examples.append({'source':source,'index':index,
                                         'difference':first_diff(s,decoded_map['HYBRID70_30'])})
        if pf and not hf and len(p2_only_examples) < 25:
            p2_only_examples.append({'source':source,'index':index,
                                     'difference':first_diff(s,decoded_map['P2_v2'])})
        if decoded_map['HYBRID70_30'] != decoded_map['P2_v2']:
            same_but_different_decoding += 1
        if (k+1)%3000==0: print('  checked', k+1, '/', len(docs), flush=True)

    # Inline control markers are SentencePiece control symbols and require manual-split encoding.
    probe = 'Alpha <|title|> A cohort study <|abstract|> patients with diabetes <|endoftext|>'
    parts = MARK_RE.split(probe)
    found = MARK_RE.findall(probe)
    marker_checks = {}
    for name,p in procs.items():
        seq = []
        for j, part in enumerate(parts):
            if part: seq.extend(p.encode(part, out_type=int))
            if j < len(found): seq.append(p.piece_to_id(found[j]))
        token_marker_ids = [p.piece_to_id(m) for m in found]
        positions = [i for i,token in enumerate(seq) if token in set(token_marker_ids)]
        assert [seq[i] for i in positions] == token_marker_ids, f'Marker order mismatch: {name}'
        marker_checks[name] = {'markers':found,'ids':token_marker_ids,
                                'all_markers_present_in_correct_order':True,
                                'note':'Manual split wrapper required; plain sp.encode does not embed control symbols'}

    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'study_type':'Engineering quality audit on PREVIOUSLY EXAMINED data; NOT an independent test',
        'root':str(root), 'terms_sha256':term_sha,
        'model_sha256': {'HYBRID70_30':sha256(hybrid),'P2_v2':sha256(p2)},
        'source_sha256':{'held':sha256(held),'pubmed_2026':sha256(fresh)},
        'sample_method':{'reservoir_n':RESERVOIR_N,'seed':SAMPLE_SEED, 'fresh_n':len(fresh_rows),
                         'documents_checked':len(docs)},
        'categories':counts,
        'mismatch_overlap': {
            'failed_hybrid':len(failed_doc_keys['HYBRID70_30']),
            'failed_p2':len(failed_doc_keys['P2_v2']),
            'failed_in_both':len(failed_doc_keys['HYBRID70_30'] & failed_doc_keys['P2_v2']),
            'failed_only_hybrid':len(failed_doc_keys['HYBRID70_30'] - failed_doc_keys['P2_v2']),
            'failed_only_p2':len(failed_doc_keys['P2_v2'] - failed_doc_keys['HYBRID70_30']),
            'different_decoded_texts':same_but_different_decoding},
        'examples':examples,
        'hybrid_only_examples':hybrid_only_examples,
        'p2_only_examples':p2_only_examples,
        'marker_checks':marker_checks,
        'interpretation_note':'NFKC equivalence is not proof that the text retains scientific formatting or clinical meaning. Inspect superscript and unit changes.'}
    out = root/'P3_CPU_ENGINEERING_AUDIT'; out.mkdir(parents=True, exist_ok=True)
    path=out/'normalization_marker_report.json'; tmp=out/'normalization_marker_report.tmp'
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)
    print('\n=== NORMALIZATION CLASSIFICATION (actual documents) ===')
    for name,c in counts.items():print(name,c)
    print('=== FAILURE OVERLAP ===',report['mismatch_overlap'])
    print('=== MARKERS ===', 'PASS' if all(v['all_markers_present_in_correct_order'] for v in marker_checks.values()) else 'FAIL')
    print('Saved:',path)
    print('P3 CPU ENGINEERING AUDIT COMPLETE')

if __name__ == '__main__':
    run()
