# U100: controlled SentencePiece Unigram character-coverage experiment.
# Run in Google Colab CPU + High-RAM: %run /content/colab_U100_character_coverage.py
# Changes ONLY character_coverage (0.9995 -> 1.0) relative to P2_v2.
import importlib.util, subprocess, sys
if importlib.util.find_spec('sentencepiece') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'sentencepiece'])
import hashlib, json, os, re, shutil, time
from pathlib import Path
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

ROOT = Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')
SOURCE = ROOT / 'corpus_train_sample_mixed_with_wiki.txt'
BASE_MODEL = ROOT / 'P2_v2_tokenizer/tokenizer.model'
OUT = ROOT / 'U100_character_coverage'
LOCAL = Path('/content/u100_work')
MARKERS = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
MARK_RE = re.compile('|'.join(map(re.escape, MARKERS)))
EXPECTED_SOURCE_SIZE = 1_990_000_000  # informational only; source hash below is authoritative for output manifest
SEED_INPUT_SENTENCES = 5_000_000

for p in (SOURCE, BASE_MODEL):
    if not p.is_file():
        raise FileNotFoundError(f'Missing required file: {p}')
OUT.mkdir(parents=True, exist_ok=True)
LOCAL.mkdir(parents=True, exist_ok=True)
base_proto = sp_pb2.ModelProto()
base_proto.ParseFromString(BASE_MODEL.read_bytes())
b = base_proto.trainer_spec
assert b.model_type == 1 and b.vocab_size == 42000, 'Baseline recipe differs; stop'
assert bool(b.byte_fallback), 'Baseline does not have byte_fallback; stop'
assert abs(b.character_coverage - 0.9995) < 0.00001, 'Unexpected baseline coverage; stop'
assert len(base_proto.pieces) == 42000, 'Unexpected baseline actual vocab size'
assert all(m in b.control_symbols for m in MARKERS), 'Missing baseline control symbols'
assert not b.user_defined_symbols, 'Baseline has injected terms; stop'
print('Baseline recipe verified: Unigram / 42K / byte fallback / control symbols / no injection', flush=True)
print('Source:', SOURCE, f'{SOURCE.stat().st_size / 1e9:.3f} GB', flush=True)

# Re-create the training sample locally, never reuse an unverified Colab temporary file.
TRAIN = LOCAL / 'train_markers_removed.txt'
source_hash = hashlib.sha256()
normalized_hash = hashlib.sha256()
lines = 0
start = time.time()
with SOURCE.open('rb') as inp, TRAIN.open('wb') as dst:
    for raw in inp:
        source_hash.update(raw)
        line = raw.decode('utf-8', errors='replace')
        line = ' '.join(MARK_RE.sub(' ', line).split())
        if line:
            data = (line + '\n').encode('utf-8')
            dst.write(data)
            normalized_hash.update(data)
            lines += 1
        if lines and lines % 400000 == 0:
            print('  prepared', f'{lines:,}', 'training lines', flush=True)
assert lines > 1_000_000, f'Training sample too small: {lines}'
source_sha = source_hash.hexdigest()
normalized_sha = normalized_hash.hexdigest()
print(f'Prepared {lines:,} training lines in {(time.time()-start)/60:.1f} min', flush=True)
print('Source SHA256:', source_sha)
print('Marker-free SHA256:', normalized_sha)

model_path = OUT / 'tokenizer.model'
meta_path = OUT / 'build_info.json'
if model_path.exists():
    if not meta_path.exists():
        raise RuntimeError('Existing model without build_info.json. Refusing to trust/reuse or overwrite it.')
    old = json.loads(meta_path.read_text())
    if old.get('source_sha256') != source_sha or old.get('marker_free_sha256') != normalized_sha or old.get('character_coverage') != 1.0:
        raise RuntimeError('Existing output provenance does not match input. Stop rather than overwrite.')
    print('Matching completed U100 model found; using existing file.', flush=True)
else:
    prefix = LOCAL / 'tokenizer'
    for ext in ('.model', '.vocab'):
        dest = Path(str(prefix) + ext)
        if dest.exists():
            dest.unlink()
    print('TRAINING U100 (CPU; full-size run)...', flush=True)
    t = time.time()
    spm.SentencePieceTrainer.train(
        input=str(TRAIN), model_prefix=str(prefix), model_type='unigram',
        vocab_size=42000, character_coverage=1.0,
        pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,
        pad_piece='<pad>', unk_piece='<unk>',
        control_symbols='<s>,</s>,' + ','.join(MARKERS),
        byte_fallback=True, input_sentence_size=SEED_INPUT_SENTENCES,
        shuffle_input_sentence=True, num_threads=os.cpu_count() or 4,
        train_extremely_large_corpus=True)
    print(f'Training finished in {(time.time()-t)/60:.1f} min', flush=True)
    # Copy to Drive only after training has produced a complete local model.
    shutil.copy2(str(prefix) + '.model', model_path)
    shutil.copy2(str(prefix) + '.vocab', OUT / 'tokenizer.vocab')

sp = spm.SentencePieceProcessor(model_file=str(model_path))
assert sp.get_piece_size() == 42000
mp = sp_pb2.ModelProto();mp.ParseFromString(model_path.read_bytes())
assert abs(mp.trainer_spec.character_coverage - 1.0) < 1e-9
assert mp.trainer_spec.byte_fallback
assert not mp.trainer_spec.user_defined_symbols
assert all(m in mp.trainer_spec.control_symbols for m in MARKERS)
assert len({sp.piece_to_id(m) for m in MARKERS}) == len(MARKERS)
byte_ids = {i for i in range(sp.get_piece_size()) if re.fullmatch(r'<0x[0-9A-F]{2}>', sp.id_to_piece(i))}
assert len(byte_ids) == 256, f'Expected 256 byte pieces; found {len(byte_ids)}'

examples = [
    'We measured 45 % ( n = 12 ), p < 0.05.',
    'Baden-Württemberg Löffler & Smith ?',
    '≥ ≤ ± μg μM NF-κB',
    'Russian: Привет мир; Turkish: ölçüm sonuçları',
]
base = spm.SentencePieceProcessor(model_file=str(BASE_MODEL))
print('\nSELF-TEST and SHORT DIAGNOSTIC (not a held-out benchmark):')
for s in examples:
    ids = sp.encode(s, out_type=int)
    assert sp.unk_id() not in ids
    got = sp.decode(ids)
    print(f'  U100={len(ids):3d} P2_v2={len(base.encode(s)):3d} byte={sum(i in byte_ids for i in ids):2d} | {s}')
    print('   round-trip:', 'EXACT' if got == s else 'NORMALIZED:', repr(got) if got != s else '')
    # Round-trip for all inputs is not guaranteed due to SentencePiece normalization.
for m in MARKERS:
    assert sp.piece_to_id(m) != sp.unk_id(), f'Missing reserved marker: {m}'
print('Reserved marker IDs:', {m:sp.piece_to_id(m) for m in MARKERS})

# Use same wrapper as P2_v2 (control-marker API, not direct encode on marker-containing text).
wrapper_source = ROOT / 'P2_v2_tokenizer/manual_encode_wrapper.py'
if not wrapper_source.exists():
    raise FileNotFoundError(f'Missing P2_v2 wrapper: {wrapper_source}')
shutil.copy2(wrapper_source, OUT / 'manual_encode_wrapper.py')
info = dict(recipe='U100: same P2_v2 recipe except character_coverage=1.0',
            model_path=str(model_path), model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
            training_source=str(SOURCE), source_sha256=source_sha,
            marker_free_sha256=normalized_sha, marker_free_training_lines=lines,
            character_coverage=1.0, vocab_size=42000, byte_fallback=True,
            injected_terms=0, self_tests_passed=True)
meta_path.write_text(json.dumps(info, indent=2))
print('\nU100 BUILD + SELF-TEST COMPLETE')
print('Saved:', OUT)
print('Next: evaluate U100 against P2_v2 on a development set before a locked final test.')
