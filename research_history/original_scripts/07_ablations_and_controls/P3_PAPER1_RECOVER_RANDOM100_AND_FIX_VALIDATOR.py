"""Recover already-trained RANDOM100 from local Colab after erroneous runtime bos/eos assertion.
Checks trainer specification, phrase list, source/provenance, and writes immutable model/manifest.
Patches validator in existing training script to use trainer_spec ids rather than runtime bos/eos.
No training is performed. No downloaded model files are overwritten.
"""
import os, json, hashlib, shutil, time
from pathlib import Path
from datetime import datetime, timezone
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

root = next((p for p in [Path('/content/gdrive_p3/MyDrive/TRANSFER/tokenizer_ready'),Path('/content/drive/MyDrive/TRANSFER/tokenizer_ready')] if (p/'HYBRID70_30_FULL/tokenizer.model').is_file()),None)
if root is None: raise RuntimeError('Mounted Drive/P3 tokenizer not found.')
out=root/'P3_PAPER1_FULL42K_SELECTION_ABLATIONS_V1'
folder=out/'RANDOM100'
terms_path=folder/'terms.txt'
selection=folder/'selection_manifest.json'
model=Path('/content/P3_PAPER1_FULL42K_ABLATION_WORK/random100.model')
vocab=model.with_suffix('.vocab')
if not model.is_file(): raise RuntimeError('Temporary random100.model not found. Do not rerun until checking whether session reset removed it.')
if not vocab.is_file(): raise RuntimeError('Temporary random100.vocab not found; inspect local work directory.')
if not terms_path.is_file() or not selection.is_file(): raise RuntimeError('Frozen selection list/manifest missing.')
terms=[x.strip() for x in terms_path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
expected_syms=['▁'+t.replace(' ','▁') for t in terms]
assert len(terms)==100 and len(set(terms))==100
h=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
termhash=hashlib.sha256('\n'.join(terms).encode()).hexdigest()
sel=json.loads(selection.read_text())
assert sel['terms_sha256']==termhash
assert sel['source_sha256']=='e838055c862259a9684053c580d5d5d21c5cecd5071875f08fafc9b19a6ba056'
assert sel['marker_free_sha256']=='dbf5afb411d5fc75600ff896987e7211000a9048d0ef55f469acdfd53a9368d5'
assert sel['plain_model_sha256']==h(root/'P2_v2_tokenizer/tokenizer.model')
assert sel['p3_model_sha256']==h(root/'HYBRID70_30_FULL/tokenizer.model')
proto=pb.ModelProto();proto.ParseFromString(model.read_bytes());s=proto.trainer_spec
markers=['<|title|>','<|abstract|>','<|translated|>','<|background|>','<|methods|>','<|results|>','<|conclusions|>','<|endoftext|>']
checks={
 'vocabulary_42000':len(proto.pieces)==42000 and s.vocab_size==42000,
 'unigram':s.model_type==1,
 'byte_fallback':s.byte_fallback,
 'coverage_0.9995':abs(s.character_coverage-0.9995)<1e-6,
 'seed_size_1000000':s.seed_sentencepiece_size==1000000,
 'shrinking_0.75':abs(s.shrinking_factor-0.75)<1e-6,
 'trainer_special_ids':(s.pad_id,s.unk_id,s.bos_id,s.eos_id)==(0,1,-1,-1),
 'selected_100_symbols':list(s.user_defined_symbols)==expected_syms,
 'control_symbols':all(x in s.control_symbols for x in ['<s>','</s>',*markers]),
}
processor=spm.SentencePieceProcessor(model_file=str(model))
checks['runtime_pad_unk']=(processor.pad_id(),processor.unk_id())==(0,1)
checks['model_load_42000']=processor.get_piece_size()==42000
print('Generated model:',model)
print('SHA256:',h(model))
print('TRAINER special ids:',(s.pad_id,s.unk_id,s.bos_id,s.eos_id))
print('RUNTIME special ids:',(processor.pad_id(),processor.unk_id(),processor.bos_id(),processor.eos_id()))
for k,v in checks.items():print(('PASS' if v else 'FAIL'),k)
if not all(checks.values()):raise RuntimeError('Generated model failed a structural check: no files copied.')

saved=folder/'tokenizer.model'
manifest=folder/'training_manifest.json'
if manifest.exists():
    mm=json.loads(manifest.read_text())
    if not saved.is_file() or mm.get('model_sha256')!=h(saved) or h(saved)!=h(model):
        raise RuntimeError('Existing saved model/manifest conflict: no changes made.')
    print('REUSED existing verified saved model.')
else:
    if saved.exists():
        if h(saved)!=h(model):raise RuntimeError('Existing model differs: no changes made.')
    else:
        shutil.copy2(model,saved)
    shutil.copy2(vocab,folder/'tokenizer.vocab') if not (folder/'tokenizer.vocab').exists() else None
    data={
       'control':'RANDOM100','terms_sha256':termhash,
       'source_sha256':sel['source_sha256'],
       'marker_free_sha256':sel['marker_free_sha256'],
       'model_sha256':h(saved),
       'plain_model_sha256':sel['plain_model_sha256'],
       'p3_model_sha256':sel['p3_model_sha256'],
       'training_minutes':None,
       'config':'same P3 full 42K training arguments, except chosen 100 symbols',
       'completed_utc':datetime.now(timezone.utc).isoformat(),
       'recovery_note':'Recovered local trainer output following erroneous runtime BOS/EOS check; training duration unavailable.',
       'runtime_special_ids':{'pad':processor.pad_id(),'unk':processor.unk_id(),'bos':processor.bos_id(),'eos':processor.eos_id()},
       'trainer_special_ids':{'pad':s.pad_id,'unk':s.unk_id,'bos':s.bos_id,'eos':s.eos_id},
    }
    manifest.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('SAVED VERIFIED RANDOM100 MODEL:',saved)
print('Manifest:',manifest)

script=Path('/content/P3_PAPER1_FULL42K_ABLATION_RANDOM_FREQUENCY.py')
if not script.is_file():
 print('TRAINING SCRIPT NOT FOUND; upload the original again before training FREQUENCY100.')
else:
 src=script.read_text(encoding='utf-8')
 old="if sp.pad_id()!=0 or sp.unk_id()!=1 or sp.bos_id()!=-1 or sp.eos_id()!=-1:"
 new="if sp.pad_id()!=0 or sp.unk_id()!=1 or (v.pad_id,v.unk_id,v.bos_id,v.eos_id)!=(0,1,-1,-1):"
 if old in src:
    src=src.replace(old,new)
    compile(src,str(script),'exec')
    script.write_text(src,encoding='utf-8')
    print('PATCHED training-script validator. It now checks trainer IDs plus runtime PAD/UNK.')
 elif new in src:print('Training-script validator already patched.')
 else:raise RuntimeError('Training-script validator differs from expected. Check manually before train.')
print('RECOVERY COMPLETE. Rerun patched training script in train mode to reuse RANDOM100 and train FREQUENCY100.')
