# =============================================================================
# STEP 1b - were these tokenizers trained with the SAME settings?
# (single Colab cell, ~1 min)
#
# Every SentencePiece .model file stores the exact settings it was trained with.
# If the 0-injection tokenizer and P2 differ in more than the injected terms,
# the "lone ▁ before % / : =" difference may come from a setting, not from
# injection. This prints every setting side by side and checks the vocab.
# =============================================================================
!pip -q install sentencepiece protobuf
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

BASE = Path("/content/drive/MyDrive/TRANSFER/tokenizer_ready")
MODELS = {
    "zero_inj (tok_0)":  BASE / "mixed_sample_models" / "tokenizer_0" / "tokenizer.model",
    "floor200_N2000":    BASE / "floor_grid_models" / "tokenizer_floor200_N2000" / "tokenizer.model",
    "P2_pre_wiki":       BASE / "P2_FINAL_tokenizer" / "tokenizer.model",
    "P2_with_wiki":      BASE / "P2_FINAL_tokenizer_with_wiki" / "tokenizer.model",
}
MODELS = {k: v for k, v in MODELS.items() if v.exists()}
protos = {}
for k, v in MODELS.items():
    m = pb.ModelProto(); m.ParseFromString(v.read_bytes()); protos[k] = m

def spec_dict(msg):
    out = {}
    for f, val in msg.ListFields():
        if f.name == "user_defined_symbols":
            out[f.name] = f"[{len(val)} symbols]"
        elif not isinstance(val, (str, bytes, int, float, bool)):
            out[f.name] = list(val)
        else:
            out[f.name] = val
    return out

names = list(protos)
for part in ["trainer_spec", "normalizer_spec"]:
    print("=" * 100); print(part); print("=" * 100)
    d = {k: spec_dict(getattr(protos[k], part)) for k in names}
    keys = sorted(set().union(*[set(x) for x in d.values()]))
    print(f"{'setting':34s}" + "".join(f"{n[:20]:>22s}" for n in names))
    for key in keys:
        vals = [str(d[n].get(key, "(default)"))[:20] for n in names]
        flag = "  <-- DIFFERENT" if len(set(vals)) > 1 else ""
        print(f"{key:34s}" + "".join(f"{v:>22s}" for v in vals) + flag)

print("\n" + "=" * 100); print("Do the vocabularies contain these word-start symbol pieces?"); print("=" * 100)
CHECK = ["▁%", "▁/", "▁:", "▁=", "▁;", "▁+", "▁-", "▁<", "▁[", "▁]", '▁"', "▁±", "▁>", "▁al", "▁s"]
sps = {k: spm.SentencePieceProcessor(model_file=str(v)) for k, v in MODELS.items()}
print(f"{'piece':10s}" + "".join(f"{n[:20]:>22s}" for n in names))
for c in CHECK:
    print(f"{c!r:10s}" + "".join(f"{('yes' if sps[n].piece_to_id(c) != sps[n].unk_id() else 'NO'):>22s}" for n in names))
for n in names:
    sp = sps[n]
    ws_symbol = sum(1 for i in range(sp.get_piece_size())
                    if (p := sp.id_to_piece(i)).startswith("▁") and len(p) > 1 and not p[1].isalnum())
    print(f"  {n:20s} pieces that are '▁' + a symbol at the start: {ws_symbol:,}")
