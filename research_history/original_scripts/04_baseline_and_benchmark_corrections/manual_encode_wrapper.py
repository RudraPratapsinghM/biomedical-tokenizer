import re
MARKERS = ['<|title|>', '<|abstract|>', '<|translated|>', '<|background|>', '<|methods|>', '<|results|>', '<|conclusions|>', '<|endoftext|>']
_RE = re.compile("(" + "|".join(re.escape(m) for m in MARKERS) + ")")
def manual_encode(sp, text):
    """Encode text that may contain section markers. Markers become their own
    single reserved id; everything else is encoded normally. Never call
    sp.encode() directly on text that contains markers."""
    ids = []
    for chunk in _RE.split(text):
        if not chunk or not chunk.strip():
            continue
        if chunk in MARKERS:
            ids.append(sp.piece_to_id(chunk))
        else:
            ids.extend(sp.encode(chunk))
    return ids
def manual_decode(sp, ids):
    """Decode ids back to text, keeping markers visible (plain sp.decode drops
    control symbols)."""
    out, buf = [], []
    for i in ids:
        p = sp.id_to_piece(i)
        if p in MARKERS:
            if buf: out.append(sp.decode(buf)); buf = []
            out.append(p)
        else:
            buf.append(i)
    if buf: out.append(sp.decode(buf))
    return " ".join(out)
