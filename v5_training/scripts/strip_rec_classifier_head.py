#!/usr/bin/env python3
"""Strip vocab-sized layers from a PP-OCRv5 server rec checkpoint so
PaddleOCR's tools/train.py initialises fresh weights sized for our 2 769-
output charset (2 767 chars + CTC blank + space).

The PP-OCRv5 server rec model has a MultiHead architecture combining:
- A CTC head (`head.ctc_head.fc`) projecting [120-dim svtr feature -> 18385]
- An NRTR (gtc) head with a 384-dim embedding lookup [18389 -> 384] and a
  word projection [384 -> 18389]

All four vocab-sized tensors get dropped here. Paddle's loader automatically
re-initialises any layer whose weights are missing, so on the first
training step those four matrices come up randomly initialised at the new
shapes derived from the rec config's `character_dict_path`.
"""

from pathlib import Path
import paddle

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / "output" / "pretrained" / "PP-OCRv5_server_rec_pretrained.pdparams"
dst = ROOT / "output" / "pretrained" / "PP-OCRv5_server_rec_japan_init.pdparams"

state = paddle.load(str(src))
print(f"loaded {len(state)} tensors from {src.name}")

VOCAB_SIZED_KEYS = [
    "head.ctc_head.fc.weight",
    "head.ctc_head.fc.bias",
    "head.gtc_head.embedding.embedding.weight",
    "head.gtc_head.tgt_word_prj.weight",
]

for k in VOCAB_SIZED_KEYS:
    if k in state:
        print(f"  dropping {k}  shape={list(state[k].shape)}")
        del state[k]
    else:
        print(f"  WARNING: key {k!r} not found — skipping (upstream rename?)")

paddle.save(state, str(dst))
print(f"wrote {dst.name}  ({len(state)} tensors retained)")
