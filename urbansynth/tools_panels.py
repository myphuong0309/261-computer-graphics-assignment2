"""Figure panels from a generated dataset: RGB | depth | semantic | overlay (like the spec's Fig. 1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .visualize import panel


def make_panels(dataset, out=None, count=6, stems=None):
    root = Path(dataset)
    out = Path(out or root / "panels")
    out.mkdir(parents=True, exist_ok=True)
    metas = sorted((root / "metadata").glob("*.json"))
    if stems:
        metas = [root / "metadata" / f"{s}.json" for s in stems]
    else:
        metas = metas[:: max(1, len(metas) // count)][:count]
    for mp in metas:
        m = json.loads(mp.read_text())
        f = m["files"]
        ims = [np.asarray(Image.open(root / f[k]).convert("RGB")) for k in ("image", "depth_vis", "semantic_color")]
        ims.append(np.asarray(Image.open(root / "vis" / f"{mp.stem}.png").convert("RGB")))
        p = panel(ims, ["(a) RGB image", "(b) Depth map", "(c) Semantic segmentation", "(d) Boxes + instance masks"], 480)
        Image.fromarray(p).save(out / f"panel_{mp.stem}.png")
        print("wrote", out / f"panel_{mp.stem}.png")
