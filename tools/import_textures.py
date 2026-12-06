#!/usr/bin/env python3
"""
import_textures.py - fetch and prepare the photographic (CC0) textures used for the static
street: building facades, asphalt, paving stones, grass and concrete, all from ambientCG
(https://ambientcg.com, Creative Commons CC0 1.0 - public domain, no account needed).

  python tools/import_textures.py            (then: python tools/build_assets.py)

For every asset the 2K-JPG pack is downloaded once into assets/.cache/ambientcg/ (only the
Python standard library is used) and turned into what the renderer needs:

* facades -> facade_<id>.png, RGBA 2048^2: RGB = the colour map, A = window mask taken from the
  pack's metalness map (glass is the only metallic part).  The mask drives the lit windows
  at night.  The number of window columns / floors per tile is measured from the mask's
  row and column profiles, and the tile is given a physical size such that one floor is
  3.2 m high (the floor height used by the street generator), keeping the pixel aspect.
* ground  -> <id>.jpg colour maps; their real-world size comes from ambientCG's metadata.

A summary (tile sizes, cells, sources) is written to assets/textures/downloaded/textures.json,
which tools/build_assets.py reads to compose the road texture and to set up the manifest.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "textures" / "downloaded"
CACHE = ROOT / "assets" / ".cache" / "ambientcg"
URL = "https://ambientcg.com/get?file={id}_2K-JPG.zip"
FLOOR_H = 3.2                                   # metres per storey (generator: floors * 3.2 m)

# id, role, real-world tile size in metres (ambientCG metadata; asphalt has none -> 2 m assumed)
ASSETS = [
    ("Facade018A", "facade", None), ("Facade019A", "facade", None), ("Facade020A", "facade", None),
    ("Facade006", "facade", None), ("Facade001", "facade", None),
    ("Asphalt010", "asphalt", 2.0),
    ("PavingStones092", "paving", 1.55), ("PavingStones128", "paving", 3.5),
    ("Grass004", "grass", 1.4),
    ("Concrete034", "concrete", 1.1),
]


def fetch(asset_id: str) -> zipfile.ZipFile:
    CACHE.mkdir(parents=True, exist_ok=True)
    z = CACHE / f"{asset_id}_2K-JPG.zip"
    if not z.exists():
        print(f"  downloading {asset_id} ...")
        req = urllib.request.Request(URL.format(id=asset_id), headers={"User-Agent": "urbansynth-texture-import"})
        with urllib.request.urlopen(req, timeout=300) as r:
            z.write_bytes(r.read())
    return zipfile.ZipFile(z)


def read_map(zf: zipfile.ZipFile, suffix: str, mode="RGB") -> Image.Image | None:
    name = next((n for n in zf.namelist() if n.endswith(f"_{suffix}.jpg")), None)
    return Image.open(io.BytesIO(zf.read(name))).convert(mode) if name else None


def wall_centre(profile: np.ndarray) -> int:
    """Index of the middle of the widest dark run (wall between windows) of a cyclic profile."""
    thr = 0.5 * (profile.min() + profile.max())
    off = ~(profile > thr)
    if off.all() or not off.any():
        return 0
    start = int(np.argmax(~off))                      # rotate so that the profile starts inside a window
    o = np.roll(off, -start)
    best, run, best_mid = 0, 0, 0
    for i, v in enumerate(o):
        run = run + 1 if v else 0
        if run > best:
            best, best_mid = run, i - run // 2
    return (best_mid + start) % len(profile)


def count_runs(profile: np.ndarray) -> int:
    """Number of bright runs in a cyclic 1D profile (window columns or floors of a tiling texture)."""
    thr = 0.5 * (profile.min() + profile.max())
    on = profile > thr
    if on.all() or not on.any():
        return 1
    return int(np.sum(on & ~np.roll(on, 1)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"_source": "ambientCG (https://ambientcg.com), CC0 1.0 Universal - public domain",
            "facades": {}, "ground": {}}
    for asset_id, role, size in ASSETS:
        zf = fetch(asset_id)
        color = read_map(zf, "Color")
        if role == "facade":
            metal = read_map(zf, "Metalness", "L")
            mask = (np.asarray(metal, np.float32) / 255.0) > 0.5
            # roll the (tiling) image so that its edges run through walls, not windows: the window
            # cells floor(uv * cells) used for the night lights then contain whole windows, and the
            # bottom of the tile (ground level) is a wall band
            cx, cy = wall_centre(mask.mean(axis=0)), wall_centre(mask.mean(axis=1))
            shift = (mask.shape[0] - 1 - cy, -cx)
            mask = np.roll(mask, shift, axis=(0, 1))
            color = Image.fromarray(np.roll(np.asarray(color), shift, axis=(0, 1)))
            cols = count_runs(mask.mean(axis=0))
            rows = count_runs(mask.mean(axis=1))
            h_m = rows * FLOOR_H
            w_m = h_m * color.width / color.height
            rgba = np.dstack([np.asarray(color), (mask * 255).astype(np.uint8)])
            name = f"facade_{asset_id}.png"
            Image.fromarray(rgba, "RGBA").save(OUT / name, optimize=True)
            info["facades"][name] = {"asset": asset_id, "tile_m": [round(w_m, 3), round(h_m, 3)],
                                     "cells": [cols, rows], "window_fraction": round(float(mask.mean()), 3)}
            print(f"  {name}: {cols} window columns x {rows} floors -> tile {w_m:.1f} x {h_m:.1f} m")
        else:
            name = f"{asset_id}.jpg"
            color.save(OUT / name, quality=92)
            info["ground"][name] = {"asset": asset_id, "role": role, "tile_m": size}
            print(f"  {name}: {role}, tile {size} m")
    (OUT / "textures.json").write_text(json.dumps(info, indent=1) + "\n")
    (OUT / "LICENSE.txt").write_text(
        "Textures in this folder are derived from ambientCG assets (https://ambientcg.com):\n"
        + "\n".join(f"  {a} ({r})  https://ambientcg.com/view?id={a}" for a, r, _ in ASSETS)
        + "\n\nambientCG assets are released under the Creative Commons CC0 1.0 Universal licence\n"
          "(public domain dedication): free to use, modify and redistribute, attribution not required.\n")
    print(f"wrote {len(ASSETS)} textures + textures.json to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
