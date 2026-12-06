#!/usr/bin/env python3
"""Inspect a downloaded OBJ/PLY before adding it to the manifest.

  python tools/inspect_model.py FILE [--options JSON] [--out PNG] [--false-color]
  python tools/inspect_model.py --key MODEL_KEY [--out PNG]          (an entry of the manifest)

Prints what the loader found (index forms, polygon sizes, objects, materials, warnings,
bounding box) and renders front / side / top / three-quarter views with the project's own
renderer.  With --false-color every material gets a distinct colour and a legend, which is
how the material names of an unknown file are mapped to roles (paint, glass, lights, ...).
--options takes the same keys as a manifest entry (select, up_axis, rotate_y_deg, fit, ...),
so an entry can be tuned here and then pasted into assets/models/manifest.json.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import urbansynth  # noqa: E402,F401
from urbansynth.assets import AssetLibrary  # noqa: E402
from urbansynth.gl_context import create_context, destroy_context  # noqa: E402
from urbansynth.loaders import parse_obj  # noqa: E402
from urbansynth.renderer import Renderer  # noqa: E402
from urbansynth.scene import Camera, Environment, Scene  # noqa: E402


def _font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def describe(path: Path, opts: dict):
    if path.suffix.lower() == ".obj":
        raw = parse_obj(path)
        sel = opts.get("select")
        print(f"{path.name}: {raw.stats['vertices']} v, {raw.stats['uvs']} vt, {raw.stats['normals']} vn, "
              f"{raw.stats['faces']} faces -> {raw.stats['triangles']} triangles; forms {raw.stats['forms']}; "
              f"polygon sizes {raw.stats['polygon_sizes']}; lines {raw.stats['lines']}; mtllib {raw.mtllibs}")
        cen = raw.v[raw.tri[:, :, 0]].mean(1)
        for title, names, ids in (("objects", raw.obj_names, raw.tri_obj), ("materials", raw.mat_names, raw.tri_mat)):
            cnt = np.bincount(ids, minlength=len(names))
            print(f"  {title} ({sum(cnt > 0)}):")
            for i in np.argsort(-cnt)[:60]:
                if cnt[i] == 0:
                    continue
                c = cen[ids == i]
                print(f"    {names[i][:60]:60s} {cnt[i]:8d} tris  centre {c.mean(0).round(2)}  "
                      f"min {c.min(0).round(2)} max {c.max(0).round(2)}")
        if sel:
            print("  select:", sel)


def render_views(A: AssetLibrary, key: str, false_color: bool, size=(520, 390)):
    info = A[key]
    m = info.mesh
    lo, hi = m.bounds
    print(f"normalised: {m.triangle_count} triangles, extent {np.round(hi - lo, 3)} m, "
          f"bounds {np.round(lo, 3)} .. {np.round(hi, 3)}; warnings: {m.stats.get('warnings')}")
    tints, legend = {}, []
    if false_color:
        names = [sm.material.name for sm in m.submeshes]
        for i, n in enumerate(names):
            r, g, b = colorsys.hsv_to_rgb((i * 0.61803) % 1.0, 0.75, 0.95)
            tints[n] = [r, g, b]
            legend.append((n, (int(r * 255), int(g * 255), int(b * 255))))
    env = Environment(time_of_day="noon", sun_elevation=50, sun_azimuth=135, fog_density=0.0, cloud_cover=0.2)
    c = (lo + hi) / 2
    rad = float(np.linalg.norm(hi - lo)) / 2
    views = [("front (from -Z)", 0, 8), ("side (from +X)", 90, 8), ("top", 0, 89), ("3/4 front-left", -35, 20),
             ("rear (from +Z)", 180, 8), ("3/4 rear-right", 145, 25)]
    R = Renderer(A, *size, samples=4, shadow_size=2048)
    tiles = []
    for title, az, el in views:
        s = Scene(name="inspect", seed=1, environment=env)
        s.add("__ground__", (c[0], lo[1] - 0.005, c[2]), scale=[rad * 20, 1, rad * 20])
        s.add(key, (0, 0, 0), 0.0, tints=tints)
        fov = 30.0
        dist = rad / np.tan(np.radians(fov / 2)) * 1.08
        a, e = np.radians(az), np.radians(el)
        pos = c + dist * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
        if el > 80:
            pos = c + np.array([0, dist, 0.001])
        cam = Camera(position=list(pos), fov_y=fov, width=size[0], height=size[1], near=max(rad * 0.01, 0.01),
                     far=dist * 4, mode="inspect")
        cam.look_at(c)
        s.camera = cam
        img = Image.fromarray(R.render(s, labels=False).rgb)
        ImageDraw.Draw(img).text((8, 6), title, fill=(0, 0, 0), font=_font(16))
        tiles.append(img)
    W, H = size
    sheet = Image.new("RGB", (3 * W, 2 * H + (22 * ((len(legend) + 2) // 3) + 10 if legend else 0)), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 3) * W, (k // 3) * H))
    d = ImageDraw.Draw(sheet)
    for i, (n, col) in enumerate(legend):
        x, y = (i % 3) * W + 10, 2 * H + 6 + (i // 3) * 22
        d.rectangle([x, y + 3, x + 14, y + 17], fill=col)
        d.text((x + 20, y + 2), n[:58], fill=(0, 0, 0), font=_font(14))
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--key", help="inspect an existing manifest entry instead of a file")
    ap.add_argument("--options", default="{}", help="manifest-style options as JSON")
    ap.add_argument("--out", default="inspect.png")
    ap.add_argument("--false-color", action="store_true")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    manifest = json.loads((ROOT / "assets" / "models" / "manifest.json").read_text())
    if a.key:
        opts = manifest["models"][a.key]
        path = (ROOT / "assets" / "models" / opts["file"]).resolve()
        key = a.key
    else:
        path = Path(a.file).resolve()
        opts = {"class": "static", "recenter": True, **json.loads(a.options), "file": str(path)}
        key = "__model__"
    describe(path, opts)
    data = {"palettes": manifest.get("palettes", {}),
            "models": {key: {**opts, "file": str(path)},
                       "__ground__": {"file": str(ROOT / "assets" / "models" / "ground_plane.obj"), "class": "terrain"}}}
    win = create_context(64, 64, visible=False)
    try:
        A = AssetLibrary(ROOT / "assets" / "models" / "manifest.json", data=data)
        sheet = render_views(A, key, a.false_color)
        sheet.save(a.out)
        print("wrote", a.out)
    finally:
        destroy_context(win)


if __name__ == "__main__":
    main()
