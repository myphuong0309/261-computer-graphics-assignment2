#!/usr/bin/env python3
"""Produce the figures and statistics used in report/report.tex.

  python tools/make_report_figures.py            (after generating the datasets in output/)

Writes into report/figures/: asset gallery, time-of-day / camera-rig grids, label panels,
dataset gallery, sequence strip, manual scenes, and pgfplots data files in report/figures/data/.
"""
from __future__ import annotations

import colorsys
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import urbansynth  # noqa: E402,F401  (sets the GLFW/PyOpenGL platform)
from urbansynth.assets import AssetLibrary  # noqa: E402
from urbansynth.config import load_config  # noqa: E402
from urbansynth.generator import StreetGenerator  # noqa: E402
from urbansynth.gl_context import create_context, destroy_context  # noqa: E402
from urbansynth.renderer import Renderer  # noqa: E402
from urbansynth.scene import Camera, Environment, Scene  # noqa: E402
from urbansynth.visualize import colorize_depth, panel  # noqa: E402

FIG = ROOT / "report" / "figures"
DATA = FIG / "data"
OUT = ROOT / "output"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default(size=size)


def caption(img: Image.Image, text: str, sub: str = "") -> Image.Image:
    """Label under a tile; the font scales with the tile width so it stays readable in print."""
    k = max(1.0, img.width / 400)
    big, small = font(int(21 * k), True), font(int(17 * k))
    bar_h = int((60 if sub else 34) * k)
    out = Image.new("RGB", (img.width, img.height + bar_h), "white")
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((img.width // 2, img.height + int(4 * k)), text, fill=(20, 20, 20), font=big, anchor="ma")
    if sub:
        d.text((img.width // 2, img.height + int(32 * k)), sub, fill=(70, 70, 70), font=small, anchor="ma")
    return out


def grid(tiles, cols, gap=8):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    g = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), "white")
    for k, t in enumerate(tiles):
        g.paste(t, ((k % cols) * (w + gap), (k // cols) * (h + gap)))
    return g


def save(img, name, quality=90):
    p = FIG / name
    if name.endswith(".jpg"):
        img.convert("RGB").save(p, quality=quality)
    else:
        img.save(p)
    print("  wrote", p.relative_to(ROOT))


# --------------------------------------------------------------------------------------
GALLERY_ENV = dict(time_of_day="noon", sun_elevation=48, sun_azimuth=140, fog_density=0.0, cloud_cover=0.25, exposure=1.0)


def render_model(A: AssetLibrary, R: Renderer, key: str, size=(480, 360), yaw=-35.0, el=16.0, az=35.0, tints=None,
                 scale=(1, 1, 1), textures=None, state=None, extra=(), fov=32.0, ground=True, env=None):
    """Render one manifest entry on a light ground, camera fitted to its bounding sphere."""
    s = Scene(name="gallery", seed=1, environment=Environment(**(env or GALLERY_ENV)))
    lo, hi = A[key].bounds
    lo, hi = np.asarray(lo) * scale, np.asarray(hi) * scale
    if ground:
        s.add("sidewalk_block", (0, lo[1] - 0.02, 0), scale=[4000, 0.02, 4000], tints={"sidewalk": [0.95, 0.95, 0.95]})
    s.add(key, (0, 0, 0), yaw, scale=list(scale), textures=textures or {}, tints=tints or {}, state=state)
    for k, pos, y, t in extra:
        s.add(k, pos, y, tints=t)
        l2, h2 = A[k].bounds
        lo, hi = np.minimum(lo, np.asarray(l2) + pos), np.maximum(hi, np.asarray(h2) + pos)
    c = (lo + hi) / 2
    r = float(np.linalg.norm(hi - lo)) / 2
    dist = r / np.tan(np.radians(fov / 2)) * 1.05
    e, a = np.radians(el), np.radians(az)
    pos = c + dist * np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    cam = Camera(position=list(pos), fov_y=fov, width=size[0], height=size[1], near=max(0.02, r * 0.01), far=dist * 6,
                 mode="gallery")
    cam.look_at(c)
    s.camera = cam
    if (R.size[0], R.size[1]) != size:
        R.resize(*size)
    return Image.fromarray(R.render(s, labels=False).rgb)


def _short(name: str, n=34) -> str:
    return name if len(name) <= n else name[:n - 10] + "..." + name[-7:]


def asset_gallery(A: AssetLibrary, R: Renderer):
    """Two galleries: downloaded models (Free3D, Stanford) and the remaining procedural models."""
    dl = [k for k, m in A.models.items() if not m.procedural]
    proc = ["person_standing", "person_walking", "person_riding", "motorcycle_scooter", "traffic_light_overhead",
            "sign_stop", "sign_speed40", "sign_noparking", "sign_crossing", "street_lamp", "bush_planter", "building_block",
            "crosswalk", "plinth"]
    for keys, name, cols in ((dl, "assets_downloaded.jpg", 5), (proc, "assets_procedural.jpg", 5)):
        tiles = []
        for key in keys:
            info = A[key]
            scale = [12.0, 16.0, 10.0] if key == "building_block" else ([1.6, 0.8, 1.6] if key == "plinth" else [1, 1, 1])
            tex = {"facade": A["building_block"].options.get("textures", ["facade_02.png"])[0]} if key == "building_block" else {}
            yaw = -20.0 if key in ("traffic_light_overhead", "crosswalk") else -35.0
            img = render_model(A, R, key, yaw=yaw, scale=scale, textures=tex,
                               state="green" if key == "traffic_light_overhead" else None,
                               el=55.0 if key == "crosswalk" else 16.0)
            src = info.source.get("origin", "")
            src = src if src in ("Free3D", "Renderpeople") else ("Stanford" if src.startswith("Stanford") else "procedural")
            if info.options.get("converted_from"):
                src += " (FBX)"
            fmt = info.path.suffix[1:].upper()
            tiles.append(caption(img, key, f"{fmt} | {info.mesh.triangle_count:,} tris | {info.cls} | {src}"))
        save(grid(tiles, cols), name)


def _material_colors(mesh):
    out = {}
    for i, sm in enumerate(mesh.submeshes):
        r, g, b = colorsys.hsv_to_rgb((i * 0.61803) % 1.0, 0.7, 0.95)
        out[sm.material.name] = [r, g, b]
    return out


def import_pipeline():
    """Stages of importing two Free3D cars: raw file -> select -> normalise -> materials."""
    man = json.loads((ROOT / "assets" / "models" / "manifest.json").read_text())
    rows = []
    for key in ("car_mustang", "car_roadster"):
        e = man["models"][key]
        base = {"file": e["file"], "class": "car"}
        geo = {k: e[k] for k in ("select", "up_axis", "rotate_y_deg", "fit", "recenter") if k in e}
        data = {"palettes": man["palettes"], "models": {
            "raw": dict(base), "sel": {**base, "select": e.get("select", {})}, "norm": {**base, **geo},
            "final": e, "sidewalk_block": man["models"]["sidewalk_block"]}}
        A = AssetLibrary(ROOT / "assets" / "models" / "manifest.json", data=data)
        R = Renderer(A, 480, 360, 4, 4096)                 # own GPU cache: keys differ from the main library
        raw, sel, norm = A["raw"].mesh, A["sel"].mesh, A["norm"].mesh
        st = raw.stats
        lo, hi = norm.bounds
        ext = hi - lo
        t = []
        t.append(caption(render_model(A, R, "raw", tints=_material_colors(raw), yaw=0, az=35, el=24),
                         "(a) file as downloaded", f"{st['triangles']:,} tris, {st['objects']} objects, {st['materials']} materials"))
        t.append(caption(render_model(A, R, "sel", tints=_material_colors(sel), yaw=0, az=35, el=24),
                         "(b) after 'select'", f"{sel.triangle_count:,} of {st['triangles']:,} tris kept"))
        t.append(caption(render_model(A, R, "norm", yaw=-35),
                         "(c) normalised (MTL as shipped)", f"{ext[2]:.2f} x {ext[0]:.2f} x {ext[1]:.2f} m, faces -Z, on y = 0"))
        pal = man["palettes"]["car_paint"]
        paint = next(iter(e["tints"]))
        extra = [("final", (2.6, 0, -1.2), -35.0, {paint: pal[5]}), ("final", (-2.6, 0, 1.2), -35.0, {paint: pal[8]})]
        t.append(caption(render_model(A, R, "final", yaw=-35, tints={paint: pal[4]}, extra=extra),
                         "(d) restored materials + tints", f"paint '{paint}' re-coloured"))
        rows.extend(t)
    save(grid(rows, 4), "import_pipeline.jpg")


def fbx_figure():
    """Formats other than OBJ/PLY are converted first: the Mercedes OBJ of the archive misses the
    tyres and the glass, its FBX (converted by tools/fbx2obj.py) has them; a building shipped as FBX only."""
    man = json.loads((ROOT / "assets" / "models" / "manifest.json").read_text())
    merc = man["models"]["car_mercedes_gls"]
    orig = dict(merc, file="downloaded/free3d/mercedes_gls580/uploads_files_2787791_Mercedes+Benz+GLS+580.obj")
    orig["materials"] = {"Polar_White": merc["materials"]["Polar_White"], "Color_M02": merc["materials"]["Color_M02"],
                         "UnderCarriage": {"kd": [0.035, 0.035, 0.037]}, "Interior": {"kd": [0.04, 0.045, 0.05]}}
    data = {"palettes": man["palettes"], "models": {"merc_obj": orig, "merc_fbx": merc,
                                                    "bld": man["models"]["building_apartment"],
                                                    "sidewalk_block": man["models"]["sidewalk_block"]}}
    A = AssetLibrary(ROOT / "assets" / "models" / "manifest.json", data=data)
    R = Renderer(A, 520, 360, 4, 4096)
    size = (520, 360)
    st_o, st_f = A["merc_obj"].mesh.stats, A["merc_fbx"].mesh.stats
    t = [caption(render_model(A, R, "merc_obj", size=size, yaw=-60, el=10), "(a) the archive's OBJ",
                 f"{st_o['selected_triangles']:,} tris, no tyres, no glass"),
         caption(render_model(A, R, "merc_fbx", size=size, yaw=-60, el=10), "(b) its FBX, converted",
                 f"{st_f['selected_triangles']:,} tris, {st_f['materials']} materials used"),
         caption(render_model(A, R, "bld", size=size, yaw=-30, el=12), "(c) ASCII-FBX-only building",
                 f"{A['bld'].mesh.triangle_count:,} tris, 4 photo textures")]
    save(grid(t, 3), "fbx_convert.jpg")


def uv_fixes():
    """flip_v for the tree pack and model-space box projection for the UV-less bus."""
    man = json.loads((ROOT / "assets" / "models" / "manifest.json").read_text())
    tree = man["models"]["tree_umbrella"]
    bus = man["models"]["bus_midibus"]
    no_flip = {k: v for k, v in tree.items() if k != "flip_v"}
    bus_raw = {k: v for k, v in bus.items() if k not in ("materials", "tints")}
    data = {"palettes": man["palettes"], "models": {"tree_raw": no_flip, "tree": tree, "bus_raw": bus_raw, "bus": bus,
                                                    "sidewalk_block": man["models"]["sidewalk_block"]}}
    A = AssetLibrary(ROOT / "assets" / "models" / "manifest.json", data=data)
    R = Renderer(A, 420, 330, 4, 4096)
    size = (420, 330)
    t = [caption(render_model(A, R, "tree_raw", size=size, el=8), "(a) tree, UVs as authored", "bark sampled for leaves"),
         caption(render_model(A, R, "tree", size=size, el=8), "(b) with flip_v: v -> 1 - v", "atlas: leaves top, bark bottom"),
         caption(render_model(A, R, "bus_raw", size=size), "(c) bus as downloaded", "1 material, no UVs, no MTL"),
         caption(render_model(A, R, "bus", size=size, tints={"default": man["palettes"]["bus_paint"][0]}),
                 "(d) box-projected livery", "uv = ((z or x) - min, y - min) / extent")]
    liv = Image.open(ROOT / "assets" / "textures" / "bus_livery.png").convert("RGB")
    liv = liv.resize((size[0], int(size[0] * liv.height / liv.width)))
    pad = Image.new("RGB", size, "white")
    pad.paste(liv, (0, (size[1] - liv.height) // 2))
    t.append(caption(pad, "(e) bus_livery.png", "procedural, tinted per instance"))
    save(grid(t, 5), "uv_fixes.jpg")


def texture_figure(A: AssetLibrary, R: Renderer):
    """Photographic facade: colour, metalness-derived window mask, building by day and night; road base."""
    tex = A["building_block"].options.get("textures", [])
    if not tex or not tex[0].startswith("downloaded/"):
        return
    name = tex[0]
    img = Image.open(ROOT / "assets" / "textures" / name)
    size = (400, 330)
    crop = lambda im: im.crop((0, 0, im.width // 2, im.height // 2)).resize((size[1], size[1]))
    pad = lambda im: (lambda c: (c.paste(im, ((size[0] - im.width) // 2, 0)), c)[1])(Image.new("RGB", size, "white"))
    tp = A["building_block"].options["texture_params"][name]
    cells, tile = tp["cells"], [1 / v for v in tp["uv_scale"]]
    t = [caption(pad(crop(img.convert("RGB"))), "(a) facade colour (1/4 of the tile)", name.split("/")[-1]),
         caption(pad(crop(img.getchannel("A").convert("RGB"))), "(b) alpha = metalness > 0.5",
                 f"{cells[0]} columns x {cells[1]} floors per tile"),
         caption(render_model(A, R, "building_block", size=size, scale=[16.0, 22.8, 12.0], textures={"facade": name},
                              yaw=-30, el=10), "(c) day", f"tile {tile[0]:.1f} x {tile[1]:.1f} m, 3.2 m per floor")]
    night = dict(GALLERY_ENV, time_of_day="night", sun_elevation=35, sun_intensity=0.1, ambient_intensity=0.25,
                 sun_color=[0.6, 0.68, 1.0], sky_zenith=[0.02, 0.03, 0.08], sky_horizon=[0.10, 0.12, 0.20],
                 ambient_color=[0.2, 0.25, 0.4], window_lights=0.45, exposure=1.8, shadows=False)
    t.append(caption(render_model(A, R, "building_block", size=size, scale=[16.0, 22.8, 12.0], textures={"facade": name},
                                  yaw=-30, el=10, env=night), "(d) night", "45 % of the window cells lit"))
    road = Image.open(ROOT / "assets" / "textures" / "road_4lane.png").convert("RGB")
    w = road.width
    t.append(caption(pad(road.crop((int(w * 0.36), 0, int(w * 0.64), int(w * 0.28))).resize((size[1], size[1]))),
                     "(e) road texture (detail)", "photo asphalt + painted markings"))
    save(grid(t, 5), "textures.jpg")


def loader_table():
    """Measured loader statistics of every downloaded file -> figures/data/loader_table.tex (table rows)."""
    import time
    from urbansynth import loaders
    DATA.mkdir(parents=True, exist_ok=True)
    man = json.loads((ROOT / "assets" / "models" / "manifest.json").read_text())
    files = {}
    for k, e in man["models"].items():
        if e.get("source", {}).get("origin", "procedural") != "procedural":
            files.setdefault(e["file"], []).append(k)
    rows, summary = [], {}
    A = AssetLibrary()
    for f, keys in files.items():
        path = (ROOT / "assets" / "models" / f).resolve()
        if path.suffix.lower() == ".obj":
            loaders._RAW_MEMO.clear()
            t0 = time.perf_counter()
            raw = loaders._parse_obj_text(path)
            t_parse = time.perf_counter() - t0
            loaders.parse_obj(path)                      # make sure the cache exists
            loaders._RAW_MEMO.clear()
            t0 = time.perf_counter()
            loaders.parse_obj(path)
            t_cache = time.perf_counter() - t0
            st = raw.stats
            ps = {int(k): v for k, v in st["polygon_sizes"].items()}
            polys = f"{ps.get(3, 0):,} / {ps.get(4, 0):,} / {sum(v for k, v in ps.items() if k > 4):,}"
            verts, nobj, nmat = st["vertices"], len(raw.obj_names) - 1, len(raw.mat_names) - 1
            tris = st["triangles"]
            forms = ", ".join(st["forms"])
        else:
            t0 = time.perf_counter()
            m = loaders.load_ply(path)
            t_parse = time.perf_counter() - t0
            t_cache = float("nan")
            verts, tris, nobj, nmat = len(m.positions), m.triangle_count, 1, 1
            polys = f"{m.stats['faces']:,} / 0 / 0"
            forms = m.stats["format"].replace("_", " ")
        loaders._RAW_MEMO.clear()
        t0 = time.perf_counter()
        kept = sum(A[k].mesh.triangle_count for k in keys)      # cached raw parse -> GPU-ready meshes
        t_build = time.perf_counter() - t0
        mb = path.stat().st_size / 1e6
        name = path.name.replace("uploads_files_2787791_", "").replace("Mustang 13.04.2021 Compressed", "Mustang...Compressed")
        rows.append(f"\\code{{{name}}} & {mb:.1f} & {verts:,} & {polys} & {tris:,} & {kept:,} & {nobj} & {nmat} & "
                    f"{t_parse:.2f} & {t_build:.2f}\\\\")
        summary[name] = dict(keys=keys, mb=round(mb, 1), vertices=verts, polygons=polys, triangles=tris, kept=kept,
                             objects=nobj, materials=nmat, forms=forms, parse_s=round(t_parse, 2), cache_s=round(t_cache, 2),
                             load_cached_s=round(t_build, 2))
    (DATA / "loader_table.tex").write_text("% generated by tools/make_report_figures.py - do not edit\n" + "\n".join(rows) + "\n")
    (DATA / "loader_stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    lib = {"models": len(A.models), "downloaded": sum(not m.procedural for m in A.models.values()),
           "procedural": sum(m.procedural for m in A.models.values()),
           "files_downloaded": len(files), "triangles_total": sum(A[k].mesh.triangle_count for k in A.models)}
    return lib


def _gen_for(A, cfg, rig):
    """Generator whose camera rig is fixed *before* traffic placement (keeps the ego footprint free)."""
    import copy
    c = copy.deepcopy(cfg)
    c["camera"]["modes"] = {rig: 1.0}
    c["image"].update(width=640, height=360)
    return StreetGenerator(A, c)


def conditions(A, R, cfg):
    gen = _gen_for(A, cfg, "dashcam")
    tods = ["morning", "noon", "afternoon", "sunset", "overcast", "night"]
    tiles = []
    for tod in tods:
        s = gen.generate(42)
        s.environment = gen.sample_environment(np.random.default_rng(5), tod)
        s.environment.noise_std = 0
        tiles.append(caption(Image.fromarray(R.render(s, labels=False).rgb), tod))
    save(grid(tiles, 3), "time_of_day.jpg")
    tiles = []
    for rig, seed in (("dashcam", 3), ("cctv", 9), ("drone", 6)):
        s = _gen_for(A, cfg, rig).generate(77 + seed)
        s.environment = gen.sample_environment(np.random.default_rng(2), "afternoon")
        tiles.append(caption(Image.fromarray(R.render(s, labels=False).rgb), f"{rig} camera",
                             f"h = {s.camera.position[1]:.1f} m, pitch = {s.camera.pitch:.0f} deg, fov = {s.camera.fov_y:.0f} deg"))
    s = gen.generate(78)
    s.environment = gen.sample_environment(np.random.default_rng(2), "overcast")
    s.environment.fog_density = 0.022
    tiles.append(caption(Image.fromarray(R.render(s, labels=False).rgb), "heavy fog", "fog density 0.022 / m"))
    save(grid(tiles, 2), "camera_rigs.jpg")


# --------------------------------------------------------------------------------------
def label_panels():
    ds = OUT / "urban_street_static"
    metas = sorted((ds / "metadata").glob("*.json"))
    picks = {}
    for mp in metas:                                         # one example per camera rig / lighting
        m = json.loads(mp.read_text())
        key = (m["camera"]["mode"], m["environment"]["time_of_day"] == "night")
        if key not in picks and m["statistics"]["num_annotated"] >= 8:
            picks[key] = mp
    for k, (key, mp) in enumerate(sorted(picks.items())):
        m = json.loads(mp.read_text())
        f = m["files"]
        ims = [np.asarray(Image.open(ds / f[x]).convert("RGB")) for x in ("image", "depth_vis", "semantic_color")]
        ims.append(np.asarray(Image.open(ds / "vis" / f"{mp.stem}.png").convert("RGB")))
        p = panel(ims, ["(a) RGB", "(b) Depth", "(c) Semantic mask", "(d) Boxes + instances"], 480)
        save(Image.fromarray(p), f"panel_{key[0]}{'_night' if key[1] else ''}.jpg")
    # full-resolution example of every modality for one frame
    mp = picks.get(("dashcam", False), metas[0])
    m = json.loads(mp.read_text())
    f = m["files"]
    depth = np.load(ds / f["depth"])["depth"]
    tiles = [
        caption(Image.open(ds / f["image"]).convert("RGB").resize((640, 360)), "RGB image", f["image"]),
        caption(Image.open(ds / "vis" / f"{mp.stem}.png").convert("RGB").resize((640, 360)), "COCO / YOLO boxes + polygons", f"vis/{mp.stem}.png"),
        caption(Image.open(ds / f["depth_vis"]).convert("RGB").resize((640, 360)), "Depth (grey, log scale)", f["depth"]),
        caption(Image.fromarray(colorize_depth(depth, cmap="turbo")).resize((640, 360)), "Depth (turbo colour map)", f["depth_png16"]),
        caption(Image.open(ds / f["semantic_color"]).convert("RGB").resize((640, 360)), "Semantic segmentation", f["semantic"]),
        caption(Image.open(ds / f["instance_color"]).convert("RGB").resize((640, 360)), "Instance segmentation", f["instance"]),
    ]
    save(grid(tiles, 2), "modalities.jpg")
    ims = [np.asarray(Image.open(ds / f[x]).convert("RGB")) for x in ("image", "depth_vis", "semantic_color")]
    ims.append(np.asarray(Image.open(ds / "vis" / f"{mp.stem}.png").convert("RGB")))
    save(Image.fromarray(panel(ims, ["RGB image", "Depth map", "Semantic segmentation", "Boxes + instance masks"], 486)),
         "teaser.jpg")
    return mp.stem


def dataset_gallery():
    ds = OUT / "urban_street_static"
    imgs = sorted((ds / "images").glob("*.png"))
    sel = imgs[:: max(1, len(imgs) // 24)][:24]
    tiles = []
    for p in sel:
        m = json.loads((ds / "metadata" / f"{p.stem}.json").read_text())
        tiles.append(caption(Image.open(p).convert("RGB").resize((400, 225)), p.name,
                             f"{m['camera']['mode']}, {m['environment']['time_of_day']}, {m['statistics']['num_annotated']} objects"))
    save(grid(tiles, 4, 6), "dataset_gallery.jpg", quality=85)


def sequence_strip():
    ds = OUT / "urban_street_sequences"
    seqs = sorted({p.stem.split("_")[0] for p in (ds / "vis").glob("*.png")})
    for s in seqs[:2]:
        frames = sorted((ds / "vis").glob(f"{s}_*.png"))
        sel = [frames[i] for i in np.linspace(0, len(frames) - 1, 4).astype(int)]
        tiles = [caption(Image.open(p).convert("RGB").resize((560, 315)), f"frame {int(p.stem.split('_')[1])}",
                         f"t = {int(p.stem.split('_')[1]) / 10:.1f} s") for p in sel]
        save(grid(tiles, 2), f"sequence_{s}.jpg")


def manual_scenes():
    ds = OUT / "manual_scenes"
    tiles = []
    for name in ("rush_hour_red_light", "cctv_crossing_sunset"):
        if (ds / "vis" / f"{name}.png").exists():
            tiles.append(caption(Image.open(ds / "images" / f"{name}.png").convert("RGB").resize((640, 360)), name, "RGB"))
            tiles.append(caption(Image.open(ds / "vis" / f"{name}.png").convert("RGB").resize((640, 360)), name, "labels"))
    if tiles:
        save(grid(tiles, 2), "manual_scenes.jpg")


# --------------------------------------------------------------------------------------
def statistics():
    DATA.mkdir(parents=True, exist_ok=True)
    ds = OUT / "urban_street_static"
    rows = list(csv.DictReader(open(ds / "objects.csv")))
    frames = list(csv.DictReader(open(ds / "frames.csv")))
    ann = [r for r in rows if r["annotated"] == "1"]
    classes = ["car", "motorcycle", "person", "bus", "truck", "bicycle", "traffic_light", "traffic_sign"]
    cnt = Counter(r["class"] for r in ann)
    with open(DATA / "class_counts.dat", "w") as f:
        f.write("class count\n")
        for c in classes:
            f.write(f"{c.replace('_', '-')} {cnt.get(c, 0)}\n")
    occ = np.array([float(r["occlusion"]) for r in ann])
    hist, edges = np.histogram(occ, bins=10, range=(0, 1))
    with open(DATA / "occlusion_hist.dat", "w") as f:
        f.write("bin count\n")
        for h, e in zip(hist, edges):
            f.write(f"{e + 0.05:.2f} {h}\n")
    dist = np.array([float(r["distance_m"]) for r in ann])
    hist, edges = np.histogram(dist, bins=16, range=(0, 160))
    with open(DATA / "distance_hist.dat", "w") as f:
        f.write("bin count\n")
        for h, e in zip(hist, edges):
            f.write(f"{e + 5:.0f} {h}\n")
    per_img = Counter(r["image_id"] for r in ann)
    tod = Counter(r["time_of_day"] for r in frames)
    rig = Counter(r["camera_mode"] for r in frames)
    render_ms = np.array([float(r["render_ms"]) for r in frames])
    scenes = [json.loads(p.read_text()) for p in sorted((ds / "scenes").glob("*.json"))]
    n_obj = np.array([len(sc["objects"]) for sc in scenes])
    lib = AssetLibrary()
    n_tri = np.array([sum(lib[o["model"]].mesh.triangle_count for o in sc["objects"] if o["model"] in lib) for sc in scenes])
    info = json.loads((ds / "dataset_info.json").read_text())
    seq_info = json.loads((OUT / "urban_street_sequences" / "dataset_info.json").read_text()) \
        if (OUT / "urban_street_sequences" / "dataset_info.json").exists() else None
    with open(DATA / "time_of_day.dat", "w") as f:
        f.write("tod count\n")
        for k in ("morning", "noon", "afternoon", "sunset", "overcast", "night"):
            f.write(f"{k} {tod.get(k, 0)}\n")
    stats = {
        "images": len(frames), "annotations": len(ann), "all_instances": len(rows),
        "per_class": {c: cnt.get(c, 0) for c in classes},
        "objects_per_image_mean": round(float(np.mean(list(per_img.values()))), 1),
        "objects_per_image_max": int(max(per_img.values())),
        "occlusion_mean": round(float(occ.mean()), 3), "occluded_over_50pct": int((occ > 0.5).sum()),
        "distance_median": round(float(np.median(dist)), 1),
        "time_of_day": dict(tod), "camera_modes": dict(rig),
        "render_ms_mean": round(float(render_ms.mean()), 1),
        "render_ms_median": round(float(np.median(render_ms)), 1),
        "scene_objects_p10_p90": [int(np.percentile(n_obj, 10)), int(np.percentile(n_obj, 90))],
        "scene_triangles_p10_p90": [int(np.percentile(n_tri, 10)), int(np.percentile(n_tri, 90))],
        "seconds_total": info["statistics"]["seconds"],
        "seconds_per_image": round(info["statistics"]["seconds"] / max(len(frames), 1), 2),
        "sequence_stats": seq_info["statistics"] if seq_info else None,
    }
    from urbansynth.validate import validate
    val = {}
    for name in ("urban_street_static", "urban_street_sequences", "manual_scenes"):
        if (OUT / name).exists():
            val[name] = validate(OUT / name, verbose=False)
    stats["validation"] = val
    (DATA / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    mac = {
        "StatImages": stats["images"], "StatAnnotations": stats["annotations"], "StatInstances": stats["all_instances"],
        "StatObjPerImg": stats["objects_per_image_mean"], "StatObjPerImgMax": stats["objects_per_image_max"],
        "StatOccMean": f"{stats['occlusion_mean'] * 100:.0f}", "StatOccHalf": stats["occluded_over_50pct"],
        "StatDistMedian": stats["distance_median"], "StatRenderMs": stats["render_ms_median"],
        "StatObjsLo": stats["scene_objects_p10_p90"][0], "StatObjsHi": stats["scene_objects_p10_p90"][1],
        "StatTrisLo": f"{stats['scene_triangles_p10_p90'][0] / 1e6:.1f}", "StatTrisHi": f"{stats['scene_triangles_p10_p90'][1] / 1e6:.1f}",
        "StatSecPerImg": stats["seconds_per_image"], "StatSeconds": stats["seconds_total"],
    }
    for c, n in stats["per_class"].items():
        mac["Cls" + c.replace("_", "").title().replace("light", "Light").replace("sign", "Sign")] = n
    if stats["sequence_stats"]:
        mac.update(StatSeqImages=stats["sequence_stats"]["images"], StatSeqAnn=stats["sequence_stats"]["annotations"],
                   StatSeqSeconds=stats["sequence_stats"]["seconds"], StatSeqCount=stats["sequence_stats"]["sequences"])
    tags = {"urban_street_static": "Static", "urban_street_sequences": "Seq", "manual_scenes": "Manual"}
    for name, r in val.items():
        t = tags[name]
        mac[f"Val{t}Images"] = r["images_checked"]
        mac[f"Val{t}Anns"] = r["annotations_checked"]
        mac[f"Val{t}Errors"] = sum(r["errors"].values())
        e = r.get("road_plane_reprojection_error_m", {})
        mac[f"Val{t}Mean"] = f"{e.get('mean', 0) * 1000:.2f}"
        mac[f"Val{t}Pnf"] = f"{e.get('p95', 0) * 1000:.2f}"
        mac[f"Val{t}Max"] = f"{e.get('max', 0) * 1000:.1f}"
    if (DATA / "library.json").exists():
        lib = json.loads((DATA / "library.json").read_text())
        mac.update(LibModels=lib["models"], LibDownloaded=lib["downloaded"], LibProcedural=lib["procedural"],
                   LibFiles=lib["files_downloaded"], LibTris=f"{lib['triangles_total'] / 1e6:.2f}")
    with open(DATA / "numbers.tex", "w") as f:
        f.write("% generated by tools/make_report_figures.py - do not edit\n")
        for k, v in mac.items():
            v = f"{v:,}" if isinstance(v, int) else v           # 2,294 like the rest of the report
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def compact_json(obj, indent=0) -> str:
    """JSON with scalar lists / small dicts on one line (readable listings in the report)."""
    pad = " " * indent
    if isinstance(obj, dict):
        if all(not isinstance(v, (dict, list)) for v in obj.values()) and len(json.dumps(obj)) < 70:
            return json.dumps(obj)
        items = [f'{pad} "{k}": {compact_json(v, indent + 1)}' for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if all(not isinstance(v, (dict, list)) for v in obj):
            return "[" + ", ".join(json.dumps(v) for v in obj) + "]"
        items = [f"{pad} {compact_json(v, indent + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj)


def snippets(stem: str):
    """Real excerpts of every label format, \\lstinputlisting-ed by the report."""
    ds = OUT / "urban_street_static"
    DATA.mkdir(parents=True, exist_ok=True)
    yolo = (ds / "labels" / f"{stem}.txt").read_text().splitlines()
    (DATA / "snippet_yolo.txt").write_text("\n".join(yolo[:5]) + "\n")
    seg = (ds / "labels_seg" / f"{stem}.txt").read_text().splitlines()[0].split()
    (DATA / "snippet_yoloseg.txt").write_text(" ".join(seg[:13]) + " ...\n")
    coco = json.loads((ds / "annotations" / "instances_train.json").read_text())
    if not any(i["file_name"].startswith(stem) for i in coco["images"]):
        coco = json.loads((ds / "annotations" / "instances_val.json").read_text())
    im = next((i for i in coco["images"] if i["file_name"].startswith(stem)), coco["images"][0])
    ann = next(a for a in coco["annotations"] if a["image_id"] == im["id"])
    ann = dict(ann)
    ann["segmentation"] = [ann["segmentation"][0][:8] + ["..."]]
    im = {k: im[k] for k in ("id", "file_name", "width", "height", "depth_file", "camera_mode", "time_of_day")}
    txt = compact_json({"images": [im], "annotations": [ann], "categories": coco["categories"][:2] + ["..."]})
    (DATA / "snippet_coco.json").write_text(txt.replace('"..."', "..."))
    meta = json.loads((ds / "metadata" / f"{stem}.json").read_text())
    obj = next(o for o in meta["objects"] if o["annotated"] and o["class"] == "car")
    obj = {k: obj[k] for k in ("track_id", "class", "model", "bbox_xywh", "visible_pixels", "amodal_pixels", "occlusion",
                               "truncation", "distance_m", "position_world", "yaw_deg", "dimensions_m", "center_camera_cv",
                               "speed_mps", "attributes")}
    cam = {k: meta["camera"][k] for k in ("mode", "position_world", "yaw_deg", "pitch_deg", "fov_y_deg", "intrinsics_K",
                                          "extrinsics_world_to_camera_opencv")}
    env = {k: meta["environment"][k] for k in ("time_of_day", "sun_elevation", "sun_azimuth", "fog_density", "exposure")}
    txt = compact_json({"camera": cam, "environment": env, "objects": [obj, "..."], "captions": meta["captions"][:1]})
    (DATA / "snippet_meta.json").write_text(txt.replace('"..."', "..."))
    seqs = sorted((OUT / "urban_street_sequences" / "tracking").glob("*/gt/gt.txt"))
    if seqs:
        (DATA / "snippet_mot.txt").write_text("\n".join(seqs[0].read_text().splitlines()[:6]) + "\n")
    caps = [json.loads(l) for l in (ds / "captions.jsonl").read_text().splitlines()]
    cap = next((c for c in caps if stem in c["image"]), caps[0])
    (DATA / "snippet_captions.txt").write_text("\n".join(f"- {c}" for c in cap["captions"]) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "default.json")
    win = create_context(64, 64, visible=False)
    A = AssetLibrary()
    R = Renderer(A, 640, 360, 4, 4096)
    only = set(sys.argv[1:])
    lib = None
    if not only or "gallery" in only:
        asset_gallery(A, R)
        import_pipeline()
        fbx_figure()
        uv_fixes()
        R.resize(640, 360)
        texture_figure(A, R)
    if not only or "loader" in only:
        lib = loader_table()
    if not only or "conditions" in only:
        R.resize(640, 360)
        conditions(A, R, cfg)
    destroy_context(win)
    if lib:
        (DATA / "library.json").write_text(json.dumps(lib, indent=1))
    if only and not only & {"data"}:
        return
    if (OUT / "urban_street_static").exists():
        stem = label_panels()
        dataset_gallery()
        statistics()
        snippets(stem)
    if (OUT / "urban_street_sequences").exists():
        sequence_strip()
    manual_scenes()


if __name__ == "__main__":
    main()
