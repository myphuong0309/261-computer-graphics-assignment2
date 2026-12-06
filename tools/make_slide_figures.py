#!/usr/bin/env python3
"""Produce the mechanism figures of the report and the presentation (report/report.tex, slide/slides.tex).

  python tools/make_slide_figures.py          (after tools/make_report_figures.py)

New figures that explain mechanisms are rendered with the project's own renderer:
  passes.jpg       the buffers of the five render passes of one frame
  amodal.jpg       visible vs. un-occluded (amodal) mask of an occluded car -> occlusion ratio
  backproject.jpg  depth + K + extrinsics -> coloured 3D points seen from another viewpoint
  residual.jpg     validator check 6: road pixels back-projected onto y = 0 (float vs. 16-bit depth)
  topdown.jpg      collision-free placement: the footprints every object reserves, seen from above
  facade_cells.jpg window mask -> window columns / floors of a photographic facade tile
The report figures reused by the slides are copied, so slide/ compiles on its own.
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import urbansynth  # noqa: E402,F401  (sets the GLFW/PyOpenGL platform)
from OpenGL import GL  # noqa: E402
from urbansynth.assets import AssetLibrary  # noqa: E402
from urbansynth.config import load_config  # noqa: E402
from urbansynth.generator import Occupancy, StreetGenerator  # noqa: E402
from urbansynth.gl_context import create_context, destroy_context  # noqa: E402
from urbansynth.labels import semantic_map  # noqa: E402
from urbansynth.renderer import Renderer  # noqa: E402
from urbansynth.visualize import colorize_depth, colorize_semantic  # noqa: E402

FIG = ROOT / "slide" / "figures"
REPORT_FIG = ROOT / "report" / "figures"
TEX = ROOT / "assets" / "textures" / "downloaded"
W, H = 960, 540
REPORT_ALSO = {"passes.jpg", "amodal.jpg", "backproject.jpg", "residual.jpg", "topdown.jpg", "facade_cells.jpg"}
REUSED = ["logo.png", "teaser.jpg", "modalities.jpg", "assets_downloaded.jpg", "assets_procedural.jpg",
          "import_pipeline.jpg", "fbx_convert.jpg", "uv_fixes.jpg", "textures.jpg", "time_of_day.jpg",
          "camera_rigs.jpg", "sequence_seq000.jpg", "sequence_seq001.jpg", "manual_scenes.jpg",
          "dataset_gallery.jpg", "panel_dashcam.jpg", "panel_cctv_night.jpg", "panel_drone.jpg",
          "viewer_rgb.jpg", "viewer_select.jpg", "viewer_edit.jpg", "viewer_labels_edit.jpg",
          "viewer_depth.jpg", "viewer_sem.jpg", "viewer_inst.jpg"]


def font(size, bold=False):
    for name in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),):
        for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/usr/share/fonts/dejavu"):
            p = Path(d) / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def label(img: Image.Image, text: str, sub: str = "") -> Image.Image:
    """Image with a caption strip below it."""
    f, fs = font(max(15, img.width // 32), True), font(max(12, img.width // 44))
    h = f.size + (fs.size + 6 if sub else 0) + 14
    out = Image.new("RGB", (img.width, img.height + h), "white")
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((img.width / 2, img.height + 6), text, fill=(20, 20, 20), font=f, anchor="ma")
    if sub:
        d.text((img.width / 2, img.height + 10 + f.size), sub, fill=(90, 90, 90), font=fs, anchor="ma")
    return out


def grid(tiles, cols, gap=10):
    w = max(t.width for t in tiles)
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    hs = [max(t.height for t in r) for r in rows]
    out = Image.new("RGB", (cols * w + (cols - 1) * gap, sum(hs) + (len(rows) - 1) * gap), "white")
    y = 0
    for r, h in zip(rows, hs):
        for i, t in enumerate(r):
            out.paste(t, (i * (w + gap), y))
        y += h + gap
    return out


def save(img: Image.Image, name: str, quality=90):
    """Mechanism figures are used by both the slides and the report."""
    img.save(FIG / name, quality=quality)
    if name in REPORT_ALSO:
        img.save(REPORT_FIG / name, quality=quality)
    print(f"  wrote slide/figures/{name}{' (+ report/figures)' if name in REPORT_ALSO else ''}  {img.width}x{img.height}")


def false_colour(ids: np.ndarray) -> np.ndarray:
    """Every label id its own colour (hash), sky black: what the R32UI buffer holds."""
    u, inv = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(11)
    cols = rng.integers(50, 256, (len(u), 3)).astype(np.uint8)
    cols[u == 0] = 0
    return cols[inv.reshape(ids.shape)]


def read_shadow_map(R: Renderer) -> np.ndarray:
    t = R.targets
    GL.glBindTexture(GL.GL_TEXTURE_2D, t.shadow_tex)
    buf = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return np.frombuffer(buf, np.float32).reshape(t.shadow_size, t.shadow_size)[::-1]


def scene_for(gen: StreetGenerator, seed: int, tod: str, env_seed: int = 5):
    s = gen.generate(seed)
    s.environment = gen.sample_environment(np.random.default_rng(env_seed), tod)
    s.environment.noise_std = 0
    s.environment.fog_density = min(s.environment.fog_density, 0.004)
    return s


def generator(A, cfg, rig="dashcam", w=W, h=H):
    c = copy.deepcopy(cfg)
    c["camera"]["modes"] = {rig: 1.0}
    c["image"].update(width=w, height=h)
    return StreetGenerator(A, c)


# --------------------------------------------------------------------------------------
def pick_occluded(A, s, fr, lo=0.35, hi=0.8, min_area=2500):
    vis = np.bincount(fr.ids.ravel(), minlength=max(fr.labels) + 1)
    best = None
    for lid, info in fr.labels.items():
        if info.class_name not in ("car", "bus", "truck") or lid not in fr.amodal:
            continue
        a, v = fr.amodal[lid], int(vis[lid])
        if a < min_area or v == 0:
            continue
        occ = 1 - v / a
        if lo <= occ <= hi and (best is None or a > best[2]):
            best = (lid, v, a, occ, info)
    return best


def passes_and_amodal(A, R, cfg):
    gen = generator(A, cfg)
    chosen = None
    for seed in (42, 7, 12, 21, 33, 5, 61, 88, 104, 15):
        s = scene_for(gen, seed, "afternoon")
        fr = R.render(s)
        b = pick_occluded(A, s, fr)
        if b:
            chosen = (seed, s, fr, b)
            break
    seed, s, fr, (lid, v, a, occ, info) = chosen
    print(f"  passes: seed {seed}, occluded {info.model} uid {info.uid}: |V|={v} |A|={a} occ={occ:.2f}")
    # 1 shadow map (re-render so the shadow texture belongs to this scene)
    R.render(s, labels=False)
    sm = read_shadow_map(R)
    valid = sm < 0.99999
    g = np.ones_like(sm)                                      # rank-equalised: small casters stay visible
    if valid.any():
        r = np.argsort(np.argsort(sm[valid]))
        g[valid] = 0.12 + 0.78 * r / max(len(r) - 1, 1)
    g = (255 * g).astype(np.uint8)
    shadow = Image.fromarray(g).resize((H, H), Image.LANCZOS)
    shadow_tile = Image.new("RGB", (W, H), "white")
    shadow_tile.paste(shadow.convert("RGB"), ((W - H) // 2, 0))
    # 2 sky pass only
    sky = copy.deepcopy(s)
    sky.objects = []
    sky_rgb = R.render(sky, labels=False).rgb
    # 3-5 beauty, label ids, depth
    rgb = fr.rgb
    ids = false_colour(fr.ids)
    depth = colorize_depth(fr.depth, cmap="turbo")
    # 6 amodal: the object alone vs. its visible part
    alone = copy.deepcopy(s)
    obj = alone.by_uid(info.uid)
    alone.objects = [obj]
    fa = R.render(alone, amodal=False)
    amask = fa.ids > 0
    vmask = fr.ids == lid
    ov = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
    ov[amask & ~vmask] = (np.array([230, 60, 60]) * 0.85 + ov[amask & ~vmask] * 0.15).astype(np.uint8)
    ov[vmask] = (np.array([60, 200, 90]) * 0.85 + ov[vmask] * 0.15).astype(np.uint8)
    tiles = [
        label(shadow_tile, "1. Shadow pass", "DEPTH24 4096² from the sun (orthographic)"),
        label(Image.fromarray(sky_rgb), "2. Sky pass", "full-screen triangle, analytic sky"),
        label(Image.fromarray(rgb), "3. Beauty pass", "RGBA8, 4× MSAA, shading + shadows"),
        label(Image.fromarray(ids), "4a. Label pass: R32UI ids", "one id per instance / part, no MSAA"),
        label(Image.fromarray(depth), "4b. Label pass: R32F depth", "metric z-depth (turbo)"),
        label(Image.fromarray(ov), "5. Amodal pass", f"green: visible |V|, red: hidden part of |A| ({info.class_name})"),
    ]
    save(grid(tiles, 3), "passes.jpg", 88)

    # amodal close-up
    ys, xs = np.nonzero(amask | vmask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, (y1 - y0) * 4 / 3) * 0.65 + 20
    bx = (int(max(0, cx - half)), int(max(0, cy - half * 0.75)), int(min(W, cx + half)), int(min(H, cy + half * 0.75)))
    crop = lambda im: Image.fromarray(im).crop(bx).resize((480, 360), Image.LANCZOS)  # noqa: E731
    vis_only = rgb.copy()
    vis_only[vmask] = (np.array([60, 200, 90]) * 0.6 + vis_only[vmask] * 0.4).astype(np.uint8)
    alone_rgb = fa.rgb.copy()
    am = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
    am[amask] = (np.array([230, 60, 60]) * 0.6 + rgb[amask] * 0.4).astype(np.uint8)
    am[vmask] = (np.array([60, 200, 90]) * 0.6 + rgb[vmask] * 0.4).astype(np.uint8)
    t = [label(crop(rgb), "(a) RGB"),
         label(crop(vis_only), "(b) visible mask V", f"label buffer: |V| = {v:,} px"),
         label(crop(alone_rgb), "(c) object drawn alone", f"occlusion query: |A| = {a:,} px"),
         label(crop(am), "(d) occlusion = 1 − |V| / |A|", f"= 1 − {v:,} / {a:,} = {occ:.2f}")]
    save(grid(t, 4), "amodal.jpg", 90)
    return s, fr


def backproject(A, R, s, fr):
    cam = s.camera
    K, E = cam.intrinsics(), cam.extrinsics_cv()
    d = fr.depth
    v, u = np.nonzero((d > 0) & (d < 70))
    sel = np.arange(len(u))[::2]
    u, v = u[sel], v[sel]
    z = d[v, u]
    Xc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    Xw = (E[:3, :3].T @ (Xc - E[:3, 3:4])).T
    col = fr.rgb[v, u]
    # virtual camera: up and to the side, looking at the middle of the cloud
    vc = copy.deepcopy(cam)
    vc.width, vc.height = 1200, 640
    p = np.asarray(cam.position, float)
    fwd = cam.forward()
    fwd = np.array([fwd[0], 0, fwd[2]]) / max(np.hypot(fwd[0], fwd[2]), 1e-6)
    right = np.array([-fwd[2], 0, fwd[0]])
    vc.position = list(p - fwd * 12 + right * 16 + np.array([0, 13, 0]))
    vc.look_at(p + fwd * 22)
    vc.fov_y = 58
    uv, zz = vc.project(Xw)
    ok = (zz > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < vc.width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < vc.height - 1)
    uv, zz, colk = uv[ok], zz[ok], col[ok]
    order = np.argsort(-zz)                                   # far first, near overwrite (painter + 2x2 splat)
    img = np.full((vc.height, vc.width, 3), 245, np.uint8)
    ui, vi = uv[order, 0].astype(int), uv[order, 1].astype(int)
    for dx in (0, 1):
        for dy in (0, 1):
            img[np.minimum(vi + dy, vc.height - 1), np.minimum(ui + dx, vc.width - 1)] = colk[order]
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    # camera frustum of the original camera (near pyramid, 6 m)
    corners = []
    for (cu, cv_) in ((0, 0), (cam.width, 0), (cam.width, cam.height), (0, cam.height)):
        zc = 6.0
        xc = np.array([(cu - K[0, 2]) / K[0, 0] * zc, (cv_ - K[1, 2]) / K[1, 1] * zc, zc])
        corners.append(E[:3, :3].T @ (xc - E[:3, 3]))
    pts, _ = vc.project(np.vstack([p] + corners))
    pts = [tuple(q) for q in pts]
    for q in pts[1:]:
        dr.line([pts[0], q], fill=(220, 30, 30), width=3)
    dr.line(pts[1:] + [pts[1]], fill=(220, 30, 30), width=3)
    dr.text((pts[0][0] + 10, pts[0][1] + 6), "camera (K, [R|t])", fill=(200, 20, 20), font=font(22, True))
    left = Image.fromarray(fr.rgb).resize((480, 270))
    dep = Image.fromarray(colorize_depth(d, cmap="turbo")).resize((480, 270))
    col_left = Image.new("RGB", (480, 640), "white")
    col_left.paste(label(left, "RGB"), (0, 0))
    col_left.paste(label(dep, "depth d(u,v)"), (0, 320))
    im = im.crop((150, 40, vc.width - 150, vc.height))
    out = Image.new("RGB", (480 + 16 + im.width, 640), "white")
    out.paste(col_left, (0, 0))
    out.paste(im, (496, 40))
    ImageDraw.Draw(out).text((496 + im.width // 2, 8), "back-projected points X = Rᵀ(d K⁻¹[u v 1]ᵀ − t), new viewpoint",
                             fill=(30, 30, 30), font=font(22, True), anchor="ma")
    save(out, "backproject.jpg", 90)


def residual(A, R, s, fr):
    cam = s.camera
    K, E = cam.intrinsics(), cam.extrinsics_cv()
    sem = semantic_map(fr)
    road = (sem == 1) & (fr.depth > 0) & (fr.depth < 80)
    v, u = np.nonzero(road)

    def err(depth):
        z = depth[v, u]
        Xc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
        Xw = E[:3, :3].T @ (Xc - E[:3, 3:4])
        return np.abs(Xw[1]) * 1000.0                         # mm

    import cv2
    tiles = []
    d16 = np.round(fr.depth * 256.0) / 256.0                   # what the 16-bit PNG stores
    for name, dd in (("float32 depth (.npz)", fr.depth), ("16-bit PNG depth (d × 256)", d16)):
        e = err(dd)
        img = (np.asarray(Image.fromarray(fr.rgb).convert("L").convert("RGB")) * 0.55).astype(np.uint8)
        vmax = 5.0
        c = cv2.applyColorMap((np.clip(e / vmax, 0, 1) * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
        img[v, u] = c
        sub = f"|y| of road pixels: mean {e.mean():.2f} mm, p95 {np.percentile(e, 95):.2f} mm, p99 {np.percentile(e, 99):.2f} mm"
        tiles.append(label(Image.fromarray(img), name, sub))
    g = grid(tiles, 2)
    bar_w = 400
    bar = np.linspace(0, 1, bar_w)
    cb = cv2.applyColorMap((bar * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
    out = Image.new("RGB", (g.width, g.height + 50), "white")
    out.paste(g, (0, 0))
    out.paste(Image.fromarray(np.repeat(cb[None], 16, 0)), ((g.width - bar_w) // 2, g.height + 8))
    dr = ImageDraw.Draw(out)
    f = font(16)
    dr.text(((g.width - bar_w) // 2 - 8, g.height + 16), "0 mm", fill=(0, 0, 0), font=f, anchor="rm")
    dr.text(((g.width + bar_w) // 2 + 8, g.height + 16), "≥ 5 mm", fill=(0, 0, 0), font=f, anchor="lm")
    save(out, "residual.jpg", 90)


def topdown(A, R, cfg):
    gen = generator(A, cfg, "dashcam", 1600, 640)
    s = gen.generate(42)
    s.environment = gen.sample_environment(np.random.default_rng(3), "noon")
    s.environment.noise_std = 0
    s.environment.fog_density = 0.0
    keep = []
    for o in s.objects:
        cls = A[o.model].cls
        if cls in ("building",):
            continue
        keep.append(o)
    s.objects = keep
    cam = s.camera
    cz = cam.position[2] - 34.0
    cam.mode = "drone"
    cam.position = [0.0, 170.0, cz]
    cam.yaw, cam.pitch, cam.roll = 90.0, -89.99, 0.0
    cam.fov_y = 12.5
    cam.width, cam.height = 1600, 640
    fr = R.render(s, labels=False)
    img = Image.fromarray(fr.rgb)
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    colours = {"car": (40, 90, 255), "bus": (0, 170, 220), "truck": (130, 60, 220), "motorcycle": (255, 140, 0),
               "bicycle": (255, 210, 0), "person": (230, 30, 60), "vegetation": (20, 170, 60),
               "traffic_light": (90, 90, 90), "traffic_sign": (90, 90, 90), "static": (90, 90, 90)}
    margins = {"car": 0.3, "bus": 0.3, "truck": 0.3, "motorcycle": 0.25, "bicycle": 0.25, "person": 0.0}
    for o in s.objects:
        if o.parent is not None:
            continue
        info = A[o.model]
        cls = info.cls
        if cls == "vegetation" and info.options.get("role") in ("tree", None) and "tree" in o.model:
            r = info.radius_below(2.2) * (o.scale[0] if o.scale else 1.0)
            ring = [(o.position[0] + r * math.cos(t), 0.0, o.position[2] + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 40)]
            pts, z = cam.project(np.array(ring))
            if (z > 0).all():
                d.polygon([tuple(q) for q in pts], outline=colours["vegetation"] + (255,), fill=colours["vegetation"] + (60,), width=3)
            continue
        if cls not in margins:
            continue
        x0, x1, z0, z1 = Occupancy.footprint(info.bounds, o.position, o.yaw, margins[cls], o.scale)
        rect = np.array([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]])
        pts, z = cam.project(rect)
        if (z > 0).all():
            c = colours[cls]
            d.polygon([tuple(q) for q in pts], outline=c + (255,), fill=c + (70,), width=3)
    out = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    # legend
    leg = Image.new("RGB", (out.width, 46), "white")
    dl = ImageDraw.Draw(leg)
    f = font(20)
    x = 20
    for name, key in (("car / bus / truck (+0.3 m)", "car"), ("motorbike / bicycle (+0.25 m)", "motorcycle"),
                      ("pedestrian", "person"), ("tree foliage below 2.2 m", "vegetation")):
        dl.rectangle([x, 13, x + 26, 33], fill=colours[key], outline=(0, 0, 0))
        dl.text((x + 34, 23), name, fill=(20, 20, 20), font=f, anchor="lm")
        x += 54 + int(dl.textlength(name, font=f))
    full = Image.new("RGB", (out.width, out.height + leg.height), "white")
    full.paste(out, (0, 0))
    full.paste(leg, (0, out.height))
    save(full, "topdown.jpg", 90)


def facade_cells():
    meta = json.loads((TEX / "textures.json").read_text())["facades"]
    name = "facade_Facade018A.png"
    cols, rows = meta[name]["cells"]
    tw, th = meta[name]["tile_m"]
    im = Image.open(TEX / name)
    rgb = im.convert("RGB").resize((512, 512), Image.LANCZOS)        # RGB first: an RGBA resize premultiplies
    mask = np.asarray(im.getchannel("A").resize((512, 512), Image.LANCZOS)) > 127   # alpha (walls would turn black)
    S = 512
    # (a) colour with the detected cell grid
    a = rgb.copy()
    d = ImageDraw.Draw(a)
    for i in range(1, cols):
        d.line([(i * S / cols, 0), (i * S / cols, S)], fill=(255, 220, 0), width=2)
    for j in range(1, rows):
        d.line([(0, j * S / rows), (S, j * S / rows)], fill=(255, 220, 0), width=2)
    # (b) mask with its column / row mean profiles
    P = 110
    b = Image.new("RGB", (S + P, S + P), "white")
    b.paste(Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB"), (0, 0))
    db = ImageDraw.Draw(b)
    cm, rm = mask.mean(0), mask.mean(1)
    thr_c, thr_r = 0.5 * (cm.min() + cm.max()), 0.5 * (rm.min() + rm.max())
    pts = [(x, S + P - 8 - cm[x] * (P - 20)) for x in range(S)]
    db.line([(0, S + P - 8 - thr_c * (P - 20)), (S, S + P - 8 - thr_c * (P - 20))], fill=(200, 60, 60), width=1)
    db.line(pts, fill=(30, 80, 200), width=2)
    pts = [(S + 8 + rm[y] * (P - 20), y) for y in range(S)]
    db.line([(S + 8 + thr_r * (P - 20), 0), (S + 8 + thr_r * (P - 20), S)], fill=(200, 60, 60), width=1)
    db.line(pts, fill=(30, 80, 200), width=2)
    f = font(17, True)
    db.text((S + P // 2, S + P // 2), f"{cols}×{rows}", fill=(20, 20, 20), font=f, anchor="mm")
    tiles = [label(a.resize((S + P, S + P)), "(a) colour + detected cells", f"{cols} columns × {rows} floors"),
             label(b, "(b) alpha = metalness > 0.5", "column / row means, bright runs counted"),
             ]
    # (c) the resulting physical tile size
    c = Image.new("RGB", (S + P, S + P), "white")
    dc = ImageDraw.Draw(c)
    sc = (S + P - 175) / max(tw, th)
    ox, oy = 150, 30
    c.paste(rgb.resize((int(tw * sc), int(th * sc))), (ox, oy))
    for j in range(rows + 1):
        y = oy + j * th * sc / rows
        dc.line([(ox - 12, y), (ox - 2, y)], fill=(0, 0, 0), width=2)
    dc.text((ox - 18, oy + th * sc / 2), f"{rows} × 3.2 m\n= {th:.1f} m", fill=(20, 20, 20), font=font(16, True), anchor="rm", align="right")
    dc.text((ox + tw * sc / 2, oy + th * sc + 14), f"width {tw:.1f} m (keeps pixel aspect)", fill=(20, 20, 20), font=font(16, True), anchor="ma")
    tiles.append(label(c, "(c) tile size in metres", "floor = 3.2 m, as in the generator"))
    save(grid(tiles, 3), "facade_cells.jpg", 90)


def hero():
    """Busiest dashcam-by-day and CCTV-at-night frames of the static dataset (RGB and label overlay)."""
    ds = ROOT / "output" / "urban_street_static"
    if not ds.exists():
        return
    best = {}
    for mp in sorted((ds / "metadata").glob("*.json")):
        m = json.loads(mp.read_text())
        tod = m["environment"]["time_of_day"]
        if tod not in ("night", "morning", "noon", "afternoon", "overcast"):     # daylight or night, no sunset
            continue
        key = (m["camera"]["mode"], tod == "night")
        n = m["statistics"]["num_annotated"]
        if key in (("dashcam", False), ("cctv", True), ("drone", False)) and n > best.get(key, ("", -1))[1]:
            best[key] = (mp.stem, n)
    for key, (stem, n) in best.items():
        tag = f"{key[0]}{'_night' if key[1] else ''}"
        Image.open(ds / "images" / f"{stem}.png").convert("RGB").save(FIG / f"hero_{tag}_rgb.jpg", quality=90)
        Image.open(ds / "vis" / f"{stem}.png").convert("RGB").save(FIG / f"hero_{tag}_vis.jpg", quality=90)
        print(f"  hero {tag}: {stem} ({n} annotated objects)")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for n in REUSED:
        src = REPORT_FIG / n
        if src.exists():
            shutil.copy2(src, FIG / n)
        else:
            print(f"  missing report figure {n} (run tools/make_report_figures.py first)")
    if (FIG / "logo.png").exists():                          # tight crop of the university logo
        logo = Image.open(FIG / "logo.png").convert("RGBA")
        logo.crop(logo.getbbox()).save(FIG / "logo_bk.png")
    (FIG / "data").mkdir(exist_ok=True)
    for n in ("numbers.tex", "loader_table.tex", "class_counts.dat", "occlusion_hist.dat", "distance_hist.dat", "time_of_day.dat"):
        if (REPORT_FIG / "data" / n).exists():
            shutil.copy2(REPORT_FIG / "data" / n, FIG / "data" / n)
    only = set(sys.argv[1:])
    if not only or "facade" in only:
        facade_cells()
        hero()
    if only and only <= {"facade"}:
        return
    cfg = load_config(ROOT / "configs" / "default.json")
    win = create_context(64, 64, visible=False)
    A = AssetLibrary()
    R = Renderer(A, W, H, 4, 4096)
    if not only or "passes" in only:
        s, fr = passes_and_amodal(A, R, cfg)
        backproject(A, R, s, fr)
        residual(A, R, s, fr)
    if not only or "topdown" in only:
        topdown(A, R, cfg)
    destroy_context(win)


if __name__ == "__main__":
    main()
