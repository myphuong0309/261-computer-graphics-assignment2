"""Visualisations: colourised depth / semantic / instance maps, annotation overlays and
report panels (RGB | depth | segmentation, as in Figure 1 of the assignment)."""
from __future__ import annotations

import cv2
import numpy as np

from .classes import BY_NAME, semantic_palette

_PAL = np.array(semantic_palette(), np.uint8)


def colorize_semantic(sem: np.ndarray) -> np.ndarray:
    return _PAL[sem]


def colorize_depth(depth: np.ndarray, max_depth: float = 150.0, cmap: str = "gray") -> np.ndarray:
    """Log-scaled depth visualisation. gray: near = dark, far/sky = white (like the spec's Fig. 1)."""
    valid = depth > 0
    d = np.clip(np.log1p(depth) / np.log1p(max_depth), 0, 1)
    if cmap == "gray":
        g = (d * 255).astype(np.uint8)
        g[~valid] = 255
        return np.repeat(g[..., None], 3, -1)
    v = ((1.0 - d) * 255).astype(np.uint8)
    out = cv2.applyColorMap(v, cv2.COLORMAP_TURBO)[..., ::-1].copy()
    out[~valid] = 0
    return out


def _id_colors(n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.integers(40, 255, (n, 3)).astype(np.uint8)
    c[0] = 0
    return c


def colorize_instances(inst: np.ndarray) -> np.ndarray:
    """inst: Cityscapes-style uint16 ids. Things get random colours, stuff is darkened class colour."""
    out = (_PAL[np.minimum(inst, 255).astype(np.uint8)] * 0.35).astype(np.uint8)
    things = inst >= 1000
    if things.any():
        uniq, inv = np.unique(inst[things], return_inverse=True)
        cols = _id_colors(len(uniq) + 1)[1:]
        out[things] = cols[inv]
    return out


def draw_overlay(rgb: np.ndarray, ids: np.ndarray, instances: list, show_masks=True, show_ignored=False) -> np.ndarray:
    img = rgb.copy()
    if show_masks:
        tint = img.astype(np.float32)
        for k, inst in enumerate(instances):
            if not inst["annotated"] or "_mask_crop" not in inst:
                continue
            crop, x0, y0 = inst["_mask_crop"]
            col = np.asarray(BY_NAME[inst["class"]].color, np.float32)
            sl = tint[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]]
            sl[crop] = sl[crop] * 0.55 + col * 0.45
        img = tint.astype(np.uint8)
    for inst in instances:
        if not inst["bbox_xyxy"] or (not inst["annotated"] and not show_ignored):
            continue
        x0, y0, x1, y1 = inst["bbox_xyxy"]
        col = tuple(int(c) for c in BY_NAME[inst["class"]].color)
        if not inst["annotated"]:
            col = (128, 128, 128)
        for poly in inst["polygons"]:
            pts = np.asarray(poly, np.float32).reshape(-1, 1, 2).round().astype(np.int32)
            cv2.polylines(img, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), col, 2)
        label = f"{inst['class']} #{inst['track_id']}"
        if inst["occlusion"] > 0.05:
            label += f" occ{inst['occlusion'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(y0 - 3, th + 3)
        cv2.rectangle(img, (x0, ty - th - 3), (x0 + tw + 4, ty + 2), col, -1)
        cv2.putText(img, label, (x0 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def panel(images: list, titles: list, width: int = 640) -> np.ndarray:
    """Horizontal strip of equally sized images with captions underneath."""
    tiles = []
    for im, t in zip(images, titles):
        h = int(im.shape[0] * width / im.shape[1])
        tile = cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA)
        bar = np.full((34, width, 3), 255, np.uint8)
        try:
            from PIL import Image, ImageDraw, ImageFont
            fnt = ImageFont.truetype("DejaVuSans.ttf", 18)
            im = Image.fromarray(bar)
            ImageDraw.Draw(im).text((width // 2, 17), t, fill=(20, 20, 20), font=fnt, anchor="mm")
            bar = np.asarray(im).copy()
        except OSError:
            (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.putText(bar, t, ((width - tw) // 2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
        tiles.append(np.vstack([tile, bar]))
    gap = np.full((tiles[0].shape[0], 8, 3), 255, np.uint8)
    out = tiles[0]
    for t in tiles[1:]:
        out = np.hstack([out, gap, t])
    return out
