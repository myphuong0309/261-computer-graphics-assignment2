"""Dataset validator: checks that every label file matches its image and is correctly formatted,
and verifies the geometry (depth + intrinsics + extrinsics) against the known road plane.

Checks
  1. every image has YOLO, YOLO-seg, depth, semantic, instance and metadata files
  2. all dense maps have exactly the RGB resolution
  3. YOLO lines: valid class id, 4 (det) / >=6 even (seg) normalised values in [0, 1]
  4. COCO: valid categories, bbox inside the image, bbox == tight box of the instance mask,
     area == mask pixel count, YOLO box == COCO box
  5. depth: finite, >= 0, zero exactly on sky pixels; PNG16 == float depth (1/256 m)
  6. geometry: back-projecting road pixels with K and the extrinsics must land on y = 0
  7. projection: every COCO box lies inside the projection of the object's 3D box
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .classes import BY_COCO, BY_NAME, THING_CLASSES


def _load_depth(root: Path, rel: str) -> np.ndarray:
    p = root / rel
    return np.load(p)["depth"] if p.suffix == ".npz" else np.load(p)


ROAD_TOL = 0.03          # m: 99 % of the road pixels of a frame must lie within 3 cm of y = 0


def validate(root: str | Path, max_images: int | None = None, verbose: bool = True) -> dict:
    root = Path(root)
    errors = defaultdict(list)
    stats = defaultdict(float)
    road_err, n_geo = [], 0
    coco = {}
    for split in ("train", "val"):
        p = root / "annotations" / f"instances_{split}.json"
        if p.exists():
            coco[split] = json.loads(p.read_text())
    anns_by_img = defaultdict(list)
    images = {}
    for split, c in coco.items():
        cats = {cat["id"] for cat in c["categories"]}
        for a in c["annotations"]:
            if a["category_id"] not in cats:
                errors["coco_category"].append(a["id"])
            anns_by_img[a["image_id"]].append(a)
        for im in c["images"]:
            images[im["id"]] = im
    metas = sorted((root / "metadata").glob("*.json"))
    if max_images:
        metas = metas[:max_images]
    n_yolo_cls = len(THING_CLASSES)
    for mp in metas:
        meta = json.loads(mp.read_text())
        stem = mp.stem
        W, H = meta["image"]["width"], meta["image"]["height"]
        files = meta["files"]
        for key in ("image", "yolo", "yolo_seg", "semantic", "instance"):
            if key not in files or not (root / files[key]).exists():
                errors["missing_file"].append(f"{stem}:{key}")
        if not any(k in files and (root / files[k]).exists() for k in ("depth", "depth_png16")):
            errors["missing_file"].append(f"{stem}:depth")
        rgb = np.asarray(Image.open(root / files["image"]))
        if rgb.shape[:2] != (H, W):
            errors["rgb_size"].append(stem)
        if "depth" in files:
            depth = _load_depth(root, files["depth"])
        else:   # only the 16-bit PNG was exported (1/256 m resolution)
            depth = cv2.imread(str(root / files["depth_png16"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        sem = np.asarray(Image.open(root / files["semantic"]))
        inst = cv2.imread(str(root / files["instance"]), cv2.IMREAD_UNCHANGED)
        for name, arr in (("depth", depth), ("semantic", sem), ("instance", inst)):
            if arr.shape[:2] != (H, W):
                errors[f"{name}_size"].append(stem)
        # depth sanity
        sky = sem == BY_NAME["sky"].semantic_id
        if not np.all(np.isfinite(depth)) or depth.min() < 0:
            errors["depth_invalid"].append(stem)
        if np.any(depth[sky] != 0) or np.any(depth[~sky] <= 0):
            errors["depth_sky_mismatch"].append(stem)
        if "depth_png16" in files:
            d16 = cv2.imread(str(root / files["depth_png16"]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 256.0
            ok = depth < 255
            if np.max(np.abs(d16[ok] - depth[ok])) > 1.0 / 256 + 1e-6:
                errors["depth_png16"].append(stem)
        # YOLO det
        yolo = [l.split() for l in (root / files["yolo"]).read_text().splitlines() if l.strip()]
        for l in yolo:
            if len(l) != 5 or not (0 <= int(l[0]) < n_yolo_cls) or any(not (0 <= float(v) <= 1) for v in l[1:]):
                errors["yolo_format"].append(stem)
        yseg = [l.split() for l in (root / files["yolo_seg"]).read_text().splitlines() if l.strip()]
        for l in yseg:
            if len(l) < 7 or (len(l) - 1) % 2 or any(not (0 <= float(v) <= 1) for v in l[1:]):
                errors["yolo_seg_format"].append(stem)
        # COCO vs masks vs YOLO
        anns = anns_by_img.get(meta["image"]["id"], [])
        if len(anns) != len(yolo) or len(yseg) != len(yolo):
            errors["count_mismatch"].append(stem)
        objs = {o["track_id"]: o for o in meta["objects"]}
        for a, yl in zip(anns, yolo):
            x, y, w, h = a["bbox"]
            if x < 0 or y < 0 or x + w > W or y + h > H or w <= 0 or h <= 0:
                errors["coco_bbox_bounds"].append(a["id"])
            o = objs[a["track_id"]]
            cls = BY_COCO[a["category_id"]]
            code = cls.semantic_id * 1000 + o["instance_index"]
            m = inst == code
            if m.sum() != a["area"]:
                errors["coco_area_vs_mask"].append(a["id"])
            ys, xs = np.nonzero(m)
            if len(xs) and [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1] != [x, y, w, h]:
                errors["coco_bbox_vs_mask"].append(a["id"])
            cx, cy, ww, hh = (float(v) for v in yl[1:])
            if int(yl[0]) != cls.yolo_id or abs(cx * W - (x + w / 2)) > 0.01 or abs(ww * W - w) > 0.01 \
                    or abs(cy * H - (y + h / 2)) > 0.01 or abs(hh * H - h) > 0.01:
                errors["yolo_vs_coco"].append(a["id"])
            pb = o.get("projected_box_xyxy")
            if pb and (x < pb[0] - 2 or y < pb[1] - 2 or x + w > pb[2] + 2 or y + h > pb[3] + 2):
                errors["bbox_outside_projected_3d_box"].append(a["id"])
            stats["annotations"] += 1
        # geometry: road pixels back-projected into the world must lie on the plane y = 0
        road = (sem == BY_NAME["road"].semantic_id) & (depth > 0) & (depth < 80)
        if road.sum() > 100:
            K = np.asarray(meta["camera"]["intrinsics_K"])
            E = np.asarray(meta["camera"]["extrinsics_world_to_camera_opencv"])
            v, u = np.nonzero(road)
            sel = np.random.default_rng(0).choice(len(u), size=min(4000, len(u)), replace=False)
            u, v = u[sel], v[sel]
            z = depth[v, u].astype(np.float64)
            pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
            pw = E[:3, :3].T @ (pc - E[:3, 3:4])
            road_err.append(np.abs(pw[1]))
            n_geo += 1
            # crosswalk paint is 1.6 cm above the asphalt and 16-bit depth is quantised to 3.9 mm
            if np.percentile(road_err[-1], 99) > ROAD_TOL:
                errors["road_plane"].append(stem)
        stats["images"] += 1
    res = {"images_checked": int(stats["images"]), "annotations_checked": int(stats["annotations"]),
           "errors": {k: len(v) for k, v in errors.items()}, "error_examples": {k: v[:5] for k, v in errors.items()}}
    if road_err:
        e = np.concatenate(road_err)
        # crosswalk paint is 1.6 cm above the asphalt, so allow ~2 cm
        res["road_plane_reprojection_error_m"] = {"mean": round(float(e.mean()), 5), "p95": round(float(np.percentile(e, 95)), 5),
                                                  "max": round(float(e.max()), 5), "images": n_geo}
    res["passed"] = not errors
    if verbose:
        print(json.dumps(res, indent=1))
    return res
