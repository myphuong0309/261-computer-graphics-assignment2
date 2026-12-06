"""Ground-truth extraction from the label buffers.

Input : FrameResult (per-pixel label ids + metric depth + amodal pixel counts)
Output: one record per object instance with 2D box, polygons/RLE, occlusion, truncation,
        distance and full 3D pose; plus semantic / instance maps.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .assets import AssetLibrary
from .classes import BY_NAME, CLASSES
from .renderer import FrameResult
from .scene import Scene


def semantic_map(frame: FrameResult) -> np.ndarray:
    lut = np.zeros(max(frame.labels, default=0) + 1, np.uint8)
    for lid, info in frame.labels.items():
        lut[lid] = info.semantic_id
    return lut[frame.ids]


def instance_map(frame: FrameResult, thing_index: dict) -> np.ndarray:
    """Cityscapes-style uint16 ids: class_id * 1000 + k for things, class_id for stuff."""
    lut = np.zeros(max(frame.labels, default=0) + 1, np.uint16)
    for lid, info in frame.labels.items():
        lut[lid] = info.semantic_id * 1000 + thing_index[lid] if lid in thing_index else info.semantic_id
    return lut[frame.ids]


def mask_to_polygons(mask: np.ndarray, epsilon: float = 0.7, offset=(0, 0)) -> list:
    """Outer contours of a binary mask as COCO polygons [x1, y1, x2, y2, ...] (pixel units)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if epsilon > 0:
            c = cv2.approxPolyDP(c, epsilon, True)
        if len(c) < 3:
            # degenerate (1-2 px wide) component: fall back to its pixel rectangle
            x, y, w, h = cv2.boundingRect(c)
            c = np.array([[[x, y]], [[x + w - 1, y]], [[x + w - 1, y + h - 1]], [[x, y + h - 1]]])
        pts = c.reshape(-1, 2).astype(np.float64) + np.asarray(offset, float)
        polys.append([round(float(v), 1) for v in pts.ravel()])
    polys.sort(key=lambda p: -cv2.contourArea(np.asarray(p, np.float32).reshape(-1, 2)))
    return polys


def mask_to_rle(mask: np.ndarray) -> dict:
    """Uncompressed COCO RLE (column-major run lengths, starting with zeros)."""
    flat = mask.astype(np.uint8).ravel(order="F")
    change = np.flatnonzero(np.diff(np.concatenate([[0], flat, [0]])))
    runs = np.diff(np.concatenate([[0], change, [len(flat)]]))
    if flat[0] == 1:
        runs = np.concatenate([[0], runs])
    runs = runs[:-1] if runs[-1] == 0 else runs
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(r) for r in runs]}


def box_corners(lo, hi) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def extract_instances(scene: Scene, frame: FrameResult, assets: AssetLibrary, cfg: dict) -> tuple[list, dict]:
    """Returns (instances, thing_index) where thing_index maps label id -> per-frame index k."""
    H, W = frame.ids.shape
    counts = np.bincount(frame.ids.ravel(), minlength=max(frame.labels, default=0) + 1)
    cam = scene.camera
    E = cam.extrinsics_cv()
    instances, thing_index = [], {}
    k = 0
    for lid, info in sorted(frame.labels.items()):
        if not info.is_thing:
            continue
        obj = scene.by_uid(info.uid)
        thing_index[lid] = k
        k += 1
        cls = BY_NAME[info.class_name]
        model = assets[obj.model]
        M = scene.world_matrix(obj)
        lo, hi = model.bounds
        dims = (np.asarray(hi) - np.asarray(lo)) * np.asarray(obj.scale)
        corners_w = (M @ np.c_[box_corners(lo, hi), np.ones(8)].T).T[:, :3]
        center_w = corners_w.mean(0)
        center_c = E[:3, :3] @ center_w + E[:3, 3]
        uv, z = cam.project(corners_w)
        visible = int(counts[lid]) if lid < len(counts) else 0
        amodal = max(int(frame.amodal.get(lid, 0)), visible)
        rec = {
            "label_id": lid, "uid": obj.uid, "track_id": obj.uid, "instance_index": thing_index[lid],
            "class": cls.name, "coco_category_id": cls.coco_id, "yolo_class_id": cls.yolo_id,
            "model": obj.model, "in_frustum": obj.uid in frame.in_frustum,
            "visible_pixels": visible, "amodal_pixels": amodal,
            "occlusion": round(1.0 - visible / amodal, 4) if amodal > 0 else 1.0,
            "position_world": [round(float(v), 4) for v in obj.position],
            "yaw_deg": round(float(obj.yaw), 3),
            "dimensions_m": {"width": round(float(dims[0]), 3), "height": round(float(dims[1]), 3), "length": round(float(dims[2]), 3)},
            "center_world": [round(float(v), 4) for v in center_w],
            "center_camera_cv": [round(float(v), 4) for v in center_c],
            "velocity_mps": [round(float(v), 3) for v in obj.velocity],
            "speed_mps": round(float(np.linalg.norm(obj.velocity)), 3),
            "state": obj.state, "parent_uid": obj.parent,
            "attributes": {k2: v for k2, v in obj.attributes.items() if k2 != "desired_speed"},
        }
        # projected 3D box (amodal extent) and truncation by the image border
        if np.all(z > cam.near):
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            full = max((x1 - x0) * (y1 - y0), 1e-6)
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
            inside = max(cx1 - cx0, 0) * max(cy1 - cy0, 0)
            rec["projected_box_xyxy"] = [round(float(v), 2) for v in (x0, y0, x1, y1)]
            rec["truncation"] = round(float(1.0 - inside / full), 4)
        else:
            rec["projected_box_xyxy"] = None
            rec["truncation"] = 1.0 if np.all(z <= cam.near) else 0.5
        rec["truncated"] = rec["truncation"] > 0.01
        if visible > 0:
            m = frame.ids == lid
            rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
            y0, y1, x0, x1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
            crop = m[y0:y1 + 1, x0:x1 + 1]
            rec["bbox_xyxy"] = [x0, y0, x1 + 1, y1 + 1]                 # exclusive max corner
            rec["bbox_xywh"] = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]       # COCO convention
            rec["distance_m"] = round(float(np.median(frame.depth[y0:y1 + 1, x0:x1 + 1][crop])), 3)
            rec["polygons"] = mask_to_polygons(crop, cfg["polygon_epsilon"], (x0, y0))
            rec["_mask_crop"] = (crop, x0, y0)
        else:
            rec["bbox_xyxy"] = rec["bbox_xywh"] = None
            rec["distance_m"] = round(float(np.linalg.norm(center_c)), 3)
            rec["polygons"] = []
        bw, bh = (rec["bbox_xywh"][2], rec["bbox_xywh"][3]) if rec["bbox_xywh"] else (0, 0)
        reasons = []
        if visible < cfg["min_visible_pixels"]:
            reasons.append("too_few_pixels")
        if min(bw, bh) < cfg["min_box_size"]:
            reasons.append("box_too_small")
        if rec["occlusion"] > cfg["max_occlusion"]:
            reasons.append("heavily_occluded")
        rec["annotated"] = not reasons
        rec["ignore_reasons"] = reasons
        instances.append(rec)
    return instances, thing_index


def stuff_fractions(sem: np.ndarray) -> dict:
    total = sem.size
    out = {}
    hist = np.bincount(sem.ravel(), minlength=len(CLASSES))
    for c in CLASSES:
        if hist[c.semantic_id]:
            out[c.name] = round(float(hist[c.semantic_id] / total), 5)
    return out
