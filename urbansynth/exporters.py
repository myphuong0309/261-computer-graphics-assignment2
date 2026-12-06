"""Dataset writer: one call per rendered frame, `finalize()` at the end.

Output layout (every modality shares the same file stem, e.g. 000042 or seq001_00017):

  <root>/
    images/              RGB (png/jpg)
    labels/              YOLO detection txt   (class cx cy w h, normalised)
    labels_seg/          YOLO segmentation txt (class x1 y1 x2 y2 ..., normalised)
    depth/               float32 depth in metres (.npz key 'depth' or .npy), 0 = sky
    depth_png16/         uint16 PNG, depth * 256 (KITTI convention), 0 = sky
    depth_vis/           visualisation
    semantic/            uint8 PNG semantic class ids        (see classes.json)
    semantic_color/      Cityscapes-palette visualisation
    instance/            uint16 PNG, class_id*1000 + k for things, class_id for stuff
    instance_color/      visualisation
    vis/                 RGB + masks + boxes overlay
    metadata/            per-frame JSON (camera K/pose, lighting, every object with 3D pose)
    scenes/              per-frame scene JSON (re-renderable with `main.py render-scene`)
    pointclouds/         optional coloured .ply back-projected from depth
    annotations/         instances_{train,val}.json (COCO), captions_{train,val}.json
    tracking/<seq>/gt/gt.txt  MOTChallenge ground truth (sequence mode)
    train.txt val.txt data.yaml classes.json objects.csv frames.csv captions.jsonl dataset_info.json README.md
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import __version__
from .captions import make_captions
from .classes import CLASSES, THING_CLASSES, coco_categories
from .labels import instance_map, mask_to_rle, semantic_map, stuff_fractions
from .scene import Scene
from .visualize import colorize_depth, colorize_instances, colorize_semantic, draw_overlay

SUBDIRS = ["images", "labels", "labels_seg", "depth", "depth_png16", "depth_vis", "semantic", "semantic_color",
           "instance", "instance_color", "vis", "metadata", "scenes", "annotations"]


def _r(M, nd=6):
    return [[round(float(v), nd) for v in row] for row in np.asarray(M)]


class DatasetWriter:
    def __init__(self, root: str | Path, cfg: dict, gl_info: dict | None = None):
        self.root = Path(root)
        self.cfg = cfg
        self.ex = cfg["export"]
        for d in SUBDIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.gl_info = gl_info or {}
        self.coco = {s: {"images": [], "annotations": [], "videos": []} for s in ("train", "val")}
        self.captions = {s: [] for s in ("train", "val")}
        self.caption_lines = []
        self.split_files = {"train": [], "val": []}
        self.obj_rows, self.frame_rows = [], []
        self.mot = defaultdict(list)
        self.seq_info = {}
        self.image_id = 0
        self.ann_id = 0
        self.cap_id = 0
        self.class_hist = defaultdict(int)
        self.t0 = time.time()
        self.rng = np.random.default_rng(cfg.get("seed", 0) + 99)

    # ------------------------------------------------------------------------------
    def add_frame(self, stem: str, split: str, scene: Scene, frame, instances: list, thing_index: dict,
                  sequence: dict | None = None, render_ms: float = 0.0):
        root, ex = self.root, self.ex
        H, W = frame.ids.shape
        self.image_id += 1
        img_id = self.image_id
        fmt = self.cfg["image"]["format"].lower()
        img_name = f"{stem}.{'jpg' if fmt in ('jpg', 'jpeg') else 'png'}"

        # -- RGB (optional sensor noise) ------------------------------------------
        rgb = frame.rgb
        if scene.environment.noise_std > 0:
            noise = self.rng.normal(0, scene.environment.noise_std, rgb.shape)
            rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if img_name.endswith(".jpg"):
            Image.fromarray(rgb).save(root / "images" / img_name, quality=self.cfg["image"]["jpeg_quality"])
        else:
            Image.fromarray(rgb).save(root / "images" / img_name, compress_level=4)

        # -- dense maps -----------------------------------------------------------
        sem = semantic_map(frame)
        inst = instance_map(frame, thing_index)
        depth = frame.depth
        files = {"image": f"images/{img_name}"}
        if ex["semantic"]:
            Image.fromarray(sem).save(root / "semantic" / f"{stem}.png")
            Image.fromarray(colorize_semantic(sem)).save(root / "semantic_color" / f"{stem}.png")
            files.update(semantic=f"semantic/{stem}.png", semantic_color=f"semantic_color/{stem}.png")
        if ex["instance"]:
            cv2.imwrite(str(root / "instance" / f"{stem}.png"), inst)
            Image.fromarray(colorize_instances(inst)).save(root / "instance_color" / f"{stem}.png")
            files.update(instance=f"instance/{stem}.png", instance_color=f"instance_color/{stem}.png")
        dfmt = ex.get("depth_npy", True)
        if dfmt:
            if dfmt == "npy":
                np.save(root / "depth" / f"{stem}.npy", depth)
                files["depth"] = f"depth/{stem}.npy"
            else:
                np.savez_compressed(root / "depth" / f"{stem}.npz", depth=depth)
                files["depth"] = f"depth/{stem}.npz"
        if ex["depth_png16"]:
            d16 = np.clip(np.round(depth * 256.0), 0, 65535).astype(np.uint16)
            cv2.imwrite(str(root / "depth_png16" / f"{stem}.png"), d16)
            files["depth_png16"] = f"depth_png16/{stem}.png"
        if ex["depth_vis"]:
            Image.fromarray(colorize_depth(depth, cmap=ex.get("depth_vis_colormap", "gray"))).save(root / "depth_vis" / f"{stem}.png")
            files["depth_vis"] = f"depth_vis/{stem}.png"

        # -- YOLO -----------------------------------------------------------------
        annotated = [i for i in instances if i["annotated"]]
        if self.cfg["export"]["yolo"]:
            with open(root / "labels" / f"{stem}.txt", "w") as f:
                for a in annotated:
                    x, y, w, h = a["bbox_xywh"]
                    f.write(f"{a['yolo_class_id']} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
            files["yolo"] = f"labels/{stem}.txt"
        if self.cfg["export"]["yolo_seg"]:
            with open(root / "labels_seg" / f"{stem}.txt", "w") as f:
                for a in annotated:
                    poly = np.asarray(a["polygons"][0], float).reshape(-1, 2)          # largest part
                    poly = np.clip(poly / [W, H], 0, 1)
                    f.write(f"{a['yolo_class_id']} " + " ".join(f"{v:.6f}" for v in poly.ravel()) + "\n")
            files["yolo_seg"] = f"labels_seg/{stem}.txt"

        # -- metadata -------------------------------------------------------------
        cam, env = scene.camera, scene.environment
        meta = {
            "image": {"id": img_id, "file": files["image"], "width": W, "height": H, "split": split},
            "files": files,
            "scene": {"name": scene.name, "seed": scene.seed, "frame": scene.frame, "time_s": round(scene.time, 4),
                      "sequence": sequence},
            "camera": {
                "mode": cam.mode, "position_world": [round(float(v), 4) for v in cam.position],
                "yaw_deg": round(cam.yaw, 4), "pitch_deg": round(cam.pitch, 4), "roll_deg": round(cam.roll, 4),
                "fov_y_deg": round(cam.fov_y, 4), "near": cam.near, "far": cam.far,
                "intrinsics_K": _r(cam.intrinsics()),
                "extrinsics_world_to_camera_opencv": _r(cam.extrinsics_cv()),
                "view_matrix_opengl": _r(cam.view_matrix()),
                "projection_matrix_opengl": _r(cam.projection_matrix()),
                "ego_velocity_mps": [round(float(v), 3) for v in scene.ego_velocity],
                "depth_convention": "z-depth along the optical axis in metres; 0 = no surface (sky)",
            },
            "environment": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in vars(env).items()},
            "rendering": {"api": "OpenGL 3.3 core + GLSL 330", "msaa_samples": self.cfg["image"]["msaa"],
                          "shadow_map": self.cfg["image"]["shadow_map_size"], "tone_mapping": "ACES (Narkowicz fit)",
                          "gpu": self.gl_info.get("renderer", ""), "render_time_ms": round(render_ms, 2)},
            "layout": {k: v for k, v in scene.layout.items() if k != "lanes"},
            "objects": [{k: v for k, v in i.items() if not k.startswith("_")} for i in instances],
            "stuff_pixel_fraction": stuff_fractions(sem),
        }
        meta["statistics"] = {"num_things": len(instances), "num_annotated": len(annotated),
                              "per_class": {c.name: sum(1 for a in annotated if a["class"] == c.name) for c in THING_CLASSES}}
        caps = make_captions(meta, self.rng) if self.ex["captions"] else []
        meta["captions"] = caps
        with open(root / "metadata" / f"{stem}.json", "w") as f:
            json.dump(meta, f, indent=1)
        if self.ex["scene_json"]:
            scene.save(root / "scenes" / f"{stem}.json")

        # -- visualisation --------------------------------------------------------
        if self.ex["visualizations"]:
            Image.fromarray(draw_overlay(rgb, frame.ids, instances)).save(root / "vis" / f"{stem}.png")

        # -- point cloud ----------------------------------------------------------
        every = int(self.ex.get("pointcloud_every", 0) or 0)
        if every and (img_id - 1) % every == 0:
            self._write_pointcloud(root / "pointclouds" / f"{stem}.ply", rgb, depth, cam)

        # -- COCO -----------------------------------------------------------------
        coco = self.coco[split]
        im_entry = {"id": img_id, "file_name": img_name, "width": W, "height": H,
                    "depth_file": files.get("depth"), "semantic_file": files.get("semantic"),
                    "metadata_file": f"metadata/{stem}.json", "camera_mode": cam.mode,
                    "time_of_day": env.time_of_day, "date_captured": dt.datetime.now().isoformat(timespec="seconds")}
        if sequence:
            im_entry.update(video_id=sequence["id"], frame_id=sequence["frame"])
            if not any(v["id"] == sequence["id"] for v in coco["videos"]):
                coco["videos"].append({"id": sequence["id"], "name": sequence["name"]})
        coco["images"].append(im_entry)
        for a in annotated:
            self.ann_id += 1
            if self.cfg["labels"]["segmentation"] == "rle":
                crop, x0, y0 = a["_mask_crop"]
                full = np.zeros((H, W), bool)
                full[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
                seg = mask_to_rle(full)
            else:
                seg = a["polygons"]
            coco["annotations"].append({
                "id": self.ann_id, "image_id": img_id, "category_id": a["coco_category_id"],
                "bbox": [float(v) for v in a["bbox_xywh"]], "area": float(a["visible_pixels"]),
                "segmentation": seg, "iscrowd": 0, "track_id": a["track_id"],
                "occlusion": a["occlusion"], "truncation": a["truncation"], "distance_m": a["distance_m"],
                "attributes": dict(a["attributes"], **({"state": a["state"]} if a["state"] else {}))})
            self.class_hist[a["class"]] += 1
        for c in caps:
            self.cap_id += 1
            self.captions[split].append({"id": self.cap_id, "image_id": img_id, "caption": c})
        if caps:
            self.caption_lines.append({"image": files["image"], "captions": caps})

        # -- tracking (MOTChallenge: frame,id,left,top,w,h,conf,class,visibility) ---
        if sequence:
            self.seq_info[sequence["name"]] = {"length": sequence["frame"] + 1, "fps": sequence["fps"], "W": W, "H": H,
                                               "ext": img_name.rsplit(".", 1)[1]}
            for a in annotated:
                x, y, w, h = a["bbox_xywh"]
                self.mot[sequence["name"]].append((sequence["frame"] + 1, a["track_id"], x, y, w, h, 1,
                                                   a["coco_category_id"], round(1.0 - a["occlusion"], 4)))

        # -- CSV rows -------------------------------------------------------------
        for a in instances:
            bb = a["bbox_xywh"] or [None] * 4
            self.obj_rows.append([img_id, img_name, split, a["track_id"], a["class"], int(a["annotated"]),
                                  *bb, a["visible_pixels"], a["amodal_pixels"], a["occlusion"], a["truncation"],
                                  a["distance_m"], *a["position_world"], a["yaw_deg"], a["speed_mps"],
                                  a["model"], a["state"] or "", a["attributes"].get("role", "")])
        self.frame_rows.append([img_id, img_name, split, scene.name, scene.seed, scene.frame, cam.mode,
                                env.time_of_day, round(env.fog_density, 5), *[round(float(v), 3) for v in cam.position],
                                round(cam.yaw, 3), round(cam.pitch, 3), round(cam.roll, 3), round(cam.fov_y, 3),
                                len(annotated), round(render_ms, 1)])
        self.split_files[split].append(f"./images/{img_name}")

    # ------------------------------------------------------------------------------
    @staticmethod
    def _write_pointcloud(path: Path, rgb, depth, cam, stride=2):
        path.parent.mkdir(parents=True, exist_ok=True)
        K = cam.intrinsics()
        E = cam.extrinsics_cv()
        v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        z = depth[::stride, ::stride]
        ok = (z > 0) & (z < 120)
        u, v, z = u[ok], v[ok], z[ok]
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        pw = (E[:3, :3].T @ (pc.T - E[:3, 3:4])).T                 # camera -> world
        col = rgb[::stride, ::stride][ok]
        vert = np.empty(len(pw), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        vert["x"], vert["y"], vert["z"] = pw[:, 0], pw[:, 1], pw[:, 2]
        vert["red"], vert["green"], vert["blue"] = col[:, 0], col[:, 1], col[:, 2]
        header = (f"ply\nformat binary_little_endian 1.0\ncomment UrbanSynth depth back-projection (world frame)\n"
                  f"element vertex {len(vert)}\nproperty float x\nproperty float y\nproperty float z\n"
                  f"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        with open(path, "wb") as f:
            f.write(header.encode())
            f.write(vert.tobytes())

    def finalize(self):
        root = self.root
        info = {"description": "UrbanSynth synthetic urban street dataset (vehicle detection / autonomous driving)",
                "version": __version__, "year": dt.date.today().year, "contributor": "UrbanSynth (CO3059 Assignment 2)",
                "date_created": dt.datetime.now().isoformat(timespec="seconds")}
        for split in ("train", "val"):
            if not self.coco[split]["images"]:
                continue
            c = {"info": info, "licenses": [], "categories": coco_categories(), **self.coco[split]}
            if not c["videos"]:
                c.pop("videos")
            with open(root / "annotations" / f"instances_{split}.json", "w") as f:
                json.dump(c, f)
            if self.captions[split]:
                with open(root / "annotations" / f"captions_{split}.json", "w") as f:
                    json.dump({"info": info, "licenses": [], "images": self.coco[split]["images"],
                               "annotations": self.captions[split]}, f)
            with open(root / f"{split}.txt", "w") as f:
                f.write("\n".join(self.split_files[split]) + "\n")
        with open(root / "data.yaml", "w") as f:
            f.write(f"# Ultralytics YOLO dataset config (detection). For segmentation use labels_seg/ as labels/.\n"
                    f"path: {root.resolve()}\ntrain: train.txt\nval: {'val.txt' if self.split_files['val'] else 'train.txt'}\n"
                    f"nc: {len(THING_CLASSES)}\nnames:\n")
            for c in THING_CLASSES:
                f.write(f"  {c.yolo_id}: {c.name}\n")
        with open(root / "classes.json", "w") as f:
            json.dump([{"name": c.name, "semantic_id": c.semantic_id, "color": c.color, "is_thing": c.is_thing,
                        "coco_id": c.coco_id or None, "yolo_id": c.yolo_id if c.is_thing else None} for c in CLASSES], f, indent=1)
        with open(root / "objects.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "file", "split", "track_id", "class", "annotated", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
                        "visible_px", "amodal_px", "occlusion", "truncation", "distance_m", "world_x", "world_y", "world_z",
                        "yaw_deg", "speed_mps", "model", "state", "role"])
            w.writerows(self.obj_rows)
        with open(root / "frames.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "file", "split", "scene", "seed", "frame", "camera_mode", "time_of_day", "fog_density",
                        "cam_x", "cam_y", "cam_z", "yaw", "pitch", "roll", "fov_y", "num_annotated", "render_ms"])
            w.writerows(self.frame_rows)
        if self.caption_lines:
            with open(root / "captions.jsonl", "w") as f:
                for line in self.caption_lines:
                    f.write(json.dumps(line) + "\n")
        for name, rows in self.mot.items():
            d = root / "tracking" / name / "gt"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "gt.txt", "w") as f:
                for r in sorted(rows):
                    f.write(",".join(str(v) for v in r) + "\n")
            si = self.seq_info[name]
            with open(root / "tracking" / name / "seqinfo.ini", "w") as f:
                f.write(f"[Sequence]\nname={name}\nimDir=../../images\nframeRate={si['fps']}\nseqLength={si['length']}\n"
                        f"imWidth={si['W']}\nimHeight={si['H']}\nimExt=.{si['ext']}\n")
        n_img = len(self.frame_rows)
        stats = {"images": n_img, "train": len(self.split_files["train"]), "val": len(self.split_files["val"]),
                 "annotations": self.ann_id, "per_class": dict(self.class_hist),
                 "sequences": len(self.mot), "seconds": round(time.time() - self.t0, 1)}
        with open(root / "dataset_info.json", "w") as f:
            json.dump({"info": info, "statistics": stats, "gl": self.gl_info, "config": self.cfg}, f, indent=1)
        (root / "README.md").write_text(_DATASET_README.format(n=n_img, **stats))
        return stats


_DATASET_README = """# UrbanSynth dataset

{n} images ({train} train / {val} val), {annotations} annotated object instances.
Generated by UrbanSynth (modern OpenGL 3.3 / GLSL renderer).

| folder / file | content |
|---|---|
| images/ | RGB images |
| labels/ | YOLO detection labels `class cx cy w h` (normalised) |
| labels_seg/ | YOLO segmentation labels `class x1 y1 x2 y2 ...` (normalised) |
| annotations/instances_*.json | COCO detection + instance segmentation (+ track_id, occlusion, truncation, distance) |
| annotations/captions_*.json, captions.jsonl | image captions |
| depth/ | float32 metric z-depth (`np.load(f)['depth']`), 0 = sky |
| depth_png16/ | uint16 PNG, metres = value / 256 (KITTI convention), 0 = sky |
| depth_vis/ | depth visualisation |
| semantic/, semantic_color/ | uint8 class-id masks (see classes.json) and colour version |
| instance/, instance_color/ | uint16 masks: class_id*1000+k for things, class_id for stuff |
| metadata/ | per-image JSON: camera K + extrinsics, lighting, every object (3D pose, velocity, occlusion, ...) |
| scenes/ | re-renderable scene descriptions |
| tracking/ | MOTChallenge `gt.txt` per sequence (sequence mode) |
| objects.csv, frames.csv | flat per-object / per-frame tables |
| data.yaml, train.txt, val.txt | Ultralytics YOLO config and splits |
"""
