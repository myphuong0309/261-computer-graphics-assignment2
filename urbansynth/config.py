"""Generation configuration: defaults + JSON override (deep merge)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULT_CONFIG: dict = {
    "dataset_name": "urban_street",
    "output_dir": "output/urban_street",
    "seed": 2026,
    "mode": "static",                       # "static": independent scenes | "sequence": video clips
    "num_images": 100,                      # static mode
    "sequence": {"num_sequences": 2, "frames_per_sequence": 30, "fps": 10},
    "image": {"width": 1280, "height": 720, "format": "png", "jpeg_quality": 95, "msaa": 4,
              "shadow_map_size": 4096},
    "split": {"train": 0.8, "val": 0.2},
    "camera": {
        "modes": {"dashcam": 0.6, "cctv": 0.25, "drone": 0.15},
        "dashcam": {"height": [1.25, 1.75], "fov": [50, 75], "yaw": [-5, 5], "pitch": [-5, 1], "roll": [-1.5, 1.5]},
        "cctv": {"height": [4.5, 9.0], "fov": [55, 75], "target_distance": [15, 35]},
        "drone": {"height": [14, 28], "fov": [60, 80], "target_distance": [15, 30]},
        "near": 0.25, "far": 800.0,
    },
    "lighting": {
        "time_of_day": {"morning": 1.0, "noon": 1.0, "afternoon": 1.0, "sunset": 0.6, "overcast": 0.7, "night": 0.5},
        "heavy_fog_prob": 0.12,
        "exposure_jitter": [0.9, 1.12],
        "sensor_noise_std": [0.0, 2.5],
    },
    "street": {
        "sidewalk_width": [3.0, 5.0],
        "building_floors": [2, 14],
        "narrow_house_prob": 0.3,           # Vietnamese "tube houses"
        "building_gap_prob": 0.25,
        "tree_prob": 0.7,
        "lamp_spacing": [25, 32],
        "crosswalk_prob": 0.55,
        "num_signs": [1, 4],
        "extra_traffic_light_prob": 0.35,
        "statue_prob": 0.35,                # Stanford Bunny on a plinth
        "landmark_prob": 0.25,              # a downloaded building instead of a facade block
    },
    "traffic": {
        "class_weights": {"car": 0.36, "motorcycle": 0.42, "bus": 0.06, "truck": 0.08, "bicycle": 0.08},
        "gap_mean": [5.0, 22.0],            # mean bumper-to-bumper gap (m), sampled per scene
        "parking_lane_prob": 0.4,
        "pedestrians": [4, 14],
        "crossing_pedestrians": [0, 4],
        "parked_bicycles": [0, 2],
        "max_distance": 160.0,
    },
    "labels": {
        "min_visible_pixels": 30,           # smaller instances are not annotated
        "min_box_size": 3,                  # px, width and height
        "max_occlusion": 0.95,              # more occluded instances are not annotated
        "polygon_epsilon": 0.7,             # cv2.approxPolyDP tolerance (px)
        "segmentation": "polygon",          # COCO segmentation: "polygon" or "rle"
    },
    "export": {
        "coco": True, "yolo": True, "yolo_seg": True,
        "depth_npy": True, "depth_png16": True, "depth_vis": True,
        "semantic": True, "instance": True, "visualizations": True,
        "captions": True, "metadata_csv": True, "scene_json": True,
        "pointcloud_every": 0,              # export a coloured .ply point cloud every N frames (0 = off)
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("modes", "time_of_day", "class_weights"):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, **overrides) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        with open(path) as f:
            cfg = deep_merge(cfg, json.load(f))
    for k, v in overrides.items():
        if v is None:
            continue
        keys = k.split(".")
        d = cfg
        for kk in keys[:-1]:
            d = d.setdefault(kk, {})
        d[keys[-1]] = v
    return cfg
