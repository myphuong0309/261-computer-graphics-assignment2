"""Batch generation: random static scenes, dynamic sequences, or user-authored scene files."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .assets import AssetLibrary
from .exporters import DatasetWriter
from .generator import StreetGenerator, simulate_step
from .gl_context import create_context, destroy_context, gl_info
from .labels import extract_instances
from .renderer import Renderer
from .scene import Scene


def _progress(i, n, t0, extra=""):
    el = time.time() - t0
    eta = el / max(i, 1) * (n - i)
    print(f"\r  [{i:4d}/{n}] {el:6.1f}s elapsed, ETA {eta:5.1f}s {extra}", end="", flush=True)


class Pipeline:
    def __init__(self, cfg: dict, out_dir: str | Path | None = None):
        self.cfg = cfg
        self.out = Path(out_dir or cfg["output_dir"])
        ic = cfg["image"]
        self.win = create_context(64, 64, "UrbanSynth (offscreen)", visible=False)
        self.gl = gl_info()
        self.assets = AssetLibrary()
        self.renderer = Renderer(self.assets, ic["width"], ic["height"], ic["msaa"], ic["shadow_map_size"])
        self.generator = StreetGenerator(self.assets, cfg)
        self.writer = DatasetWriter(self.out, cfg, self.gl)

    def close(self):
        destroy_context(self.win)

    def _emit(self, scene: Scene, stem: str, split: str, sequence=None):
        t = time.time()
        frame = self.renderer.render(scene)
        ms = (time.time() - t) * 1000
        instances, thing_index = extract_instances(scene, frame, self.assets, self.cfg["labels"])
        self.writer.add_frame(stem, split, scene, frame, instances, thing_index, sequence, ms)
        return sum(1 for i in instances if i["annotated"])

    def run_static(self):
        n = int(self.cfg["num_images"])
        rng = np.random.default_rng(self.cfg["seed"])
        val = set(rng.choice(n, size=int(round(n * self.cfg["split"]["val"])), replace=False).tolist()) if n > 1 else set()
        print(f"Generating {n} static scenes -> {self.out}")
        t0 = time.time()
        for i in range(n):
            scene = self.generator.generate(seed=int(self.cfg["seed"]) * 100003 + i, name=f"scene_{i:06d}")
            k = self._emit(scene, f"{i:06d}", "val" if i in val else "train")
            _progress(i + 1, n, t0, f"({k} objects, {scene.camera.mode}, {scene.environment.time_of_day})   ")
        print()

    def run_sequences(self):
        sc = self.cfg["sequence"]
        S, F, fps = int(sc["num_sequences"]), int(sc["frames_per_sequence"]), float(sc["fps"])
        n_val = int(round(S * self.cfg["split"]["val"])) if S > 1 else 0
        print(f"Generating {S} sequences x {F} frames @ {fps:g} fps -> {self.out}")
        t0 = time.time()
        total = S * F
        for s in range(S):
            scene = self.generator.generate(seed=int(self.cfg["seed"]) * 7919 + s, name=f"seq{s:03d}")
            if scene.camera.mode == "dashcam":
                v = float(np.random.default_rng(s).uniform(6, 11))
                scene.ego_velocity = [0.0, 0.0, -v]
                scene.layout["ego_desired_speed"] = v
            split = "val" if s >= S - n_val else "train"
            for f in range(F):
                seq = {"id": s + 1, "name": scene.name, "frame": f, "fps": fps}
                k = self._emit(scene, f"{scene.name}_{f:05d}", split, seq)
                _progress(s * F + f + 1, total, t0, f"(seq {s}, {k} objects)   ")
                simulate_step(scene, self.assets, 1.0 / fps)
        print()

    def run_scene_files(self, files: list):
        print(f"Rendering {len(files)} scene file(s) -> {self.out}")
        t0 = time.time()
        for i, fpath in enumerate(files):
            with open(fpath) as f:
                scene = self.generator.from_spec(json.load(f))
            scene.camera.width, scene.camera.height = self.cfg["image"]["width"], self.cfg["image"]["height"]
            k = self._emit(scene, Path(fpath).stem, "train")
            _progress(i + 1, len(files), t0, f"({k} objects)")
        print()

    def finish(self):
        stats = self.writer.finalize()
        print(json.dumps(stats, indent=1))
        return stats


def generate(cfg: dict, out_dir=None, scene_files=None):
    p = Pipeline(cfg, out_dir)
    try:
        if scene_files:
            p.run_scene_files(scene_files)
        elif cfg["mode"] == "sequence":
            p.run_sequences()
        else:
            p.run_static()
        return p.finish()
    finally:
        p.close()
