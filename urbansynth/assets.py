"""Asset library: reads ``assets/models/manifest.json`` and loads meshes on demand.

The manifest maps a model key to a mesh file and its semantic class, plus optional
per-model options:

  source          provenance: {"origin": "procedural" | "Free3D" | "Stanford 3D Scanning Repository", ...}
  select          keep part of an OBJ file: include_/exclude_objects, include_/exclude_materials
                  (glob patterns) and region (box on triangle centroids, cuts one model out of a pack)
  up_axis         "y" (default), "z", "-z", "x", "-x", "-y": which source axis points up
  rotate_y_deg    rotation about +Y so that the model faces -Z
  fit / scale     uniform scale: {"length" | "height" | "width": metres} or a plain factor
  flip_v          v -> 1 - v (textures authored with the V axis pointing down)
  recenter        footprint centre to the origin and lowest point to y = 0
  assign_materials {object glob: material name}  split a single-material model into parts
  materials       {glob pattern: {kd, ks, ke, ns, opacity, role, map_kd, uv_mode, ...}} material fixes
  tints           material -> palette name   (per-instance colour randomisation)
  part_labels     material -> semantic class (e.g. traffic-light pole -> "pole")
  states          state -> material          (which lamp glows: red/yellow/green)
  textures        alternative textures for the main material (building facades)
  material_params material -> {uv_mode, uv_scale, facade, facade_mode, cells}
  texture_params  texture file -> {uv_scale, facade_mode, cells} (used when an instance overrides the texture)
  seat            rider attachment point (motorcycle, bicycle), in the normalised frame
  light_offset    local position of a lamp's light source (night point lights)
"""
from __future__ import annotations

import colorsys
import fnmatch
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .classes import BY_NAME
from .loaders import MeshData, load_mesh, resolve_texture

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets"
TEXTURE_DIR = ASSET_DIR / "textures"

_UP = {  # rotation taking the source "up" axis to +Y (right-handed, no mirroring)
    "y": np.eye(3),
    "z": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
    "-z": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "x": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float),
    "-x": np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float),
    "-y": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float),
}
_GLASS = {"kd": (0.035, 0.045, 0.055), "ks": (0.85, 0.85, 0.85), "ns": 220.0}


def normalise(mesh: MeshData, o: dict) -> MeshData:
    """Bring a mesh into the scene convention: metres, +Y up, facing -Z, origin on the ground
    at the centre of the footprint.  Order: up-axis fix -> yaw -> uniform scale -> recenter."""
    R = _UP[o.get("up_axis", "y")].copy()
    yaw = float(o.get("rotate_y_deg", 0.0))
    if yaw:
        a = np.radians(yaw)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ R
    fit, scale = o.get("fit"), float(o.get("scale", 1.0))
    uvs = mesh.uvs
    if o.get("flip_v"):                                  # texture V axis pointing down (DirectX convention)
        uvs = uvs.copy()
        uvs[:, 1] = 1.0 - uvs[:, 1]
    if np.allclose(R, np.eye(3)) and not fit and scale == 1.0 and not o.get("recenter"):
        return MeshData(mesh.name, mesh.positions, mesh.normals, uvs, mesh.colors, mesh.indices, mesh.submeshes,
                        mesh.has_vertex_colors, mesh.stats)
    p = mesh.positions.astype(np.float64) @ R.T
    n = mesh.normals.astype(np.float64) @ R.T
    if fit:
        ext = p.max(0) - p.min(0)
        (what, metres), = fit.items()
        axis = {"width": 0, "height": 1, "length": 2}[what]
        scale = float(metres) / max(ext[axis], 1e-9)
    p *= scale
    if o.get("recenter"):
        lo, hi = p.min(0), p.max(0)
        p -= np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    stats = dict(mesh.stats, applied_scale=round(scale, 6))
    return MeshData(mesh.name, p.astype(np.float32), n.astype(np.float32), uvs, mesh.colors,
                    mesh.indices, mesh.submeshes, mesh.has_vertex_colors, stats)


def apply_material_options(mesh: MeshData, o: dict, base: Path):
    """Legacy ``material_params`` (exact names) and ``materials`` overrides (glob patterns,
    applied in file order, so later patterns win)."""
    for sm in mesh.submeshes:
        m = sm.material
        p = o.get("material_params", {}).get(m.name)
        if p:
            m.uv_mode = p.get("uv_mode", "mesh")
            m.uv_scale = tuple(p.get("uv_scale", (1.0, 1.0)))
            m.facade = bool(p.get("facade", False))
            m.facade_mode = p.get("facade_mode", "shop")
            m.facade_cells = tuple(p.get("cells", (1, 1)))
        given = set(k for k in ("uv_scale",) if p and k in p)
        for pat, ov in o.get("materials", {}).items():
            if not fnmatch.fnmatchcase(m.name.lower(), pat.lower()):
                continue
            for k, v in ov.items():
                if k == "map_kd":
                    m.map_kd = (resolve_texture(v, base) or resolve_texture(v, TEXTURE_DIR)) if v else None
                elif k in ("kd", "ks", "ke", "uv_scale", "uv_offset"):
                    setattr(m, k, tuple(float(x) for x in v))
                elif k in ("ns", "opacity"):
                    setattr(m, k, float(v))
                else:
                    setattr(m, k, v)
                given.add(k)
        if m.uv_mode == "box" and not given & {"uv_scale", "uv_offset"}:   # bounding box (z or x, y) -> [0,1]^2
            lo, hi = mesh.bounds
            ext = np.maximum(hi - lo, 1e-6)
            m.uv_scale = (1.0 / float(ext[2]), 1.0 / float(ext[1]))
            m.uv_offset = (-float(lo[2]) / float(ext[2]), -float(lo[1]) / float(ext[1]))
        if m.role == "glass" or (m.opacity < 0.99 and "role" not in given and not m.role):     # opaque renderer: dark, glossy, sky-reflecting glass
            m.role = "glass"
            for k, v in _GLASS.items():
                if k not in given:
                    setattr(m, k, v)


@dataclass
class ModelInfo:
    key: str
    path: Path
    cls: str
    options: dict = field(default_factory=dict)
    _mesh: MeshData | None = None

    @property
    def mesh(self) -> MeshData:
        if self._mesh is None:
            m = load_mesh(self.path, self.options.get("select"), self.options.get("assign_materials"))
            m = normalise(m, self.options)
            apply_material_options(m, self.options, self.path.parent)
            self._mesh = m
        return self._mesh

    def radius_below(self, height: float) -> float:
        """Largest horizontal distance from the model's origin of the vertices below `height` (m)."""
        cache = self.__dict__.setdefault("_radius", {})
        if height not in cache:
            P = self.mesh.positions
            sel = P[:, 1] < height
            cache[height] = float(np.hypot(P[sel, 0], P[sel, 2]).max()) if sel.any() else 0.0
        return cache[height]

    @property
    def is_thing(self) -> bool:
        return BY_NAME[self.cls].is_thing

    @property
    def bounds(self):
        return self.mesh.bounds

    @property
    def tints(self) -> dict:
        return self.options.get("tints", {})

    @property
    def part_labels(self) -> dict:
        return self.options.get("part_labels", {})

    @property
    def source(self) -> dict:
        return self.options.get("source", {"origin": "unknown"})

    @property
    def procedural(self) -> bool:
        return self.source.get("origin") == "procedural"


class AssetLibrary:
    def __init__(self, manifest_path: str | Path | None = None, data: dict | None = None):
        manifest_path = Path(manifest_path or ASSET_DIR / "models" / "manifest.json")
        if data is None:
            with open(manifest_path) as f:
                data = json.load(f)
        self.palettes: dict = data.get("palettes", {})
        self.models: dict[str, ModelInfo] = {}
        self.missing: list = []
        for key, opt in data["models"].items():
            if opt["class"] not in BY_NAME:
                raise ValueError(f"model {key}: unknown class {opt['class']}")
            path = (manifest_path.parent / opt["file"]).resolve()
            if not path.is_file() and opt.get("source", {}).get("origin", "procedural") != "procedural":
                self.missing.append(key)            # a download not shipped (licence): sample the others
                continue
            self.models[key] = ModelInfo(key, path, opt["class"], opt)
        if self.missing:
            print(f"[assets] {len(self.missing)} downloaded model(s) not found and skipped: {', '.join(self.missing)}")

    def __getitem__(self, key) -> ModelInfo:
        return self.models[key]

    def __contains__(self, key) -> bool:
        return key in self.models

    def keys_for_class(self, cls: str, role: str | None = None) -> list[str]:
        """Model keys of a class; ``role`` filters on the manifest's optional "role" (e.g. trees
        vs. planters within "vegetation", the plinth vs. the statue within "static")."""
        return [k for k, m in self.models.items() if m.cls == cls and (role is None or m.options.get("role") == role)]

    def sample_color(self, palette: str, rng: np.random.Generator) -> list[float]:
        pal = self.palettes.get(palette, "random")
        if pal == "random":
            r, g, b = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.25, 0.85), rng.uniform(0.25, 0.95))
            return [round(r, 3), round(g, 3), round(b, 3)]
        c = np.asarray(pal[rng.integers(len(pal))], float)
        c = np.clip(c * rng.uniform(0.92, 1.06), 0, 1)       # small per-instance variation
        return [round(float(v), 3) for v in c]

    def random_tints(self, key: str, rng) -> dict:
        return {mat: self.sample_color(pal, rng) for mat, pal in self[key].tints.items()}
