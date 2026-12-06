"""Scene description: objects, camera and environment.  Pure data + JSON (de)serialisation.

Coordinate frames
-----------------
World:   right-handed, metres, +Y up, ground plane y = 0.  The street runs along Z.
Model:   +Y up, the object faces -Z, origin at the centre of its footprint.
Camera:  OpenGL convention (looks down -Z, +Y up).  yaw=0 looks along -Z (down the street);
         positive pitch looks up; roll rotates about the viewing axis.
Export:  extrinsics are additionally given in the OpenCV convention (x right, y down, z forward).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import mathutil as mu


@dataclass
class SceneObject:
    uid: int                                   # persistent id (also the tracking id)
    model: str                                 # key in the asset manifest
    position: list                             # world position [x, y, z] (m)
    yaw: float = 0.0                           # rotation about +Y (degrees)
    scale: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    tints: dict = field(default_factory=dict)  # material -> sRGB colour override
    textures: dict = field(default_factory=dict)  # material -> texture file override
    state: str | None = None                   # e.g. traffic-light state "red"
    velocity: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    attributes: dict = field(default_factory=dict)
    parent: int | None = None                  # rider -> vehicle uid
    parent_offset: list | None = None          # local offset in the parent frame

    def local_matrix(self) -> np.ndarray:
        return mu.translate(self.position) @ mu.rot_y(self.yaw) @ mu.scale(self.scale)


@dataclass
class Camera:
    position: list = field(default_factory=lambda: [1.75, 1.5, 0.0])
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    fov_y: float = 60.0
    near: float = 0.25
    far: float = 800.0
    width: int = 1280
    height: int = 720
    mode: str = "dashcam"

    # -- orientation -----------------------------------------------------------------
    def rotation(self) -> np.ndarray:
        """Camera-to-world rotation (3x3, OpenGL camera axes)."""
        return (mu.rot_y(self.yaw) @ mu.rot_x(self.pitch) @ mu.rot_z(self.roll))[:3, :3]

    def forward(self) -> np.ndarray:
        return self.rotation() @ np.array([0, 0, -1.0])

    def view_matrix(self) -> np.ndarray:
        R = self.rotation()
        V = np.eye(4)
        V[:3, :3] = R.T
        V[:3, 3] = -R.T @ np.asarray(self.position, float)
        return V

    def projection_matrix(self) -> np.ndarray:
        return mu.perspective(self.fov_y, self.width / self.height, self.near, self.far)

    # -- computer-vision conventions -------------------------------------------------
    def intrinsics(self) -> np.ndarray:
        """Pinhole K (OpenCV convention, pixel centres at integer coordinates)."""
        fy = self.height / (2.0 * math.tan(math.radians(self.fov_y) / 2.0))
        return np.array([[fy, 0, self.width / 2.0 - 0.5], [0, fy, self.height / 2.0 - 0.5], [0, 0, 1.0]])

    def extrinsics_cv(self) -> np.ndarray:
        """4x4 world->camera transform in the OpenCV camera frame (x right, y down, z fwd)."""
        F = np.diag([1.0, -1.0, -1.0, 1.0])
        return F @ self.view_matrix()

    def look_at(self, target):
        d = np.asarray(target, float) - np.asarray(self.position, float)
        self.yaw = math.degrees(math.atan2(-d[0], -d[2]))
        self.pitch = math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))

    def project(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project Nx3 world points -> (Nx2 pixel coords, N depths) using K and extrinsics."""
        E = self.extrinsics_cv()
        pc = (E[:3, :3] @ np.asarray(pts_world, float).T + E[:3, 3:4]).T
        z = pc[:, 2]
        uv = (self.intrinsics() @ pc.T).T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = uv[:, :2] / uv[:, 2:3]
        return uv, z


@dataclass
class Environment:
    time_of_day: str = "noon"
    sun_elevation: float = 55.0                # degrees above the horizon
    sun_azimuth: float = 135.0                 # degrees, 0 = +Z, 90 = +X
    sun_color: list = field(default_factory=lambda: [1.0, 0.97, 0.92])
    sun_intensity: float = 3.0
    sky_zenith: list = field(default_factory=lambda: [0.27, 0.51, 0.82])
    sky_horizon: list = field(default_factory=lambda: [0.69, 0.80, 0.92])
    ambient_color: list = field(default_factory=lambda: [0.60, 0.70, 0.86])
    ambient_intensity: float = 0.9
    ground_color: list = field(default_factory=lambda: [0.43, 0.39, 0.35])
    fog_density: float = 0.002                 # exponential fog coefficient (1/m)
    cloud_cover: float = 0.3
    exposure: float = 1.0
    street_lights_on: bool = False
    window_lights: float = 0.0                 # 0..1 fraction of lit windows at night
    headlight_boost: float = 1.0
    shadows: bool = True
    noise_std: float = 0.0                     # sensor noise added to RGB (0-255 units)

    def sun_direction(self) -> np.ndarray:
        """Unit vector pointing from the scene towards the sun."""
        el, az = math.radians(self.sun_elevation), math.radians(self.sun_azimuth)
        return np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])


@dataclass
class Scene:
    name: str = "scene"
    seed: int = 0
    objects: list = field(default_factory=list)
    camera: Camera = field(default_factory=Camera)
    environment: Environment = field(default_factory=Environment)
    layout: dict = field(default_factory=dict)      # street layout facts (lanes, crosswalk, ...)
    frame: int = 0
    time: float = 0.0
    ego_velocity: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    # -- object helpers ---------------------------------------------------------------
    def next_uid(self) -> int:
        return max((o.uid for o in self.objects), default=0) + 1

    def add(self, model, position, yaw=0.0, **kw) -> SceneObject:
        obj = SceneObject(self.next_uid(), model, [float(v) for v in position], float(yaw), **kw)
        self.objects.append(obj)
        return obj

    def by_uid(self, uid) -> SceneObject | None:
        for o in self.objects:
            if o.uid == uid:
                return o
        return None

    def remove(self, uid):
        self.objects = [o for o in self.objects if o.uid != uid and o.parent != uid]

    def world_matrix(self, obj: SceneObject) -> np.ndarray:
        if obj.parent is not None:
            p = self.by_uid(obj.parent)
            if p is not None:
                off = obj.parent_offset or [0, 0, 0]
                return (mu.translate(p.position) @ mu.rot_y(p.yaw) @ mu.translate(off)
                        @ mu.rot_y(obj.yaw - p.yaw) @ mu.scale(obj.scale))
        return obj.local_matrix()

    def sync_children(self):
        """Write the world position of attached objects (riders) back into .position."""
        for o in self.objects:
            if o.parent is not None:
                p = self.by_uid(o.parent)
                if p is None:
                    continue
                M = self.world_matrix(o)
                o.position = [float(v) for v in M[:3, 3]]
                o.yaw = p.yaw
                o.velocity = list(p.velocity)

    # -- (de)serialisation ------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"name": self.name, "seed": self.seed, "frame": self.frame, "time": self.time,
                "ego_velocity": self.ego_velocity, "layout": self.layout,
                "camera": asdict(self.camera), "environment": asdict(self.environment),
                "objects": [asdict(o) for o in self.objects]}

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        s = cls(name=d.get("name", "scene"), seed=d.get("seed", 0), frame=d.get("frame", 0),
                time=d.get("time", 0.0), ego_velocity=d.get("ego_velocity", [0, 0, 0]),
                layout=d.get("layout", {}))
        s.camera = Camera(**d.get("camera", {}))
        s.environment = Environment(**d.get("environment", {}))
        uid = 1
        for o in d.get("objects", []):
            o = dict(o)
            if "uid" not in o:
                o["uid"] = uid
            uid = max(uid, o["uid"]) + 1
            o.setdefault("position", [0, 0, 0])
            if not isinstance(o.get("scale", [1, 1, 1]), list):
                o["scale"] = [float(o["scale"])] * 3
            s.objects.append(SceneObject(**o))
        s.sync_children()
        return s

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path) -> "Scene":
        with open(path) as f:
            return cls.from_dict(json.load(f))
