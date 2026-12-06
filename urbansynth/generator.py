"""Procedural street-scene generator (domain randomisation) and traffic simulation.

Layout (top view, camera at z ~ 0 looking towards -Z):

    building | sidewalk | lane 3 | lane 2 || lane 0 | lane 1 | sidewalk | building
             |          |  <- oncoming (+Z) ||  ego direction (-Z) ->     |
    x:  -7-sw       -7     -5.25   -1.75   0  1.75   5.25    7      7+sw

Everything placed here is a reference to a model file in the asset manifest; the
generator only decides *which* model goes *where* with *which* appearance.
"""
from __future__ import annotations

import math

import numpy as np

from . import mathutil as mu
from .assets import AssetLibrary
from .scene import Camera, Environment, Scene

LANE_W = 3.5
ROAD_HALF = 7.0
LANES = [
    {"id": 0, "x": 1.75, "yaw": 0.0, "outer": False},
    {"id": 1, "x": 5.25, "yaw": 0.0, "outer": True},
    {"id": 2, "x": -1.75, "yaw": 180.0, "outer": False},
    {"id": 3, "x": -5.25, "yaw": 180.0, "outer": True},
]
STREET_Z = (-280.0, 80.0)

SPEEDS = {"car": (6, 14), "bus": (5, 10), "truck": (5, 11), "motorcycle": (5, 12), "bicycle": (3, 6)}

# Lighting presets (colours are sRGB, intensities are linear multipliers)
PRESETS = {
    "morning":   dict(elev=(10, 25), sun=(1.00, 0.86, 0.68), sun_i=2.8, zenith=(0.33, 0.53, 0.80), horizon=(0.88, 0.84, 0.78),
                      amb=(0.66, 0.70, 0.80), amb_i=0.85, ground=(0.45, 0.40, 0.35), fog=0.003, cloud=(0.0, 0.5), exp=1.0),
    "noon":      dict(elev=(50, 75), sun=(1.00, 0.98, 0.94), sun_i=3.2, zenith=(0.24, 0.48, 0.82), horizon=(0.68, 0.80, 0.92),
                      amb=(0.58, 0.70, 0.86), amb_i=0.9, ground=(0.45, 0.42, 0.38), fog=0.0018, cloud=(0.0, 0.5), exp=0.95),
    "afternoon": dict(elev=(25, 45), sun=(1.00, 0.93, 0.82), sun_i=3.0, zenith=(0.28, 0.50, 0.80), horizon=(0.78, 0.83, 0.90),
                      amb=(0.62, 0.70, 0.84), amb_i=0.88, ground=(0.45, 0.41, 0.36), fog=0.0022, cloud=(0.0, 0.6), exp=1.0),
    "sunset":    dict(elev=(2, 9), sun=(1.00, 0.58, 0.30), sun_i=2.6, zenith=(0.22, 0.28, 0.50), horizon=(0.98, 0.62, 0.40),
                      amb=(0.70, 0.56, 0.58), amb_i=0.65, ground=(0.40, 0.30, 0.25), fog=0.003, cloud=(0.1, 0.5), exp=1.15),
    "overcast":  dict(elev=(35, 65), sun=(0.92, 0.92, 0.95), sun_i=0.6, zenith=(0.60, 0.62, 0.66), horizon=(0.76, 0.77, 0.79),
                      amb=(0.76, 0.78, 0.82), amb_i=1.55, ground=(0.45, 0.44, 0.43), fog=0.005, cloud=(0.85, 1.0), exp=1.05),
    "night":     dict(elev=(25, 50), sun=(0.60, 0.68, 1.00), sun_i=0.10, zenith=(0.02, 0.03, 0.08), horizon=(0.10, 0.12, 0.20),
                      amb=(0.20, 0.25, 0.40), amb_i=0.25, ground=(0.10, 0.10, 0.12), fog=0.004, cloud=(0.0, 0.4), exp=1.8),
}


def _choice_weighted(rng, weights: dict):
    keys = list(weights)
    p = np.asarray([weights[k] for k in keys], float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _u(rng, rng_range):
    return float(rng.uniform(rng_range[0], rng_range[1]))


class Occupancy:
    """2D axis-aligned footprint bookkeeping on the ground plane (x, z)."""

    def __init__(self):
        self.rects = []

    @staticmethod
    def footprint(bounds, pos, yaw, margin=0.0, scale=(1, 1, 1)):
        lo, hi = bounds
        xs = np.array([lo[0], hi[0], hi[0], lo[0]]) * scale[0]
        zs = np.array([lo[2], lo[2], hi[2], hi[2]]) * scale[2]
        a = math.radians(yaw)
        wx = pos[0] + xs * math.cos(a) + zs * math.sin(a)
        wz = pos[2] - xs * math.sin(a) + zs * math.cos(a)
        return (wx.min() - margin, wx.max() + margin, wz.min() - margin, wz.max() + margin)

    def free(self, r) -> bool:
        return all(r[1] <= q[0] or r[0] >= q[1] or r[3] <= q[2] or r[2] >= q[3] for q in self.rects)

    def add(self, r):
        self.rects.append(r)


class StreetGenerator:
    def __init__(self, assets: AssetLibrary, config: dict):
        self.assets = assets
        self.cfg = config

    # ------------------------------------------------------------------------------
    def generate(self, seed: int, name: str | None = None) -> Scene:
        rng = np.random.default_rng(seed)
        scene = Scene(name=name or f"street_{seed}", seed=int(seed))
        occ = Occupancy()
        scene.environment = self.sample_environment(rng)
        layout = self.build_static(scene, rng, occ)
        scene.camera = self.sample_camera(rng, layout, occ)
        self._clear_view(scene)
        self.place_traffic(scene, rng, layout, occ)
        self.place_pedestrians(scene, rng, layout, occ)
        scene.layout = layout
        scene.sync_children()
        return scene

    def from_spec(self, spec: dict) -> Scene:
        """Build a scene from a hand-written spec (see configs/scenes/*.json).

        If the spec has a "street" block, the static street (road, buildings, lamps, ...)
        is generated from its seed and the user's "objects" are placed on top; otherwise
        the file is treated as a complete serialised Scene.
        """
        if "street" not in spec:
            return Scene.from_dict(spec)
        st = spec["street"]
        seed = int(st.get("seed", 0))
        rng = np.random.default_rng(seed)
        scene = Scene(name=spec.get("name", "manual_scene"), seed=seed)
        occ = Occupancy()
        scene.environment = self.sample_environment(rng, st.get("time_of_day"))
        for k, v in spec.get("environment", {}).items():
            setattr(scene.environment, k, v)
        layout = self.build_static(scene, rng, occ, crosswalk=st.get("crosswalk"), light_state=st.get("light_state"))
        cam = spec.get("camera", {})
        scene.camera = Camera(**{**{"width": self.cfg["image"]["width"], "height": self.cfg["image"]["height"]}, **cam})
        if "look_at" in spec:
            scene.camera.look_at(spec["look_at"])
        layout["camera_mode"] = scene.camera.mode
        scene.layout = layout
        self._clear_view(scene)
        if scene.camera.mode == "dashcam":               # the ego vehicle carrying the camera, as in sample_camera
            cx, cz = scene.camera.position[0], scene.camera.position[2]
            occ.add((cx - 1.1, cx + 1.1, cz - 2.0, cz + 4.0))
            layout["ego_lane"] = min(LANES, key=lambda l: abs(l["x"] - cx))["id"]
        if st.get("random_traffic"):
            self.place_traffic(scene, rng, layout, occ)
            self.place_pedestrians(scene, rng, layout, occ)
        for o in spec.get("objects", []):
            key = o["model"]
            yaw = float(o.get("yaw", 0.0))
            tints = o.get("tints") or self.assets.random_tints(key, rng)
            speed = float(o.get("speed", 0.0))
            attrs = dict(o.get("attributes", {}), desired_speed=speed, added_by="user")
            if "sign_type" in self.assets[key].options:
                attrs["sign_type"] = self.assets[key].options["sign_type"]
            if "lane" in o:
                attrs["lane"] = o["lane"]
            obj = scene.add(key, o["position"], yaw, tints=tints, state=o.get("state"), attributes=attrs,
                            scale=o.get("scale", [1.0, 1.0, 1.0]), velocity=list(speed * mu.heading_vector(yaw)))
            if o.get("rider", self.assets[key].cls in ("motorcycle", "bicycle") and not o.get("parked")):
                seat = self.assets[key].options.get("seat", [0, 0.85, 0.2])
                scene.add("person_riding", o["position"], yaw, tints=self.assets.random_tints("person_riding", rng),
                          parent=obj.uid, parent_offset=list(seat), attributes={"role": "rider", "vehicle_uid": obj.uid})
                obj.attributes["has_rider"] = True
        scene.sync_children()
        return scene

    # -- environment -----------------------------------------------------------------
    def sample_environment(self, rng, force_tod: str | None = None) -> Environment:
        lc = self.cfg["lighting"]
        tod = force_tod or _choice_weighted(rng, lc["time_of_day"])
        p = PRESETS[tod]
        jitter = lambda c, s=0.04: [float(np.clip(v + rng.uniform(-s, s), 0, 1)) for v in c]
        fog = p["fog"] * rng.uniform(0.6, 1.5)
        if rng.random() < lc["heavy_fog_prob"] and tod != "night":
            fog = rng.uniform(0.012, 0.03)
        env = Environment(
            time_of_day=tod, sun_elevation=_u(rng, p["elev"]), sun_azimuth=float(rng.uniform(0, 360)),
            sun_color=jitter(p["sun"], 0.03), sun_intensity=p["sun_i"] * rng.uniform(0.9, 1.1),
            sky_zenith=jitter(p["zenith"]), sky_horizon=jitter(p["horizon"]),
            ambient_color=jitter(p["amb"], 0.03), ambient_intensity=p["amb_i"] * rng.uniform(0.9, 1.1),
            ground_color=list(p["ground"]), fog_density=float(fog), cloud_cover=_u(rng, p["cloud"]),
            exposure=p["exp"] * _u(rng, lc["exposure_jitter"]),
            street_lights_on=tod in ("night",), window_lights=float(rng.uniform(0.25, 0.6)) if tod == "night" else 0.0,
            headlight_boost=8.0 if tod == "night" else (2.0 if tod in ("sunset", "overcast") else 1.0),
            shadows=True, noise_std=_u(rng, lc["sensor_noise_std"]))
        return env

    # -- static street ---------------------------------------------------------------
    def build_static(self, scene: Scene, rng, occ: Occupancy, crosswalk=None, light_state=None) -> dict:
        """Ground, road, sidewalks, buildings, crosswalk + traffic lights, lamps, signs, trees.
        crosswalk: None = random, False = none, float = z position.  light_state forces the signal."""
        sc = self.cfg["street"]
        A = self.assets
        sw = _u(rng, sc["sidewalk_width"])
        z0, z1 = STREET_Z
        zc, zl = (z0 + z1) / 2, (z1 - z0)
        scene.add("ground_plane", (0, -0.03, zc), scale=[900.0, 1.0, 900.0],
                  tints={"terrain": [float(v) for v in rng.uniform(0.85, 1.05, 3)]})
        scene.add("road_4lane", (0, 0, 0))
        side_tint = [float(rng.uniform(0.85, 1.1))] * 3
        pavings = A["sidewalk_block"].options.get("textures")
        side_tex = {"sidewalk": pavings[rng.integers(len(pavings))]} if pavings else {}
        for side in (1, -1):
            scene.add("sidewalk_block", (side * (ROAD_HALF + sw / 2), 0, zc), scale=[sw, 0.15, zl],
                      tints={"sidewalk": side_tint}, textures=dict(side_tex))
        layout = {"lanes": LANES, "lane_width": LANE_W, "road_half_width": ROAD_HALF, "sidewalk_width": sw,
                  "street_z": [z0, z1], "crosswalk_z": None, "stop_lines": [], "parking_lanes": []}

        # buildings on both sides + a row closing the vista at the far end
        facades = A["building_block"].options.get("textures", ["facade_01.png"])
        landmarks = A.keys_for_class("building", role="landmark")       # downloaded buildings
        z_end = z0 - 2.0                                                # front of the vista row
        fronts = {1: [], -1: []}                                        # (z_lo, z_hi, |x| of the facade)
        for side in (1, -1):
            z = z1
            while z > z_end + 4.0:
                if landmarks and rng.random() < sc.get("landmark_prob", 0.0):
                    key = landmarks[rng.integers(len(landmarks))]
                    lo, hi = A[key].bounds
                    s = float(rng.uniform(0.9, 1.1))
                    w, depth = float(hi[0] - lo[0]) * s, float(hi[2] - lo[2]) * s   # yaw +-90: local x runs along Z
                    if z - w >= z_end:
                        x_front = ROAD_HALF + sw + rng.uniform(0.3, 2.0)
                        scene.add(key, (side * (x_front + depth / 2), 0, z - w / 2), 90.0 if side > 0 else -90.0,
                                  scale=[s, s, s], tints=A.random_tints(key, rng))
                        fronts[side].append((z - w, z, x_front))
                        z -= w + rng.uniform(1.0, 4.0)
                        continue
                narrow = rng.random() < sc["narrow_house_prob"]
                w = min(rng.uniform(4.0, 6.5) if narrow else rng.uniform(8.0, 22.0), z - z_end)
                floors = int(rng.integers(3, 8)) if narrow else int(rng.integers(sc["building_floors"][0], sc["building_floors"][1] + 1))
                h = floors * 3.2 + rng.uniform(0.3, 1.2)
                depth = rng.uniform(10, 18)
                x_front = ROAD_HALF + sw + rng.uniform(0.0, 1.2)
                tint = [float(v) for v in np.clip(rng.uniform(0.85, 1.08) + rng.uniform(-0.05, 0.05, 3), 0.6, 1.1)]
                scene.add("building_block", (side * (x_front + depth / 2), 0, z - w / 2), 0.0,
                          scale=[float(depth), float(h), float(w)],
                          textures={"facade": facades[rng.integers(len(facades))]}, tints={"facade": tint},
                          attributes={"floors": floors})
                fronts[side].append((z - w, z, x_front))
                z -= w + (rng.uniform(1.5, 5.0) if rng.random() < sc["building_gap_prob"] else 0.0)
        x = -70.0
        while x < 70:
            w = rng.uniform(12, 30)
            h = rng.integers(4, 16) * 3.2
            scene.add("building_block", (x + w / 2, 0, z0 - 12), 0.0, scale=[float(w), float(h), 20.0],
                      textures={"facade": facades[rng.integers(len(facades))]})
            x += w

        # crosswalk + traffic lights
        tl_states = {"red": 0.4, "green": 0.45, "yellow": 0.15}
        want_cw = (rng.random() < sc["crosswalk_prob"]) if crosswalk is None else (crosswalk is not False)
        if want_cw:
            zc_w = float(rng.uniform(-42, -14)) if crosswalk is None or crosswalk is True else float(crosswalk)
            layout["crosswalk_z"] = zc_w
            scene.add("crosswalk", (0, 0, zc_w))
            st = light_state or _choice_weighted(rng, tl_states)
            self._add_static(scene, occ, "traffic_light_overhead", (ROAD_HALF + 0.55, 0, zc_w - 3.0), 0.0, state=st)
            layout["stop_lines"].append({"z": zc_w + 2.6, "direction": 0.0, "state": st})
            if rng.random() < 0.7:
                st2 = {"red": "green", "green": "red", "yellow": "red"}[st]
                self._add_static(scene, occ, "traffic_light_overhead", (-ROAD_HALF - 0.55, 0, zc_w + 3.0), 180.0, state=st2)
                layout["stop_lines"].append({"z": zc_w - 2.6, "direction": 180.0, "state": st2})
            self._add_static(scene, occ, "sign_crossing", (ROAD_HALF + 0.4, 0.15, zc_w + 4.0), 0.0)
        elif crosswalk is None and rng.random() < sc["extra_traffic_light_prob"]:
            self._add_static(scene, occ, "traffic_light_overhead", (ROAD_HALF + 0.55, 0, float(rng.uniform(-70, -25))), 0.0,
                             state=_choice_weighted(rng, tl_states))

        # street lamps
        for side in (1, -1):
            z = z1 - rng.uniform(0, 20)
            while z > z0 + 10:
                self._add_static(scene, occ, "street_lamp", (side * (ROAD_HALF + 0.45), 0.15, z), 0.0 if side > 0 else 180.0,
                                 margin=0.3)
                z -= _u(rng, sc["lamp_spacing"])

        # traffic signs
        sign_keys = [k for k in A.keys_for_class("traffic_sign")]
        for _ in range(int(rng.integers(sc["num_signs"][0], sc["num_signs"][1] + 1))):
            side = 1 if rng.random() < 0.65 else -1
            for _try in range(10):
                z = float(rng.uniform(-90, -6))
                if self._add_static(scene, occ, sign_keys[rng.integers(len(sign_keys))],
                                    (side * (ROAD_HALF + 0.4), 0.15, z), 0.0 if side > 0 else 180.0, margin=0.6):
                    break

        # trees and planters (vegetation models are told apart by their manifest "role")
        trees = A.keys_for_class("vegetation", role="tree") or A.keys_for_class("vegetation")
        planters = A.keys_for_class("vegetation", role="planter")
        for side in (1, -1):
            z = z1 - rng.uniform(0, 8)
            while z > z0 + 5:
                if rng.random() < sc["tree_prob"]:
                    pool = trees if (rng.random() < 0.8 or not planters) else planters
                    for _try in range(6):
                        key = pool[rng.integers(len(pool))]
                        s = float(rng.uniform(0.85, 1.15))
                        crown = A[key].radius_below(1e9)
                        # free space from the kerb to the nearest facade around z (gaps: open ground)
                        near = [f for lo_, hi_, f in fronts[side] if lo_ - crown * s < z < hi_ + crown * s]
                        room = (min(near) if near else ROAD_HALF + sw + 6.0) - ROAD_HALF - 0.1
                        # keep foliage below 4.2 m (bus / truck height) off the road and the whole crown out
                        # of the facades; shrink the tree a little if needed, else try another species
                        for s_try in (s, 0.85):
                            off = max(1.25, A[key].radius_below(4.2) * s_try + 0.15)
                            if off + crown * s_try <= room:
                                self._add_static(scene, occ, key, (side * (ROAD_HALF + off), 0.15, z),
                                                 float(rng.uniform(0, 360)), scale=[s_try] * 3, margin=0.3)
                                break
                        else:
                            continue
                        break
                z -= rng.uniform(8, 16)

        # a statue on a plinth (Stanford Bunny) on one of the sidewalks
        statues, plinths = A.keys_for_class("static", role="statue"), A.keys_for_class("static", role="plinth")
        if statues and plinths and rng.random() < sc.get("statue_prob", 0.0):
            side = 1 if rng.random() < 0.5 else -1
            for _try in range(10):
                z = float(rng.uniform(-70, -12))
                ph, pw = float(rng.uniform(0.6, 1.0)), float(rng.uniform(1.3, 1.7))
                pos = (side * (ROAD_HALF + min(sw * 0.62, sw - pw / 2 - 0.2)), 0.15, z)
                base = self._add_static(scene, occ, plinths[0], pos, 0.0, scale=[pw, ph, pw], margin=0.4,
                                        tints=A.random_tints(plinths[0], rng))
                if base is None:
                    continue
                key = statues[rng.integers(len(statues))]
                s = float(rng.uniform(0.85, 1.25))
                scene.add(key, (pos[0], 0.15 + ph, z), float(rng.uniform(0, 360)), scale=[s, s, s],
                          tints=A.random_tints(key, rng), attributes={"on": base.uid})
                break
        return layout

    def _clear_view(self, scene: Scene, margin: float = 0.7):
        """Remove vegetation whose crown contains the camera (a CCTV mast or a dashcam inside a tree)."""
        cam = np.asarray(scene.camera.position, float)
        keep = []
        for o in scene.objects:
            info = self.assets[o.model]
            if info.cls == "vegetation":
                s = max(o.scale)
                d = math.hypot(cam[0] - o.position[0], cam[2] - o.position[2])
                if d < info.radius_below(1e9) * s + margin and cam[1] < o.position[1] + info.bounds[1][1] * s + margin:
                    continue
            keep.append(o)
        scene.objects = keep

    def _add_static(self, scene, occ, key, pos, yaw, margin=0.2, scale=(1, 1, 1), state=None, **kw):
        r = self.assets[key].options.get("footprint")            # radius at people/car height instead of the
        if r is not None:                                           # whole crown (trees)
            r = (self.assets[key].radius_below(2.2) if r == "auto" else float(r)) * max(scale[0], scale[2])
            fp = (pos[0] - r - margin, pos[0] + r + margin, pos[2] - r - margin, pos[2] + r + margin)
        else:
            fp = Occupancy.footprint(self.assets[key].bounds, pos, yaw, margin, scale)
        if not occ.free(fp):
            return None
        occ.add(fp)
        attrs = {}
        if "sign_type" in self.assets[key].options:
            attrs["sign_type"] = self.assets[key].options["sign_type"]
        return scene.add(key, pos, yaw, scale=list(scale), state=state, attributes=attrs, **kw)

    # -- camera ----------------------------------------------------------------------
    def sample_camera(self, rng, layout, occ: Occupancy, force_mode: str | None = None) -> Camera:
        cc = self.cfg["camera"]
        ic = self.cfg["image"]
        mode = force_mode or _choice_weighted(rng, cc["modes"])
        cam = Camera(width=ic["width"], height=ic["height"], near=cc["near"], far=cc["far"], mode=mode)
        if mode == "dashcam":
            c = cc["dashcam"]
            lane = LANES[0] if rng.random() < 0.7 else LANES[1]
            cam.position = [lane["x"] + float(rng.uniform(-0.3, 0.3)), _u(rng, c["height"]), 0.0]
            cam.yaw, cam.pitch, cam.roll = _u(rng, c["yaw"]), _u(rng, c["pitch"]), _u(rng, c["roll"])
            cam.fov_y = _u(rng, c["fov"])
            layout["ego_lane"] = lane["id"]
            occ.add((cam.position[0] - 1.1, cam.position[0] + 1.1, -2.0, 4.0))     # the ego vehicle itself
        elif mode == "cctv":
            c = cc["cctv"]
            side = 1 if rng.random() < 0.5 else -1
            cam.position = [side * (ROAD_HALF + float(rng.uniform(0.3, 2.5))), _u(rng, c["height"]), float(rng.uniform(-2, 6))]
            cam.look_at([float(rng.uniform(-3, 3)), 0.0, cam.position[2] - _u(rng, c["target_distance"])])
            cam.roll = float(rng.uniform(-1, 1))
            cam.fov_y = _u(rng, c["fov"])
        else:  # drone
            c = cc["drone"]
            cam.position = [float(rng.uniform(-4, 4)), _u(rng, c["height"]), float(rng.uniform(4, 14))]
            cam.look_at([float(rng.uniform(-2, 2)), 0.0, cam.position[2] - _u(rng, c["target_distance"])])
            cam.fov_y = _u(rng, c["fov"])
        layout["camera_mode"] = mode
        return cam

    # -- traffic ---------------------------------------------------------------------
    def place_traffic(self, scene: Scene, rng, layout, occ: Occupancy):
        tc = self.cfg["traffic"]
        A = self.assets
        z0 = scene.camera.position[2] + 30.0
        z_end = scene.camera.position[2] - tc["max_distance"]
        gap_mean = _u(rng, tc["gap_mean"])
        if layout.get("crosswalk_z") is not None:
            zc = layout["crosswalk_z"]
            occ.add((-ROAD_HALF, ROAD_HALF, zc - 2.6, zc + 2.6))
        ego = layout.get("ego_lane")
        for lane in LANES:
            parking = lane["outer"] and lane["id"] != ego and rng.random() < tc["parking_lane_prob"]
            if parking:
                layout["parking_lanes"].append(lane["id"])
            z = z0 - rng.uniform(0, 8)
            while z > z_end:
                cls = "car" if parking else _choice_weighted(rng, tc["class_weights"])
                keys = A.keys_for_class(cls)
                key = keys[rng.integers(len(keys))]
                lo, hi = A[key].bounds
                length = hi[2] - lo[2]
                zc_obj = z - length / 2
                if cls in ("motorcycle", "bicycle") and not parking:
                    self._spawn_two_wheelers(scene, rng, occ, lane, cls, zc_obj)
                else:
                    x = lane["x"] + (0.85 * (1 if lane["x"] > 0 else -1) if parking else float(rng.uniform(-0.3, 0.3)))
                    yaw = lane["yaw"] + float(rng.uniform(-2, 2))
                    pos = (x, 0.0, zc_obj)
                    fp = Occupancy.footprint((lo, hi), pos, yaw, 0.3)
                    if occ.free(fp):
                        occ.add(fp)
                        speed = 0.0 if parking else _u(rng, SPEEDS[cls])
                        scene.add(key, pos, yaw, tints=A.random_tints(key, rng),
                                  velocity=list(speed * mu.heading_vector(yaw)),
                                  attributes={"lane": lane["id"], "parked": parking, "desired_speed": speed})
                z = zc_obj - length / 2 - (rng.uniform(0.8, 2.5) if parking else 2.0 + rng.exponential(gap_mean))

        # parked bicycles on the sidewalk
        bikes = A.keys_for_class("bicycle")
        for _ in range(int(rng.integers(tc["parked_bicycles"][0], tc["parked_bicycles"][1] + 1))):
            bkey = bikes[rng.integers(len(bikes))]
            side = 1 if rng.random() < 0.5 else -1
            pos = (side * (ROAD_HALF + 0.7), 0.15, float(rng.uniform(-60, -5)))
            yaw = float(rng.choice([90.0, -90.0]) + rng.uniform(-10, 10))
            fp = Occupancy.footprint(A[bkey].bounds, pos, yaw, 0.2)
            if occ.free(fp):
                occ.add(fp)
                scene.add(bkey, pos, yaw, tints=A.random_tints(bkey, rng), attributes={"parked": True})

    def _spawn_two_wheelers(self, scene, rng, occ, lane, cls, zc):
        A = self.assets
        keys = A.keys_for_class(cls)
        n = int(rng.choice([1, 1, 2, 2, 3])) if cls == "motorcycle" else 1
        if cls == "bicycle":
            offsets = [1.0 if lane["x"] > 0 else -1.0]
        else:
            offsets = list(rng.choice([-1.05, 0.0, 1.05], size=n, replace=False))
        speed = _u(rng, SPEEDS[cls])
        for dx in offsets:
            key = keys[rng.integers(len(keys))]
            yaw = lane["yaw"] + float(rng.uniform(-5, 5))
            pos = (lane["x"] + float(dx) + float(rng.uniform(-0.2, 0.2)), 0.0, zc + float(rng.uniform(-1.5, 1.5)))
            fp = Occupancy.footprint(A[key].bounds, pos, yaw, 0.25)
            if not occ.free(fp):
                continue
            occ.add(fp)
            v = speed * rng.uniform(0.9, 1.1)
            bike = scene.add(key, pos, yaw, tints=A.random_tints(key, rng), velocity=list(v * mu.heading_vector(yaw)),
                             attributes={"lane": lane["id"], "parked": False, "desired_speed": float(v), "has_rider": True})
            seat = A[key].options.get("seat", [0, 0.85, 0.2])
            scene.add("person_riding", pos, yaw, tints=A.random_tints("person_riding", rng),
                      parent=bike.uid, parent_offset=list(seat), attributes={"role": "rider", "vehicle_uid": bike.uid})

    # -- pedestrians -----------------------------------------------------------------
    def place_pedestrians(self, scene: Scene, rng, layout, occ: Occupancy):
        tc = self.cfg["traffic"]
        A = self.assets
        sw = layout["sidewalk_width"]
        cz = scene.camera.position[2]
        walkers = A.keys_for_class("person", role="walking") or ["person_walking"]
        standers = A.keys_for_class("person", role="standing") or ["person_standing"]
        n = int(rng.integers(tc["pedestrians"][0], tc["pedestrians"][1] + 1))
        for _ in range(n):
            for _try in range(15):
                side = 1 if rng.random() < 0.5 else -1
                walking = rng.random() < 0.6
                pool = walkers if walking else standers
                key = pool[rng.integers(len(pool))]
                pos = (side * (ROAD_HALF + float(rng.uniform(0.5, sw - 0.4))), 0.15, cz + float(rng.uniform(-110, 15)))
                yaw = (float(rng.choice([0.0, 180.0])) + float(rng.uniform(-12, 12))) if walking else float(rng.uniform(0, 360))
                fp = Occupancy.footprint(A[key].bounds, pos, yaw, 0.15)
                if occ.free(fp):
                    occ.add(fp)
                    speed = float(rng.uniform(1.0, 1.6)) if walking else 0.0
                    scene.add(key, pos, yaw, tints=A.random_tints(key, rng), velocity=list(speed * mu.heading_vector(yaw)),
                              attributes={"role": "pedestrian", "desired_speed": speed})
                    break
        if layout.get("crosswalk_z") is not None:
            zc = layout["crosswalk_z"]
            occ = Occupancy()               # the crosswalk itself is reserved against vehicles in occ
            k = int(rng.integers(tc["crossing_pedestrians"][0], tc["crossing_pedestrians"][1] + 1))
            for _ in range(k):
                for _try in range(10):
                    pos = (float(rng.uniform(-6.3, 6.3)), 0.0, zc + float(rng.uniform(-1.4, 1.4)))
                    yaw = float(rng.choice([90.0, -90.0]) + rng.uniform(-8, 8))
                    key = walkers[rng.integers(len(walkers))]
                    fp = Occupancy.footprint(A[key].bounds, pos, yaw, 0.1)
                    if occ.free(fp):
                        occ.add(fp)
                        speed = float(rng.uniform(1.0, 1.5))
                        scene.add(key, pos, yaw, tints=A.random_tints(key, rng),
                                  velocity=list(speed * mu.heading_vector(yaw)),
                                  attributes={"role": "pedestrian", "crossing": True, "desired_speed": speed})
                        break


# ----------------------------------------------------------------------------------
# Dynamic scenes: a tiny traffic simulator (constant speed + car following + red lights)
# ----------------------------------------------------------------------------------
def simulate_step(scene: Scene, assets: AssetLibrary, dt: float):
    movers = [o for o in scene.objects if o.parent is None and o.attributes.get("desired_speed", 0) > 0]
    agents = []
    for o in movers:
        lo, hi = assets[o.model].bounds
        h = mu.heading_vector(o.yaw)
        agents.append({"obj": o, "h": h, "len": float(hi[2] - lo[2]), "wid": float(hi[0] - lo[0]),
                       "lane": o.attributes.get("lane"), "v_des": float(o.attributes.get("desired_speed", 0.0))})
    cam = scene.camera
    ego = None
    if cam.mode == "dashcam" and np.linalg.norm(scene.ego_velocity) > 0:
        ego = {"pos": np.asarray(cam.position, float), "h": np.array([0, 0, -1.0]), "len": 4.5, "wid": 1.9,
               "v_des": float(scene.layout.get("ego_desired_speed", np.linalg.norm(scene.ego_velocity)))}

    def leader_gap(pos, h, wid, length, lane_yaw):
        best = 1e9
        others = [(np.asarray(a["obj"].position, float), a["h"], a["len"], a["wid"]) for a in agents]
        if ego is not None:
            others.append((ego["pos"] + np.array([0, 0, 2.0]), ego["h"], ego["len"], ego["wid"]))
        for p2, h2, l2, w2 in others:
            d = p2 - pos
            ahead = float(np.dot(d, h))
            lateral = abs(float(d[0] * h[2] - d[2] * h[0]))
            if ahead <= 0.01 or lateral > (wid + w2) / 2 + 0.15 or np.dot(h, h2) < 0.5:
                continue
            best = min(best, ahead - (length + l2) / 2)
        for sl in scene.layout.get("stop_lines", []):
            if sl["state"] in ("red", "yellow") and abs(((lane_yaw - sl["direction"] + 180) % 360) - 180) < 30:
                ahead = float(np.dot(np.array([0, 0, sl["z"]]) - np.array([0, 0, pos[2]]), h))
                if ahead > -0.5:
                    best = min(best, ahead - length / 2)
        return best

    for a in agents:
        o = a["obj"]
        if o.model.startswith("person"):
            v = a["v_des"]
            if o.attributes.get("role") == "pedestrian" and not o.attributes.get("crossing"):
                sw = scene.layout.get("sidewalk_width", 4.0)          # walk along the sidewalk, not off it
                x_in = ROAD_HALF + 0.3, ROAD_HALF + sw - 0.3
                if not x_in[0] <= abs(o.position[0] + v * a["h"][0] * dt) <= x_in[1]:
                    a["h"] = np.array([0.0, 0.0, float(np.sign(a["h"][2]) or 1.0)])
                    o.yaw = 0.0 if a["h"][2] < 0 else 180.0
        else:
            gap = leader_gap(np.asarray(o.position, float), a["h"], a["wid"], a["len"], o.yaw)
            v = float(np.clip((gap - 2.0) / 1.2, 0.0, a["v_des"]))
        o.velocity = list(v * a["h"])
        o.position = [o.position[i] + o.velocity[i] * dt for i in range(3)]
    if ego is not None:
        gap = leader_gap(ego["pos"] - np.array([0, 0, 2.0]), ego["h"], ego["wid"], ego["len"], 0.0)
        v = float(np.clip((gap - 2.0) / 1.2, 0.0, ego["v_des"]))
        scene.ego_velocity = [0.0, 0.0, -v]
        cam.position = [cam.position[i] + scene.ego_velocity[i] * dt for i in range(3)]
    scene.sync_children()
    scene.frame += 1
    scene.time += dt
