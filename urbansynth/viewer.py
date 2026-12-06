"""Interactive viewer and scene editor (GLFW window, same renderer as the batch generator).

View modes  : 1 RGB | 2 depth | 3 semantic | 4 instance | 5 labels overlay (boxes + masks)
Camera      : W/A/S/D move, Q/E down/up, Shift faster, right-mouse drag look, wheel = FOV
Editing     : left click selects an object (GPU picking from the label buffer);
              arrow keys move it, [ / ] rotate, Delete removes it,
              B cycles the brush class, N or middle click adds one at the mouse cursor
Scene       : R new random scene, T time of day, C camera rig, G fog, Space play/pause traffic
Export      : P save the current frame as a labelled sample, K save the scene JSON, F12 screenshot
"""
from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path

import glfw
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

from . import mathutil as mu
from .assets import AssetLibrary
from .classes import BY_NAME
from .exporters import DatasetWriter
from .generator import ROAD_HALF, Occupancy, StreetGenerator, simulate_step
from .gl_context import create_context, destroy_context, gl_info
from .labels import extract_instances
from .renderer import Renderer
from .scene import Scene
from .shader import ShaderProgram
from .visualize import draw_overlay

MODES = ["RGB", "Depth", "Semantic", "Instance", "Labels"]
TODS = ["morning", "noon", "afternoon", "sunset", "overcast", "night"]
RIGS = ["dashcam", "cctv", "drone"]
BRUSH_CLASSES = ["car", "motorcycle", "bus", "truck", "bicycle", "person", "traffic_light", "traffic_sign"]


def make_brushes(assets) -> list:
    """(class, model keys) for every placeable class; riders are attached automatically."""
    out = []
    for c in BRUSH_CLASSES:
        keys = [k for k in assets.keys_for_class(c) if k != "person_riding"]
        if keys:
            out.append((c, keys))
    return out
OUT = Path(__file__).resolve().parents[1] / "output"


def _rel(p) -> str:
    """Path for the status line, relative to the project folder when possible."""
    try:
        return str(Path(p).resolve().relative_to(OUT.parent))
    except ValueError:
        return Path(p).name


def _font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Viewer:
    def __init__(self, cfg, scene_file=None, seed=7, width=1280, height=720):
        self.cfg = cfg
        self.win = create_context(width, height, "UrbanSynth - interactive viewer", visible=True)
        self.gl = gl_info()
        self.assets = AssetLibrary()
        self.brushes = make_brushes(self.assets)
        fbw, fbh = glfw.get_framebuffer_size(self.win)
        self.renderer = Renderer(self.assets, fbw, fbh, cfg["image"]["msaa"], cfg["image"]["shadow_map_size"])
        self.gen = StreetGenerator(self.assets, cfg)
        self.display = ShaderProgram("fullscreen.vert", "display.frag")
        self.hud_prog = ShaderProgram("fullscreen.vert", "hud.frag")
        self.vao = GL.glGenVertexArrays(1)
        self.lut_tex, self.overlay_tex, self.hud_tex = GL.glGenTextures(3)
        for t in (self.lut_tex, self.overlay_tex, self.hud_tex):
            GL.glBindTexture(GL.GL_TEXTURE_2D, t)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR if t != self.lut_tex else GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR if t != self.lut_tex else GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        self.font = _font(15)
        self.seed = seed
        if scene_file:
            with open(scene_file) as f:
                self.scene = self.gen.from_spec(json.load(f))
        else:
            self.scene = self.gen.generate(seed)
        self.scene_file = scene_file
        self.mode = 0
        self.selected_uid = None
        self.brush = 0
        self.playing = False
        self.show_hud = True
        self.rmb = False
        self.last_cursor = None
        self.status = "ready"
        self.fps = 0.0
        self.writer = None
        self.capture_count = 0
        self.tod_idx = TODS.index(self.scene.environment.time_of_day) if self.scene.environment.time_of_day in TODS else 1
        self.rig_idx = RIGS.index(self.scene.camera.mode) if self.scene.camera.mode in RIGS else 0
        self._hud_key = None
        self._hud_size = (1, 1)
        self._overlay_dirty = True
        self.scripted = False                       # True while --script runs: real input is ignored
        glfw.set_key_callback(self.win, lambda *a: None if self.scripted else self.on_key(*a))
        glfw.set_mouse_button_callback(self.win, lambda *a: None if self.scripted else self.on_mouse(*a))
        glfw.set_cursor_pos_callback(self.win, lambda *a: None if self.scripted else self.on_cursor(*a))
        glfw.set_scroll_callback(self.win, lambda *a: None if self.scripted else self.on_scroll(*a))

    # ------------------------------------------------------------------------------
    # scene operations
    # ------------------------------------------------------------------------------
    def new_scene(self, seed=None):
        self.seed = self.seed + 1 if seed is None else seed
        self.scene = self.gen.generate(self.seed)
        self.selected_uid = None
        self.tod_idx = TODS.index(self.scene.environment.time_of_day)
        self.rig_idx = RIGS.index(self.scene.camera.mode)
        self.status = f"new random scene (seed {self.seed})"

    def set_time_of_day(self, idx):
        self.tod_idx = idx % len(TODS)
        rng = np.random.default_rng(self.seed * 31 + self.tod_idx)
        self.scene.environment = self.gen.sample_environment(rng, TODS[self.tod_idx])
        self.scene.environment.noise_std = 0.0
        self.status = f"time of day: {TODS[self.tod_idx]}"

    def set_rig(self, idx):
        self.rig_idx = idx % len(RIGS)
        rng = np.random.default_rng(self.seed * 17 + self.rig_idx)
        w, h = self.scene.camera.width, self.scene.camera.height
        self.scene.camera = self.gen.sample_camera(rng, dict(self.scene.layout), Occupancy(), RIGS[self.rig_idx])
        self.scene.camera.width, self.scene.camera.height = w, h
        self.gen._clear_view(self.scene)                   # no camera inside a tree crown
        if RIGS[self.rig_idx] == "dashcam":                # ... nor inside a vehicle: clear the ego footprint
            cx, cz = self.scene.camera.position[0], self.scene.camera.position[2]
            ego = (cx - 1.1, cx + 1.1, cz - 2.0, cz + 4.0)
            for o in list(self.scene.objects):
                info = self.assets[o.model]
                if o.parent is None and info.cls in ("car", "bus", "truck", "motorcycle", "bicycle"):
                    fp = Occupancy.footprint(info.bounds, o.position, o.yaw, 0.0, o.scale)
                    if not (fp[1] <= ego[0] or fp[0] >= ego[1] or fp[3] <= ego[2] or fp[2] >= ego[3]):
                        self.scene.remove(o.uid)
        self.status = f"camera rig: {RIGS[self.rig_idx]}"

    def toggle_fog(self):
        env = self.scene.environment
        env.fog_density = 0.002 if env.fog_density > 0.01 else 0.022
        self.status = f"fog density {env.fog_density}"

    def cursor_world_point(self, x, y):
        cam = self.scene.camera
        lid, depth = self.renderer.pick(int(x), int(y))
        t = math.tan(math.radians(cam.fov_y) / 2)
        ndc_x = (x + 0.5) / cam.width * 2 - 1
        ndc_y = 1 - (y + 0.5) / cam.height * 2
        d_cam = np.array([ndc_x * t * cam.width / cam.height, ndc_y * t, -1.0])
        d_w = cam.rotation() @ d_cam
        origin = np.asarray(cam.position, float)
        if depth > 0:
            p = origin + d_w * depth
            if p[1] < 0.5:
                return p
        if d_w[1] >= -1e-4:
            return None
        return origin + d_w * (-origin[1] / d_w[1])

    def add_at_cursor(self, x, y):
        p = self.cursor_world_point(x, y)
        if p is None:
            self.status = "no ground under the cursor"
            return
        cls, keys = self.brushes[self.brush]
        rng = np.random.default_rng(int(time.time() * 1000) % 2**32)
        key = keys[rng.integers(len(keys))]
        yaw = 0.0 if p[0] > 0 else 180.0
        if cls == "person":
            yaw = float(rng.uniform(0, 360))
        on_walk = abs(p[0]) > ROAD_HALF
        pos = [float(p[0]), 0.15 if on_walk else 0.0, float(p[2])]
        attrs = {"lane": None, "parked": False, "desired_speed": 0.0, "added_by": "user"}
        if "sign_type" in self.assets[key].options:
            attrs["sign_type"] = self.assets[key].options["sign_type"]
        state = "red" if cls == "traffic_light" else None
        obj = self.scene.add(key, pos, yaw, tints=self.assets.random_tints(key, rng), attributes=attrs, state=state)
        if cls in ("motorcycle", "bicycle"):
            seat = self.assets[key].options.get("seat", [0, 0.85, 0.2])
            self.scene.add("person_riding", pos, yaw, tints=self.assets.random_tints("person_riding", rng),
                           parent=obj.uid, parent_offset=list(seat), attributes={"role": "rider", "vehicle_uid": obj.uid})
            obj.attributes["has_rider"] = True
        self.scene.sync_children()
        self.selected_uid = obj.uid
        self.status = f"added {key} #{obj.uid} at ({pos[0]:.1f}, {pos[2]:.1f})"

    def select_at(self, x, y):
        lid, _ = self.renderer.pick(int(x), int(y))
        info = self.renderer.last_labels.get(lid)
        if info and info.is_thing:
            obj = self.scene.by_uid(info.uid)
            if obj.parent is not None:                        # clicking a rider selects its vehicle
                obj = self.scene.by_uid(obj.parent) or obj
            self.selected_uid = obj.uid
            self.status = f"selected {obj.model} #{obj.uid}"
        else:
            self.selected_uid = None
            self.status = f"clicked {info.class_name if info else 'sky'} (not editable)"

    def selected(self):
        return self.scene.by_uid(self.selected_uid) if self.selected_uid else None

    def save_sample(self):
        if self.writer is None:
            root = OUT / "viewer_captures"
            self.writer = DatasetWriter(root, self.cfg, self.gl)
            self.capture_count = len(list((root / "metadata").glob("*.json")))
        frame = self.renderer.render(self.scene)
        inst, idx = extract_instances(self.scene, frame, self.assets, self.cfg["labels"])
        stem = f"capture_{self.capture_count:04d}"
        self.writer.add_frame(stem, "train", self.scene, frame, inst, idx)
        self.writer.finalize()
        self.capture_count += 1
        self.status = f"saved labelled sample {stem} ({sum(i['annotated'] for i in inst)} objects) -> {_rel(self.writer.root)}"

    def save_scene(self):
        p = OUT / "viewer_scenes" / f"scene_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
        self.scene.save(p)
        self.status = f"scene saved -> {_rel(p)}"

    def screenshot(self, path=None):
        w, h = glfw.get_framebuffer_size(self.win)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
        GL.glReadBuffer(GL.GL_BACK)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        buf = np.empty((h, w, 3), np.uint8)
        GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, buf)
        p = Path(path) if path else OUT / "screenshots" / f"viewer_{dt.datetime.now():%Y%m%d_%H%M%S}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(buf[::-1]).save(p)
        self.status = f"screenshot -> {_rel(p)}"
        return p

    # ------------------------------------------------------------------------------
    # input
    # ------------------------------------------------------------------------------
    def on_key(self, win, key, sc, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        obj = self.selected()
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif glfw.KEY_1 <= key <= glfw.KEY_5:
            self.mode = key - glfw.KEY_1
            self._overlay_dirty = True
        elif key == glfw.KEY_R:
            self.new_scene()
        elif key == glfw.KEY_T:
            self.set_time_of_day(self.tod_idx + 1)
        elif key == glfw.KEY_C:
            self.set_rig(self.rig_idx + 1)
        elif key == glfw.KEY_G:
            self.toggle_fog()
        elif key == glfw.KEY_SPACE:
            self.playing = not self.playing
            if self.playing and self.scene.camera.mode == "dashcam" and not any(self.scene.ego_velocity):
                self.scene.ego_velocity = [0.0, 0.0, -8.0]
                self.scene.layout["ego_desired_speed"] = 8.0
            self.status = "simulation running" if self.playing else "simulation paused"
        elif key == glfw.KEY_H:
            self.show_hud = not self.show_hud
        elif key == glfw.KEY_B:
            self.brush = (self.brush + 1) % len(self.brushes)
            self.status = f"brush: {self.brushes[self.brush][0]}"
        elif key == glfw.KEY_N:
            self.add_at_cursor(*glfw.get_cursor_pos(win))
        elif key == glfw.KEY_P:
            self.save_sample()
        elif key == glfw.KEY_K or (key == glfw.KEY_S and mods & glfw.MOD_CONTROL):
            self.save_scene()
        elif key == glfw.KEY_F12:
            self._want_shot = True
        elif obj is not None and key in (glfw.KEY_DELETE, glfw.KEY_BACKSPACE, glfw.KEY_X):
            self.scene.remove(obj.uid)
            self.status = f"deleted #{obj.uid}"
            self.selected_uid = None
        elif obj is not None and key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
            obj.yaw += 15.0 if key == glfw.KEY_LEFT_BRACKET else -15.0
            self.scene.sync_children()
        elif obj is not None and key in (glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_UP, glfw.KEY_DOWN):
            step = 2.0 if mods & glfw.MOD_SHIFT else 0.5
            dx = {glfw.KEY_LEFT: -step, glfw.KEY_RIGHT: step}.get(key, 0.0)
            dz = {glfw.KEY_UP: -step, glfw.KEY_DOWN: step}.get(key, 0.0)
            obj.position = [obj.position[0] + dx, obj.position[1], obj.position[2] + dz]
            self.scene.sync_children()
            self.status = f"moved #{obj.uid} to ({obj.position[0]:.1f}, {obj.position[2]:.1f})"
        self._overlay_dirty = True

    def on_mouse(self, win, button, action, mods):
        x, y = glfw.get_cursor_pos(win)
        if button == glfw.MOUSE_BUTTON_RIGHT:
            self.rmb = action == glfw.PRESS
            self.last_cursor = (x, y)
        elif button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self.select_at(x, y)
        elif button == glfw.MOUSE_BUTTON_MIDDLE and action == glfw.PRESS:
            self.add_at_cursor(x, y)
        self._overlay_dirty = True

    def on_cursor(self, win, x, y):
        if self.rmb and self.last_cursor:
            cam = self.scene.camera
            cam.yaw -= (x - self.last_cursor[0]) * 0.15
            cam.pitch = float(np.clip(cam.pitch - (y - self.last_cursor[1]) * 0.15, -89, 89))
            self.last_cursor = (x, y)
            self._overlay_dirty = True

    def on_scroll(self, win, dx, dy):
        cam = self.scene.camera
        cam.fov_y = float(np.clip(cam.fov_y - dy * 2.0, 20, 100))
        self._overlay_dirty = True

    def move_camera(self, dt_s):
        w = self.win
        cam = self.scene.camera
        speed = (25.0 if glfw.get_key(w, glfw.KEY_LEFT_SHIFT) == glfw.PRESS else 8.0) * dt_s
        R = cam.rotation()
        fwd, right = R @ np.array([0, 0, -1.0]), R @ np.array([1.0, 0, 0])
        mv = np.zeros(3)
        for key, vec in ((glfw.KEY_W, fwd), (glfw.KEY_S, -fwd), (glfw.KEY_D, right), (glfw.KEY_A, -right),
                         (glfw.KEY_E, np.array([0, 1.0, 0])), (glfw.KEY_Q, np.array([0, -1.0, 0]))):
            if glfw.get_key(w, key) == glfw.PRESS:
                mv += vec
        if self.selected() is None:
            for key, dyaw, dpitch in ((glfw.KEY_LEFT, 1, 0), (glfw.KEY_RIGHT, -1, 0), (glfw.KEY_UP, 0, 1), (glfw.KEY_DOWN, 0, -1)):
                if glfw.get_key(w, key) == glfw.PRESS:
                    cam.yaw += dyaw * 60 * dt_s
                    cam.pitch = float(np.clip(cam.pitch + dpitch * 60 * dt_s, -89, 89))
                    self._overlay_dirty = True
        if np.any(mv):
            cam.position = list(np.asarray(cam.position) + mv * speed)
            cam.position[1] = max(cam.position[1], 0.3)
            self._overlay_dirty = True

    # ------------------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------------------
    def _update_lut(self):
        labels = self.renderer.last_labels
        n = max(labels, default=0) + 1
        lut = np.zeros((1, n, 4), np.uint8)
        lut[0, 0] = (*BY_NAME["sky"].color, 255)
        for lid, info in labels.items():
            lut[0, lid, :3] = BY_NAME[info.class_name].color
            lut[0, lid, 3] = 255
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.lut_tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, n, 1, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, lut)

    def _update_overlay(self):
        frame = self.renderer.render(self.scene, labels=True, amodal=True)
        inst, _ = extract_instances(self.scene, frame, self.assets, self.cfg["labels"])
        img = draw_overlay(frame.rgb, frame.ids, inst)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.overlay_tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        h, w = img.shape[:2]
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, w, h, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(img[::-1]))
        self._overlay_dirty = False
        self._overlay_count = sum(i["annotated"] for i in inst)

    def _hud_lines(self):
        s, env, cam = self.scene, self.scene.environment, self.scene.camera
        things = sum(1 for o in s.objects if self.assets[o.model].is_thing)
        sel = self.selected()
        sel_txt = f"{sel.model} #{sel.uid} pos=({sel.position[0]:.1f},{sel.position[2]:.1f}) yaw={sel.yaw:.0f}" if sel else "none"
        return [
            f"UrbanSynth viewer | view: {MODES[self.mode]} | {cam.mode}, {env.time_of_day}, fog {env.fog_density:.3f} | "
            f"fov {cam.fov_y:.0f} | {self.fps:4.1f} fps",
            f"scene '{s.name}' seed {s.seed}: {len(s.objects)} objects ({things} labelled things) | selected: {sel_txt} | "
            f"brush: {self.brushes[self.brush][0]} | traffic {'PLAYING' if self.playing else 'paused'}",
            f"> {self.status}",
            "[1-5] RGB/Depth/Semantic/Instance/Labels  [WASD QE] move  [RMB drag] look  [wheel] FOV  [H] hide help",
            "[LMB] select  [arrows] move  [ [ ] ] rotate  [Del] delete  [B] brush  [N/MMB] add at cursor",
            "[R] new scene  [T] time of day  [C] camera rig  [G] fog  [Space] play  [P] save sample  [K] save scene  [F12] shot",
        ]

    def _draw_hud(self, fbw, fbh):
        lines = self._hud_lines()
        key = tuple(lines)
        if key != self._hud_key:
            pad, lh = 8, 20
            width = max(int(self.font.getlength(l)) for l in lines) + 2 * pad
            img = Image.new("RGBA", (width, lh * len(lines) + 2 * pad), (10, 12, 18, 170))
            d = ImageDraw.Draw(img)
            for i, l in enumerate(lines):
                col = (255, 214, 90, 255) if i == 2 else ((235, 235, 235, 255) if i < 2 else (170, 200, 240, 255))
                d.text((pad, pad + i * lh), l, font=self.font, fill=col)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.hud_tex)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, img.width, img.height, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                            np.asarray(img))
            self._hud_key, self._hud_size = key, img.size
        w, h = self._hud_size
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        self.hud_prog.use()
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.hud_tex)
        self.hud_prog.set_int("u_hud", 0)
        uw, uh = min(w / fbw, 1.0), h / fbh
        loc = self.hud_prog.loc("u_rect")
        GL.glUniform4f(loc, 0.006, 1.0 - uh - 0.01, uw, uh)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glDisable(GL.GL_BLEND)

    def draw(self):
        fbw, fbh = glfw.get_framebuffer_size(self.win)
        if fbw == 0 or fbh == 0:
            return
        cam = self.scene.camera
        cam.width, cam.height = fbw, fbh
        self.renderer.render(self.scene, labels=True, amodal=False, readback=False)
        if self.mode == 4 and self._overlay_dirty:
            self._update_overlay()
        self._update_lut()
        t = self.renderer.targets
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glViewport(0, 0, fbw, fbh)
        GL.glDisable(GL.GL_DEPTH_TEST)
        p = self.display
        p.use()
        for unit, tex, name in ((0, t.color_tex, "u_rgb"), (1, t.id_tex, "u_ids"), (2, t.depth_tex, "u_depth"),
                                (3, self.lut_tex, "u_lut"), (4, self.overlay_tex, "u_overlay")):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            p.set_int(name, unit)
        p.set_int("u_mode", self.mode)
        p.set_float("u_maxDepth", 150.0)
        sel_lid = 0
        if self.selected_uid:
            for lid, info in self.renderer.last_labels.items():
                if info.uid == self.selected_uid and info.is_thing:
                    sel_lid = lid
                    break
        p.set_uint("u_selected", sel_lid)
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        if self.show_hud:
            self._draw_hud(fbw, fbh)
        GL.glEnable(GL.GL_DEPTH_TEST)

    # ------------------------------------------------------------------------------
    def run(self, script: str | None = None):
        last = time.time()
        acc, frames = 0.0, 0
        self._want_shot = False
        commands = [c.strip() for c in script.split(";") if c.strip()] if script else []
        self.scripted = bool(commands)
        wait = 0
        while not glfw.window_should_close(self.win):
            glfw.poll_events()
            now = time.time()
            dt_s = min(now - last, 0.1)
            last = now
            if not self.scripted:
                self.move_camera(dt_s)
            if self.playing:
                simulate_step(self.scene, self.assets, dt_s)
                self._overlay_dirty = True
            self.draw()
            if self._want_shot:
                self.screenshot()
                self._want_shot = False
            if commands and wait <= 0:
                wait = self._run_command(commands.pop(0))
            elif not commands and script:
                break
            wait -= 1
            glfw.swap_buffers(self.win)
            frames += 1
            acc += dt_s
            if acc > 0.5:
                self.fps, acc, frames = frames / acc, 0.0, 0
        destroy_context(self.win)

    def _run_command(self, cmd: str) -> int:
        """Automation used to produce the report screenshots, e.g. --script "mode 2; shot a.png"."""
        op, *args = cmd.split()
        if op == "mode":
            self.mode = int(args[0]) - 1
        elif op == "shot":
            self.screenshot(args[0])
        elif op == "pick":
            self.select_at(float(args[0]), float(args[1]))
        elif op == "select_class":                      # select the largest visible object of a class
            frame = self.renderer.render(self.scene, labels=True, amodal=False)
            counts = np.bincount(frame.ids.ravel())
            cands = [l for l, i in frame.labels.items() if i.class_name == args[0] and l < len(counts) and counts[l] > 0]
            if cands:
                best = max(cands, key=lambda l: counts[l])
                self.selected_uid = frame.labels[best].uid
                o = self.selected()
                self.status = f"selected {o.model} #{o.uid}"
        elif op == "add":
            self.brush = [b[0] for b in self.brushes].index(args[0])
            self.add_at_cursor(float(args[1]), float(args[2]))
        elif op == "move":
            o = self.selected()
            if o:
                o.position = [o.position[0] + float(args[0]), o.position[1], o.position[2] + float(args[1])]
                self.scene.sync_children()
        elif op == "rotate":
            o = self.selected()
            if o:
                o.yaw += float(args[0])
                self.scene.sync_children()
        elif op == "deselect":
            self.selected_uid = None
        elif op == "delete":
            if self.selected():
                self.scene.remove(self.selected_uid)
                self.selected_uid = None
        elif op == "tod":
            self.set_time_of_day(TODS.index(args[0]))
        elif op == "rig":
            self.set_rig(RIGS.index(args[0]))
        elif op == "seed":
            self.new_scene(int(args[0]))
        elif op == "hud":
            self.show_hud = args[0] == "on"
        elif op == "play":
            self.playing = args[0] == "on"
        elif op == "status":
            self.status = " ".join(args)
        elif op == "save_sample":
            self.save_sample()
        elif op == "save_scene":
            self.save_scene()
        elif op == "wait":
            return int(args[0])
        self._overlay_dirty = True
        return 2


def run_viewer(cfg, scene_file=None, seed=7, width=1280, height=720, script=None):
    v = Viewer(cfg, scene_file, seed, width, height)
    v.run(script)
