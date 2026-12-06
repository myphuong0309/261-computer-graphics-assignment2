"""Multi-pass OpenGL renderer producing pixel-aligned RGB, label-id and depth buffers.

Per frame:
  1. shadow pass   - depth from the sun into a 4096^2 shadow map (orthographic, texel-snapped)
  2. sky pass      - full-screen triangle, analytic sky (into the MSAA target)
  3. beauty pass   - all objects, Blinn-Phong/PCF/fog/tone-map, 4x MSAA, resolved to a texture
  4. label pass    - same geometry, MRT: uint label id + float metric depth (no AA -> exact)
  5. amodal pass   - (things only) each object alone, counted with GL occlusion queries,
                     giving the un-occluded pixel area used for occlusion statistics
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from OpenGL import GL

from . import mathutil as mu
from .assets import TEXTURE_DIR, AssetLibrary
from .classes import BY_NAME
from .gpu import GpuMesh, RenderTargets, TextureCache
from .scene import Scene
from .shader import ShaderProgram

NO_SHADOW_CASTERS = {"ground_plane", "road_4lane", "crosswalk", "sidewalk_block"}
UV_MODES = {"mesh": 0, "world": 1, "box": 2}
LAMP_COLORS = {"red": (1.0, 0.08, 0.04), "yellow": (1.0, 0.55, 0.02), "green": (0.05, 1.0, 0.45)}


@dataclass
class DrawPart:
    start: int
    count: int
    kd: tuple
    ks: tuple
    ke: tuple
    ns: float
    reflectivity: float
    texture: int
    uv_mode: int
    uv_scale: tuple
    uv_offset: tuple
    facade: bool
    facade_mode: int
    facade_cells: tuple
    use_vcolor: bool
    label_id: int
    is_thing_part: bool


@dataclass
class DrawItem:
    obj: object
    gpu: GpuMesh
    model: np.ndarray
    normal_mat: np.ndarray
    parts: list
    label_id: int
    is_thing: bool
    center: np.ndarray
    radius: float
    casts_shadow: bool


@dataclass
class LabelInfo:
    label_id: int
    semantic_id: int
    class_name: str
    uid: int
    is_thing: bool
    model: str


@dataclass
class FrameResult:
    rgb: np.ndarray                      # (H, W, 3) uint8
    ids: np.ndarray                      # (H, W) uint32 per-frame label ids (0 = sky)
    depth: np.ndarray                    # (H, W) float32 metres, 0 = no surface (sky)
    labels: dict                         # label id -> LabelInfo
    amodal: dict = field(default_factory=dict)   # label id -> un-occluded pixel count
    in_frustum: set = field(default_factory=set)  # uids of things inside the view frustum


def _frustum_planes(M: np.ndarray) -> np.ndarray:
    """Gribb/Hartmann plane extraction from a view-projection matrix (planes as rows, normalised)."""
    r = M
    planes = np.array([r[3] + r[0], r[3] - r[0], r[3] + r[1], r[3] - r[1], r[3] + r[2], r[3] - r[2]])
    return planes / np.linalg.norm(planes[:, :3], axis=1, keepdims=True)


def _sphere_visible(planes, c, r) -> bool:
    return bool(np.all(planes[:, :3] @ c + planes[:, 3] > -r))


class Renderer:
    def __init__(self, assets: AssetLibrary, width: int, height: int, samples: int = 4, shadow_size: int = 4096):
        self.assets = assets
        self.targets = RenderTargets(width, height, samples, shadow_size)
        self.scene_prog = ShaderProgram("scene.vert", "scene.frag")
        self.label_prog = ShaderProgram("label.vert", "label.frag")
        self.shadow_prog = ShaderProgram("shadow.vert", "shadow.frag")
        self.sky_prog = ShaderProgram("fullscreen.vert", "sky.frag")
        self.empty_vao = GL.glGenVertexArrays(1)
        self.textures = TextureCache()
        self._gpu: dict = {}
        self.last_draws: list = []
        self.last_labels: dict = {}

    @property
    def size(self):
        return self.targets.width, self.targets.height

    def resize(self, w, h):
        self.targets.resize(w, h)

    def gpu_mesh(self, key) -> GpuMesh:
        if key not in self._gpu:
            self._gpu[key] = GpuMesh(self.assets[key].mesh)
        return self._gpu[key]

    # ---------------------------------------------------------------------------------
    # Draw list + label table
    # ---------------------------------------------------------------------------------
    def prepare(self, scene: Scene):
        env = scene.environment
        draws, labels = [], {}
        next_id = 1
        for obj in scene.objects:
            info = self.assets[obj.model]
            gpu = self.gpu_mesh(obj.model)
            M = scene.world_matrix(obj)
            cls = BY_NAME[info.cls]
            main_id = next_id
            labels[main_id] = LabelInfo(main_id, cls.semantic_id, cls.name, obj.uid, cls.is_thing, obj.model)
            next_id += 1
            part_ids = {}
            for mat_name, part_cls in info.part_labels.items():
                pc = BY_NAME[part_cls]
                part_ids[mat_name] = next_id
                labels[next_id] = LabelInfo(next_id, pc.semantic_id, pc.name, obj.uid, False, obj.model)
                next_id += 1
            state_mat = info.options.get("states", {}).get(obj.state) if obj.state else None
            state_mats = set(info.options.get("states", {}).values())
            parts = []
            for sm in gpu.submeshes:
                m = sm.material
                kd = obj.tints.get(m.name, m.kd)
                ke = np.asarray(mu.srgb_to_linear(m.ke), float)
                if m.role in ("headlight", "taillight"):
                    ke = ke * env.headlight_boost
                elif m.role == "lamp_light" and env.street_lights_on:
                    ke = np.array([1.0, 0.82, 0.55]) * 6.0
                elif m.name in state_mats:
                    if m.name == state_mat:
                        ke = np.asarray(LAMP_COLORS.get(obj.state, (1, 1, 1))) * 4.0
                        kd = (0.9, 0.9, 0.9)
                    else:
                        ke = np.zeros(3)
                tex_name = obj.textures.get(m.name)
                tex_path = str(TEXTURE_DIR / tex_name) if tex_name else m.map_kd
                tp = info.options.get("texture_params", {}).get(tex_name, {}) if tex_name else {}
                ks_max = max(m.ks)
                refl = (ks_max ** 2) * 0.5 if m.ns >= 40 else 0.0
                parts.append(DrawPart(
                    sm.start, sm.count, tuple(mu.srgb_to_linear(kd)), tuple(mu.srgb_to_linear(m.ks)), tuple(ke),
                    float(m.ns), float(refl), self.textures.get(tex_path) if tex_path else 0,
                    UV_MODES.get(m.uv_mode, 0), tuple(tp.get("uv_scale", m.uv_scale)), tuple(m.uv_offset), m.facade,
                    1 if tp.get("facade_mode", m.facade_mode) == "photo" else 0, tuple(tp.get("cells", m.facade_cells)),
                    gpu.has_vertex_colors,
                    part_ids.get(m.name, main_id), m.name not in part_ids))
            lo, hi = info.bounds
            corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            wc = (M @ corners.T).T[:, :3]
            center = wc.mean(0)
            radius = float(np.max(np.linalg.norm(wc - center, axis=1)))
            draws.append(DrawItem(obj, gpu, M, mu.normal_matrix(M), parts, main_id, cls.is_thing, center, radius,
                                  obj.model not in NO_SHADOW_CASTERS))
        self.last_draws, self.last_labels = draws, labels
        return draws, labels

    # ---------------------------------------------------------------------------------
    # Passes
    # ---------------------------------------------------------------------------------
    def _light_matrix(self, scene: Scene):
        cam = scene.camera
        f = cam.forward()
        flat = np.array([f[0], 0.0, f[2]])
        flat = flat / np.linalg.norm(flat) if np.linalg.norm(flat) > 1e-3 else np.array([0, 0, -1.0])
        R = 80.0 if cam.mode == "dashcam" else 100.0
        center = np.array([cam.position[0], 0.0, cam.position[2]]) + flat * R * 0.65
        L = scene.environment.sun_direction()
        up = (0, 1, 0) if abs(L[1]) < 0.99 else (0, 0, 1)
        view = mu.look_at(center + L * 300.0, center, up)
        texel = 2 * R / self.targets.shadow_size
        c_ls = view @ np.append(center, 1.0)                    # snap to texels -> stable shadows
        view = mu.translate([-(c_ls[0] - np.floor(c_ls[0] / texel) * texel),
                             -(c_ls[1] - np.floor(c_ls[1] / texel) * texel), 0]) @ view
        proj = mu.orthographic(-R, R, -R, R, 1.0, 700.0)
        return proj @ view, texel

    def _shadow_pass(self, draws, light_vp):
        t = self.targets
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, t.shadow_fbo)
        GL.glViewport(0, 0, t.shadow_size, t.shadow_size)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.5, 3.0)
        p = self.shadow_prog
        p.use()
        p.set_mat4("u_lightVP", light_vp)
        planes = _frustum_planes(light_vp)
        for d in draws:
            if not d.casts_shadow or not _sphere_visible(planes, d.center, d.radius):
                continue
            p.set_mat4("u_model", d.model)
            GL.glBindVertexArray(d.gpu.vao)
            for part in d.parts:
                d.gpu.draw_range(part.start, part.count)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def _set_env_uniforms(self, prog: ShaderProgram, scene: Scene):
        env = scene.environment
        lin = mu.srgb_to_linear
        prog.set_vec3("u_sunDir", env.sun_direction())
        prog.set_vec3("u_sunColor", lin(env.sun_color) * env.sun_intensity)
        prog.set_vec3("u_zenith", lin(env.sky_zenith))
        prog.set_vec3("u_horizon", lin(env.sky_horizon))
        prog.set_vec3("u_groundColor", lin(env.ground_color))
        prog.set_float("u_cloudCover", env.cloud_cover)
        rs = np.random.default_rng(scene.seed)
        prog.set_vec2("u_cloudOffset", rs.uniform(-50, 50, 2))
        prog.set_float("u_stars", 1.0 if env.time_of_day == "night" else 0.0)
        prog.set_float("u_exposure", env.exposure)

    def _sky_pass(self, scene: Scene):
        cam = scene.camera
        V = cam.view_matrix().copy()
        V[:3, 3] = 0.0
        p = self.sky_prog
        p.use()
        self._set_env_uniforms(p, scene)
        p.set_mat4("u_invViewProj", np.linalg.inv(cam.projection_matrix() @ V))
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glBindVertexArray(self.empty_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _point_lights(self, scene: Scene, draws):
        env = scene.environment
        if not env.street_lights_on:
            return []
        cam = np.asarray(scene.camera.position, float)
        fwd = scene.camera.forward()
        lights = []
        for d in draws:
            off = self.assets[d.obj.model].options.get("light_offset")
            if off is None:
                continue
            wp = (d.model @ np.append(off, 1.0))[:3]
            rel = wp - cam
            if np.dot(rel, fwd) < -15:
                continue
            lights.append((np.linalg.norm(rel), wp))
        lights.sort(key=lambda x: x[0])
        return [wp for _, wp in lights[:16]]

    def _beauty_pass(self, scene: Scene, draws, light_vp, texel, planes):
        t = self.targets
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, t.msaa_fbo)
        GL.glViewport(0, 0, t.width, t.height)
        GL.glClearColor(0, 0, 0, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        self._sky_pass(scene)
        env = scene.environment
        cam = scene.camera
        p = self.scene_prog
        p.use()
        self._set_env_uniforms(p, scene)
        lin = mu.srgb_to_linear
        p.set_mat4("u_view", cam.view_matrix())
        p.set_mat4("u_proj", cam.projection_matrix())
        p.set_vec3("u_camPos", cam.position)
        p.set_vec3("u_ambientSky", lin(env.ambient_color) * env.ambient_intensity)
        p.set_vec3("u_ambientGround", lin(env.ground_color) * env.ambient_intensity * 0.6)
        p.set_float("u_fogDensity", env.fog_density)
        p.set_float("u_windowLights", env.window_lights)
        p.set_vec3("u_roofColor", lin((0.36, 0.35, 0.34)))
        p.set_mat4("u_lightVP", light_vp)
        p.set_int("u_shadows", 1 if env.shadows else 0)
        p.set_float("u_shadowTexel", 1.0 / t.shadow_size)
        p.set_float("u_shadowWorldTexel", texel)
        lights = self._point_lights(scene, draws)
        p.set_int("u_numLights", len(lights))
        if lights:
            p.set_vec3_array("u_lightPos", np.asarray(lights))
            p.set_vec3_array("u_lightColor", np.tile(np.array([1.0, 0.78, 0.5]) * 5.0, (len(lights), 1)))
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, t.shadow_tex)
        p.set_int("u_shadowMap", 1)
        p.set_int("u_tex", 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDisable(GL.GL_CULL_FACE)
        for d in draws:
            if not _sphere_visible(planes, d.center, d.radius):
                continue
            p.set_mat4("u_model", d.model)
            p.set_mat3("u_normalMat", d.normal_mat)
            p.set_float("u_objectSeed", float(d.obj.uid % 997))
            GL.glBindVertexArray(d.gpu.vao)
            for part in d.parts:
                p.set_vec3("u_kd", part.kd)
                p.set_vec3("u_ks", part.ks)
                p.set_vec3("u_ke", part.ke)
                p.set_float("u_ns", part.ns)
                p.set_float("u_reflectivity", part.reflectivity)
                p.set_int("u_hasTex", 1 if part.texture else 0)
                if part.texture:
                    GL.glBindTexture(GL.GL_TEXTURE_2D, part.texture)
                p.set_int("u_useVColor", 1 if part.use_vcolor else 0)
                p.set_int("u_uvMode", part.uv_mode)
                p.set_vec2("u_uvScale", part.uv_scale)
                p.set_vec2("u_uvOffset", part.uv_offset)
                p.set_int("u_facade", 1 if part.facade else 0)
                p.set_int("u_facadeMode", part.facade_mode)
                p.set_vec2("u_facadeCells", part.facade_cells)
                d.gpu.draw_range(part.start, part.count)
        # resolve MSAA -> single-sample colour texture
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, t.msaa_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, t.color_fbo)
        GL.glBlitFramebuffer(0, 0, t.width, t.height, 0, 0, t.width, t.height, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)

    def _label_pass(self, scene: Scene, draws, planes):
        t = self.targets
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, t.label_fbo)
        GL.glViewport(0, 0, t.width, t.height)
        GL.glClearBufferuiv(GL.GL_COLOR, 0, np.zeros(4, np.uint32))
        GL.glClearBufferfv(GL.GL_COLOR, 1, np.zeros(4, np.float32))
        GL.glClearBufferfv(GL.GL_DEPTH, 0, np.ones(1, np.float32))
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        p = self.label_prog
        p.use()
        p.set_mat4("u_view", scene.camera.view_matrix())
        p.set_mat4("u_proj", scene.camera.projection_matrix())
        for d in draws:
            if not _sphere_visible(planes, d.center, d.radius):
                continue
            p.set_mat4("u_model", d.model)
            GL.glBindVertexArray(d.gpu.vao)
            for part in d.parts:
                p.set_uint("u_labelId", part.label_id)
                d.gpu.draw_range(part.start, part.count)

    def _amodal_pass(self, draws, planes) -> tuple[dict, set]:
        """Un-occluded pixel area of every thing instance via GL_SAMPLES_PASSED queries."""
        things = [d for d in draws if d.is_thing and _sphere_visible(planes, d.center, d.radius)]
        if not things:
            return {}, set()
        t = self.targets
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, t.label_fbo)
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
        p = self.label_prog
        p.use()
        queries = GL.glGenQueries(len(things))
        queries = np.atleast_1d(queries)
        GL.glEnable(GL.GL_STENCIL_TEST)
        for q, d in zip(queries, things):
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT | GL.GL_STENCIL_BUFFER_BIT)
            p.set_mat4("u_model", d.model)
            GL.glBindVertexArray(d.gpu.vao)
            parts = [pt for pt in d.parts if pt.is_thing_part]
            GL.glStencilFunc(GL.GL_ALWAYS, 0, 0xFF)
            GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_KEEP)
            GL.glDepthFunc(GL.GL_LESS)                     # pass 1: nearest depth of the object
            for pt in parts:
                d.gpu.draw_range(pt.start, pt.count)
            GL.glDepthFunc(GL.GL_EQUAL)                    # pass 2: count the front-most fragment of each pixel;
            GL.glDepthMask(GL.GL_FALSE)                    # the stencil lets only the first one through, so
            GL.glStencilFunc(GL.GL_EQUAL, 0, 0xFF)         # duplicated coplanar faces are not counted twice
            GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_INCR)
            GL.glBeginQuery(GL.GL_SAMPLES_PASSED, int(q))
            for pt in parts:
                d.gpu.draw_range(pt.start, pt.count)
            GL.glEndQuery(GL.GL_SAMPLES_PASSED)
            GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_STENCIL_TEST)
        counts = {d.label_id: int(GL.glGetQueryObjectuiv(int(q), GL.GL_QUERY_RESULT)) for q, d in zip(queries, things)}
        GL.glDeleteQueries(len(queries), queries)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
        GL.glDepthFunc(GL.GL_LESS)
        return counts, {d.obj.uid for d in things}

    # ---------------------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------------------
    def render(self, scene: Scene, labels: bool = True, amodal: bool = True, readback: bool = True):
        cam = scene.camera
        if (cam.width, cam.height) != self.size:
            self.resize(cam.width, cam.height)
        draws, table = self.prepare(scene)
        planes = _frustum_planes(cam.projection_matrix() @ cam.view_matrix())
        light_vp, texel = self._light_matrix(scene)
        if scene.environment.shadows:
            self._shadow_pass(draws, light_vp)
        self._beauty_pass(scene, draws, light_vp, texel, planes)
        if labels:
            self._label_pass(scene, draws, planes)
        if not readback:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            return None
        rgb = self.read_rgb()
        ids = self.read_ids() if labels else None
        depth = self.read_depth() if labels else None
        counts, in_frustum = self._amodal_pass(draws, planes) if (labels and amodal) else ({}, set())
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        return FrameResult(rgb, ids, depth, table, counts, in_frustum)

    def read_rgb(self) -> np.ndarray:
        t = self.targets
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, t.color_fbo)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        buf = np.empty((t.height, t.width, 3), np.uint8)
        GL.glReadPixels(0, 0, t.width, t.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, buf)
        return np.ascontiguousarray(buf[::-1])

    def read_ids(self) -> np.ndarray:
        t = self.targets
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, t.label_fbo)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        buf = np.empty((t.height, t.width), np.uint32)
        GL.glReadPixels(0, 0, t.width, t.height, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_INT, buf)
        return np.ascontiguousarray(buf[::-1])

    def read_depth(self) -> np.ndarray:
        t = self.targets
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, t.label_fbo)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
        buf = np.empty((t.height, t.width), np.float32)
        GL.glReadPixels(0, 0, t.width, t.height, GL.GL_RED, GL.GL_FLOAT, buf)
        return np.ascontiguousarray(buf[::-1])

    def pick(self, x: int, y: int) -> tuple[int, float]:
        """Label id and depth under window pixel (x, y from the top-left), from the label buffer."""
        t = self.targets
        gy = t.height - 1 - y
        if not (0 <= x < t.width and 0 <= gy < t.height):
            return 0, 0.0
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, t.label_fbo)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        idb = np.empty((1, 1), np.uint32)
        GL.glReadPixels(x, gy, 1, 1, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_INT, idb)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
        db = np.empty((1, 1), np.float32)
        GL.glReadPixels(x, gy, 1, 1, GL.GL_RED, GL.GL_FLOAT, db)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
        return int(idb[0, 0]), float(db[0, 0])
