"""GPU resources: meshes (VAO/VBO/EBO), sRGB textures and framebuffer objects."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
from OpenGL import GL
from PIL import Image

from .loaders import MeshData
from .mathutil import srgb_to_linear

FLOAT = 4


class GpuMesh:
    """Interleaved vertex buffer: position(3) normal(3) uv(2) colour(3)  -> 11 floats."""

    def __init__(self, mesh: MeshData):
        colors = srgb_to_linear(mesh.colors) if mesh.has_vertex_colors else mesh.colors
        data = np.hstack([mesh.positions, mesh.normals, mesh.uvs, colors]).astype(np.float32)
        self.vao = GL.glGenVertexArrays(1)
        self.vbo, self.ebo = GL.glGenBuffers(2)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, mesh.indices.nbytes, mesh.indices, GL.GL_STATIC_DRAW)
        stride = 11 * FLOAT
        for loc, size, off in ((0, 3, 0), (1, 3, 3), (2, 2, 6), (3, 3, 8)):
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(off * FLOAT))
        GL.glBindVertexArray(0)
        self.submeshes = mesh.submeshes
        self.has_vertex_colors = mesh.has_vertex_colors

    def draw_range(self, start: int, count: int):
        GL.glDrawElements(GL.GL_TRIANGLES, count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(start * 4))


class TextureCache:
    def __init__(self, anisotropy: float = 8.0):
        self._tex: dict = {}
        self.anisotropy = anisotropy

    def get(self, path: str | Path) -> int:
        key = str(path)
        if key not in self._tex:
            self._tex[key] = self._load(Path(path))
        return self._tex[key]

    def _load(self, path: Path) -> int:
        img = Image.open(path).convert("RGBA")
        data = np.flipud(np.asarray(img, np.uint8)).copy()      # OBJ/GL: v = 0 is the bottom row
        tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_SRGB8_ALPHA8, img.width, img.height, 0, GL.GL_RGBA,
                        GL.GL_UNSIGNED_BYTE, data)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        try:  # GL_EXT_texture_filter_anisotropic (core in 4.6, available on all desktop GPUs)
            GL.glTexParameterf(GL.GL_TEXTURE_2D, 0x84FE, self.anisotropy)
        except Exception:
            pass
        return tex


def _check_fbo(name):
    status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
    if status != GL.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError(f"Framebuffer '{name}' incomplete: 0x{status:x}")


def _tex2d(internal, w, h, fmt, typ, filt=GL.GL_NEAREST):
    t = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, t)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal, w, h, 0, fmt, typ, None)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
    return t


class RenderTargets:
    """All off-screen framebuffers used by the renderer.

    color_msaa : RGBA8 + DEPTH32F, N samples      (beauty pass, anti-aliased)
    color      : RGBA8 texture                    (MSAA resolve target -> RGB image)
    label      : R32UI ids + R32F linear depth + DEPTH32F/STENCIL8, single sample (exact labels)
    shadow     : DEPTH24 texture with hardware depth comparison (shadow map)
    """

    def __init__(self, width: int, height: int, samples: int = 4, shadow_size: int = 4096):
        self.width, self.height, self.samples, self.shadow_size = width, height, samples, shadow_size
        self._create()

    def _create(self):
        w, h, s = self.width, self.height, self.samples
        # MSAA beauty
        self.msaa_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.msaa_fbo)
        self.msaa_color, self.msaa_depth = GL.glGenRenderbuffers(2)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.msaa_color)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, s, GL.GL_RGBA8, w, h)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self.msaa_color)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.msaa_depth)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, s, GL.GL_DEPTH_COMPONENT32F, w, h)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.msaa_depth)
        _check_fbo("msaa")
        # resolve target
        self.color_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.color_fbo)
        self.color_tex = _tex2d(GL.GL_RGBA8, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, GL.GL_LINEAR)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color_tex, 0)
        _check_fbo("color")
        # labels (MRT)
        self.label_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.label_fbo)
        self.id_tex = _tex2d(GL.GL_R32UI, w, h, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_INT)
        self.depth_tex = _tex2d(GL.GL_R32F, w, h, GL.GL_RED, GL.GL_FLOAT)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.id_tex, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, self.depth_tex, 0)
        self.label_zbuf = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.label_zbuf)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH32F_STENCIL8, w, h)     # stencil: amodal pass
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, self.label_zbuf)
        GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
        _check_fbo("label")
        # shadow map
        self.shadow_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.shadow_fbo)
        self.shadow_tex = _tex2d(GL.GL_DEPTH_COMPONENT24, self.shadow_size, self.shadow_size, GL.GL_DEPTH_COMPONENT,
                                 GL.GL_FLOAT, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_COMPARE_MODE, GL.GL_COMPARE_REF_TO_TEXTURE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_COMPARE_FUNC, GL.GL_LEQUAL)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.shadow_tex, 0)
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)
        _check_fbo("shadow")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def release(self):
        GL.glDeleteFramebuffers(4, [self.msaa_fbo, self.color_fbo, self.label_fbo, self.shadow_fbo])
        GL.glDeleteRenderbuffers(3, [self.msaa_color, self.msaa_depth, self.label_zbuf])
        GL.glDeleteTextures(4, [self.color_tex, self.id_tex, self.depth_tex, self.shadow_tex])

    def resize(self, width, height):
        if (width, height) == (self.width, self.height):
            return
        self.release()
        self.width, self.height = width, height
        self._create()
