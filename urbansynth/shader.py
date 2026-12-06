"""GLSL program helper: compile/link with readable errors, ``#include "file"`` support and
cached uniform locations."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from OpenGL import GL

SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$', re.M)


def _preprocess(src: str, depth=0) -> str:
    if depth > 4:
        raise RuntimeError("#include nesting too deep")
    return _INCLUDE.sub(lambda m: _preprocess((SHADER_DIR / m.group(1)).read_text(), depth + 1), src)


def _compile(src: str, kind, name: str):
    sh = GL.glCreateShader(kind)
    GL.glShaderSource(sh, src)
    GL.glCompileShader(sh)
    if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(sh).decode(errors="replace")
        numbered = "\n".join(f"{i + 1:4d}: {l}" for i, l in enumerate(src.splitlines()))
        raise RuntimeError(f"Shader compile error in {name}:\n{log}\n{numbered}")
    return sh


class ShaderProgram:
    def __init__(self, vert: str, frag: str):
        self.name = f"{vert}+{frag}"
        vs = _compile(_preprocess((SHADER_DIR / vert).read_text()), GL.GL_VERTEX_SHADER, vert)
        fs = _compile(_preprocess((SHADER_DIR / frag).read_text()), GL.GL_FRAGMENT_SHADER, frag)
        self.id = GL.glCreateProgram()
        GL.glAttachShader(self.id, vs)
        GL.glAttachShader(self.id, fs)
        GL.glLinkProgram(self.id)
        if not GL.glGetProgramiv(self.id, GL.GL_LINK_STATUS):
            raise RuntimeError(f"Link error in {self.name}:\n{GL.glGetProgramInfoLog(self.id).decode(errors='replace')}")
        GL.glDeleteShader(vs)
        GL.glDeleteShader(fs)
        self._loc: dict = {}

    def use(self):
        GL.glUseProgram(self.id)

    def loc(self, name: str) -> int:
        l = self._loc.get(name)
        if l is None:
            l = GL.glGetUniformLocation(self.id, name)
            self._loc[name] = l
        return l

    # typed setters (silently ignore uniforms optimised away by the driver)
    def set_mat4(self, name, M: np.ndarray):
        l = self.loc(name)
        if l >= 0:
            GL.glUniformMatrix4fv(l, 1, GL.GL_FALSE, np.ascontiguousarray(M.T, dtype=np.float32))

    def set_mat3(self, name, M: np.ndarray):
        l = self.loc(name)
        if l >= 0:
            GL.glUniformMatrix3fv(l, 1, GL.GL_FALSE, np.ascontiguousarray(M.T, dtype=np.float32))

    def set_vec3(self, name, v):
        l = self.loc(name)
        if l >= 0:
            GL.glUniform3f(l, float(v[0]), float(v[1]), float(v[2]))

    def set_vec2(self, name, v):
        l = self.loc(name)
        if l >= 0:
            GL.glUniform2f(l, float(v[0]), float(v[1]))

    def set_vec3_array(self, name, arr):
        l = self.loc(name)
        if l >= 0 and len(arr):
            GL.glUniform3fv(l, len(arr), np.ascontiguousarray(arr, dtype=np.float32))

    def set_float(self, name, v):
        l = self.loc(name)
        if l >= 0:
            GL.glUniform1f(l, float(v))

    def set_int(self, name, v):
        l = self.loc(name)
        if l >= 0:
            GL.glUniform1i(l, int(v))

    def set_uint(self, name, v):
        l = self.loc(name)
        if l >= 0:
            GL.glUniform1ui(l, int(v))
