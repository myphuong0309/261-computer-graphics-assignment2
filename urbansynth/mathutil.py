"""Small 4x4 transform library (numpy, column-vector convention: p' = M @ p).

All matrices follow the OpenGL convention and are converted to column-major order
(``M.T``) when uploaded with glUniformMatrix4fv.
"""
from __future__ import annotations

import math

import numpy as np


def translate(t) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = t
    return M


def scale(s) -> np.ndarray:
    s = np.broadcast_to(np.asarray(s, float), (3,))
    return np.diag([s[0], s[1], s[2], 1.0])


def rot_x(deg) -> np.ndarray:
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def rot_y(deg) -> np.ndarray:
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def rot_z(deg) -> np.ndarray:
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def perspective(fovy_deg, aspect, near, far) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[f / aspect, 0, 0, 0],
                     [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]])


def orthographic(l, r, b, t, n, f) -> np.ndarray:
    return np.array([[2 / (r - l), 0, 0, -(r + l) / (r - l)],
                     [0, 2 / (t - b), 0, -(t + b) / (t - b)],
                     [0, 0, -2 / (f - n), -(f + n) / (f - n)],
                     [0, 0, 0, 1.0]])


def look_at(eye, target, up=(0, 1, 0)) -> np.ndarray:
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    if abs(np.dot(f, up / np.linalg.norm(up))) > 0.999:
        up = np.array([0, 0, 1.0])
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def normal_matrix(model: np.ndarray) -> np.ndarray:
    return np.linalg.inv(model[:3, :3]).T


def gl(M: np.ndarray) -> np.ndarray:
    """Column-major float32 copy for glUniformMatrix*fv(..., GL_FALSE, ...)."""
    return np.ascontiguousarray(M.T, dtype=np.float32)


def heading_vector(yaw_deg) -> np.ndarray:
    """World-space forward direction of an object with the given yaw (models face -Z)."""
    a = math.radians(yaw_deg)
    return np.array([-math.sin(a), 0.0, -math.cos(a)])


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
