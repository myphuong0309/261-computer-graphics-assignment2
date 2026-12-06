"""Mesh file loaders: Wavefront OBJ (+MTL) and Stanford PLY (ASCII / binary).

Both loaders return a :class:`MeshData` - flat numpy arrays ready for a VBO plus a
list of :class:`SubMesh` ranges (one per material) so each part can be drawn with
its own material and, if needed, its own label id.

The OBJ reader is written for files found "in the wild" (Free3D, CGTrader, Blender /
3ds Max / Maya exports), not only for our own assets:

  OBJ  v (3, 4 or 6 values: x y z [w] | x y z r g b), vt (2 or 3), vn, f with any of the
       index forms v, v/vt, v//vn, v/vt/vn, negative (relative) indices, mixed forms in one
       file, triangles, quads and n-gons (quads: fan; n > 4: ear clipping on the polygon's
       best-fit plane), o / g names (kept for object filtering), usemtl, several mtllib
       statements, names with spaces, CRLF line ends.  l / p / s / vp records and faces
       with < 3 corners are skipped and counted; out-of-range indices drop the triangle.
  MTL  newmtl, Kd, Ks, Ke, Ns, d / Tr, map_Kd with options (-s, -o, -bm, ...) and file
       names containing spaces, back-slashes or the author's absolute path (the texture is
       then searched for by name, case-insensitively, below the model's folder).
  PLY  ascii, binary_little_endian, binary_big_endian; any element / property order;
       vertex x y z [nx ny nz] [red green blue [alpha]] [u v | s t | texture_u texture_v],
       extra properties ignored; faces as lists of any length.

Parsing is vectorised with numpy (one Python pass over the lines, then bulk conversion).
The raw parse of an OBJ is cached as an uncompressed .npz in ``assets/.cache`` keyed by
the file's path, size, modification time and the parser version, so a 1.4M-triangle car
is read from text once and afterwards loads in a fraction of a second.
"""
from __future__ import annotations

import fnmatch
from glob import escape as glob_escape
import hashlib
import json
import os
import re
import struct
import time
import warnings
from array import array
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

PARSER_VERSION = 7
CACHE_DIR = Path(os.environ.get("URBANSYNTH_CACHE", Path(__file__).resolve().parents[1] / "assets" / ".cache"))
ROLES = ("headlight", "taillight", "lamp_light", "glass")     # material roles the renderer reacts to
_RAW_MEMO: dict = {}                                            # in-process memo of parsed OBJ files


@dataclass
class Material:
    name: str
    kd: tuple = (0.8, 0.8, 0.8)      # diffuse colour (sRGB)
    ks: tuple = (0.1, 0.1, 0.1)      # specular colour
    ke: tuple = (0.0, 0.0, 0.0)      # emissive colour
    ns: float = 16.0                 # shininess exponent
    opacity: float = 1.0             # MTL d (or 1 - Tr); < 1 is shaded as glass (the renderer is opaque)
    map_kd: str | None = None        # absolute path of diffuse texture
    role: str = ""                   # "", headlight, taillight, lamp_light, glass (renderer hooks)
    # renderer extensions (set from the asset manifest)
    uv_mode: str = "mesh"            # "mesh", "world" (world-space planar) or "box" (model-space box projection)
    uv_scale: tuple = (1.0, 1.0)
    uv_offset: tuple = (0.0, 0.0)
    facade: bool = False             # building facade: roof colour, lit windows at night
    facade_mode: str = "shop"        # "shop" (procedural: shop front + floors) or "photo" (tiling photograph)
    facade_cells: tuple = (1, 1)     # photo facade: window columns and floors per texture tile

    def __post_init__(self):
        if not self.role and self.name in ROLES:
            self.role = self.name


@dataclass
class SubMesh:
    material: Material
    start: int                       # first index in the index buffer
    count: int                       # number of indices


@dataclass
class MeshData:
    name: str
    positions: np.ndarray            # (N,3) float32
    normals: np.ndarray              # (N,3) float32
    uvs: np.ndarray                  # (N,2) float32
    colors: np.ndarray               # (N,3) float32, sRGB in [0,1]
    indices: np.ndarray              # (M,) uint32
    submeshes: list = field(default_factory=list)
    has_vertex_colors: bool = False
    stats: dict = field(default_factory=dict)   # file statistics (what the loader met and did)

    @cached_property
    def bounds(self):
        """(min, max) corners, computed once (positions are never modified after loading)."""
        return self.positions.min(0), self.positions.max(0)

    @property
    def triangle_count(self):
        return len(self.indices) // 3


def compute_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (flat shading when vertices are not shared)."""
    tri = indices.reshape(-1, 3).astype(np.int64)
    P = positions.astype(np.float64)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    vn = np.zeros((len(P), 3))
    for k in range(3):
        for c in range(3):
            vn[:, c] += np.bincount(tri[:, k], weights=fn[:, c], minlength=len(P))
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    out = np.where(ln > 1e-20, vn / np.maximum(ln, 1e-30), np.array([0.0, 1.0, 0.0]))
    return out.astype(np.float32)


# ------------------------------------------------------------------------------------------
# MTL
# ------------------------------------------------------------------------------------------
_MAP_OPTS = {"-blendu": 1, "-blendv": 1, "-bm": 1, "-boost": 1, "-cc": 1, "-clamp": 1, "-imfchan": 1,
             "-mm": 2, "-o": 3, "-s": 3, "-t": 3, "-texres": 1, "-type": 1}


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


_WORD_OPTS = {"-imfchan", "-type", "-clamp", "-blendu", "-blendv", "-cc"}   # take one word, not a number


def _map_file(rest: str) -> str:
    """Strip the options of a map_* statement and return the file name, which may contain
    (repeated) spaces: the name is the rest of the original line after the last option."""
    toks = list(re.finditer(r"\S+", rest))
    i = 0
    while i < len(toks) and toks[i].group().lower() in _MAP_OPTS:
        opt = toks[i].group().lower()
        n, i = _MAP_OPTS[opt], i + 1
        if opt in _WORD_OPTS:
            i += 1
            continue
        k = 0
        while k < n and i < len(toks) and _is_number(toks[i].group()):
            i, k = i + 1, k + 1
    return rest[toks[i].start():].strip() if i < len(toks) else ""


def resolve_texture(name: str, base: Path) -> str | None:
    """Find a texture referenced by an MTL file.  Tries the path as written (with '\\' turned
    into '/'), then the bare file name next to the MTL, then a case-insensitive search by
    file name below the model folder (exporters often keep the author's absolute path)."""
    name = name.strip().strip('"').replace("\\", "/")
    if not name:
        return None
    for c in (base / name, base / Path(name).name):
        if c.is_file():
            return str(c.resolve())
    target = Path(name).name.lower()
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name.lower() == target:
            return str(p.resolve())
    return None


def _rgb(vals: list) -> tuple | None:
    if not vals or vals[0].lower() in ("spectral", "xyz"):
        return None
    v = [float(x) for x in vals[:3]]
    return tuple(v * 3)[:3] if len(v) == 1 else tuple(v)


def load_mtl(path: Path, warn: list | None = None) -> dict:
    materials, cur, seen_d = {}, None, False
    base = path.parent
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key, vals = parts[0].lower(), parts[1:]
        if key == "newmtl":
            cur, seen_d = Material(line[len(parts[0]):].strip()), False
            materials[cur.name] = cur
            continue
        if cur is None:
            continue
        try:
            if key in ("kd", "ks", "ke"):
                c = _rgb(vals)
                if c is not None:
                    setattr(cur, key, c)
            elif key == "ns":
                cur.ns = float(vals[0])
            elif key == "d":
                cur.opacity, seen_d = float(vals[-1]), True
            elif key == "tr" and not seen_d:
                cur.opacity = 1.0 - float(vals[0])
            elif key == "map_kd":
                fname = _map_file(line[len(parts[0]):])
                cur.map_kd = resolve_texture(fname, base)
                if cur.map_kd is None and warn is not None:
                    warn.append(f"texture '{fname}' of material '{cur.name}' not found")
        except (ValueError, IndexError):
            if warn is not None:
                warn.append(f"malformed MTL statement skipped: '{line[:60]}'")
    return materials


# ------------------------------------------------------------------------------------------
# OBJ: raw parse (cached) -> selection -> de-indexed MeshData
# ------------------------------------------------------------------------------------------
@dataclass
class ObjFile:
    """Raw (un-indexed) content of an OBJ file after triangulation."""
    path: Path
    v: np.ndarray                    # (V,3) float32 positions
    vc: np.ndarray                   # (V,3) float32 vertex colours (empty if none)
    vt: np.ndarray                   # (T,2) float32
    vn: np.ndarray                   # (N,3) float32
    tri: np.ndarray                  # (F,3,3) int32 corner (v, vt, vn) indices, -1 = absent
    tri_mat: np.ndarray              # (F,) int32 index into mat_names
    tri_obj: np.ndarray              # (F,) int32 index into obj_names
    mat_names: list
    obj_names: list
    mtllibs: list
    stats: dict


def _num(tok: bytes) -> float:
    try:
        v = float(tok)
        return v if np.isfinite(v) else 0.0
    except ValueError:                                       # e.g. 3ds Max '-1.#IND', 'nan(ind)'
        return 0.0


def _floats(lines: list, dim: int, alt: tuple = ()) -> tuple[np.ndarray, int]:
    """Bulk-convert 'x y z ...' byte strings.  Returns (array (n, dim), values per line).
    The bulk path is taken only when every line has the same number of values; ragged
    blocks and unparseable tokens are converted line by line (bad values become 0)."""
    if not lines:
        return np.zeros((0, dim), np.float32), dim
    n = len(lines)
    counts = np.fromiter((len(l.split()) for l in lines), np.int64, n)
    per = int(counts[0])
    if (counts == per).all() and per in (dim,) + tuple(alt):
        try:
            a = np.array(b" ".join(lines).split(), dtype=np.float64).reshape(n, per)
            if np.isfinite(a).all():
                return a[:, :dim].astype(np.float32), per
        except ValueError:
            pass
    out = np.zeros((n, dim), np.float32)                     # ragged or dirty: line by line
    for i, ln in enumerate(lines):
        vals = ln.split()[:dim]
        out[i, :len(vals)] = [_num(x) for x in vals]
    return out, dim


def _earclip(poly2d: np.ndarray) -> list | None:
    """Ear clipping of a simple polygon given in 2D. Returns local index triples or None."""
    n = len(poly2d)
    area = 0.5 * np.sum(poly2d[:, 0] * np.roll(poly2d[:, 1], -1) - np.roll(poly2d[:, 0], -1) * poly2d[:, 1])
    if abs(area) < 1e-14:
        return None
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    P = poly2d

    def cross(o, a, b):
        return (P[a, 0] - P[o, 0]) * (P[b, 1] - P[o, 1]) - (P[a, 1] - P[o, 1]) * (P[b, 0] - P[o, 0])

    ext = float(np.ptp(P, axis=0).max()) or 1.0
    eps = 1e-12 * ext * ext                                 # area tolerance relative to the polygon size
    same = lambda i, j: abs(P[i, 0] - P[j, 0]) <= 1e-9 * ext and abs(P[i, 1] - P[j, 1]) <= 1e-9 * ext
    tris, guard = [], 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        for k in range(m):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % m]
            cr = cross(a, b, c)
            if abs(cr) <= eps:                              # collinear vertex, zero-width spike or duplicate:
                idx.pop(k)                                  # remove it without emitting a triangle
                break
            if cr < 0:                                      # reflex vertex
                continue
            ok = True
            for j in idx:
                if j in (a, b, c) or same(j, a) or same(j, b) or same(j, c):
                    continue
                if cross(a, b, j) > eps and cross(b, c, j) > eps and cross(c, a, j) > eps:
                    ok = False
                    break
            if ok:
                tris.append((a, b, c))
                idx.pop(k)
                break
        else:
            return None
    if len(idx) == 3 and abs(cross(*idx)) > eps:
        tris.append(tuple(idx))
    covered = sum(0.5 * abs(cross(a, b, c)) for a, b, c in tris)
    return tris if tris and abs(covered - abs(area)) <= 1e-6 * abs(area) + eps else None


def _triangulate_ngon(pos: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Triangulate one polygon (k > 4) on its Newell plane by ear clipping.  If that fails
    (self-intersecting outline), fall back to a fan without the triangles that are
    degenerate or wound against the polygon normal (they would cover area outside it)."""
    k = len(corners)
    fan = np.stack([np.zeros(k - 2, int), np.arange(1, k - 1), np.arange(2, k)], 1)
    vi = corners[:, 0] if corners.ndim == 2 else corners
    if vi.min() < 0 or vi.max() >= len(pos):
        return fan
    P = pos[vi].astype(np.float64)
    nrm = np.sum(np.cross(P, np.roll(P, -1, axis=0)), axis=0)          # Newell normal
    if np.linalg.norm(nrm) < 1e-20:
        return fan[:0]
    nrm /= np.linalg.norm(nrm)
    u = np.cross(nrm, [1.0, 0, 0] if abs(nrm[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(nrm, u)
    tris = _earclip(np.stack([P @ u, P @ w], 1))
    if tris:
        return np.asarray(tris, int)
    fn = np.cross(P[fan[:, 1]] - P[fan[:, 0]], P[fan[:, 2]] - P[fan[:, 0]]) @ nrm
    return fan[fn > 1e-12 * float(np.ptp(P, axis=0).max()) ** 2]


def _quad_split(pos: np.ndarray, q: np.ndarray) -> np.ndarray:
    """For quads (Q,4) of position indices: True where the 0-2 diagonal would leave the quad
    (concave at corner 1 or 3), so the quad must be split along 1-3 instead."""
    P = pos[np.clip(q, 0, len(pos) - 1)].astype(np.float64)
    nrm = sum(np.cross(P[:, i], P[:, (i + 1) % 4]) for i in range(4))        # Newell normal per quad
    t1 = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), nrm)
    t2 = np.einsum("ij,ij->i", np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]), nrm)
    return (t1 <= 0) | (t2 <= 0)


def _parse_obj_text(path: Path) -> ObjFile:
    t0 = time.perf_counter()
    data = path.read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):                       # UTF-8 byte-order mark
        data = data[3:]
    if b"\\\n" in data or b"\\\r\n" in data:              # '\' line continuations
        data = data.replace(b"\\\r\n", b" ").replace(b"\\\n", b" ")
    lines = data.splitlines()
    del data
    v_l, vt_l, vn_l = [], [], []
    toks = {1: [], 2: [], 3: []}                    # corner tokens by index form: v | v/vt | v/vt/vn, v//vn
    fk = {f: array("i") for f in toks}              # corners per face
    fm = {f: array("i") for f in toks}              # material id per face
    fo = {f: array("i") for f in toks}              # object id per face
    fb = {f: array("i") for f in toks}              # (nv, nvt, nvn) at the face (negative indices)
    mat_ids, obj_ids, mtllibs = {"": 0}, {"": 0}, []
    cur_mat = cur_obj = 0
    cur_o, cur_g = "", ""
    st = {"lines": 0, "points": 0, "degenerate_faces": 0, "negative_index_faces": 0, "smoothing": 0,
          "forms": set()}

    def obj_id():
        name = cur_o + ("/" + cur_g if cur_o and cur_g else cur_g)
        return obj_ids.setdefault(name, len(obj_ids))

    for ln in lines:
        if not ln:
            continue
        c0 = ln[0]
        if c0 == 32 or c0 == 9:
            ln = ln.lstrip()
            if not ln:
                continue
            c0 = ln[0]
        if c0 != 35 and b"#" in ln and c0 in (118, 102):            # inline comment after v / f data
            ln = ln.split(b"#", 1)[0].rstrip()
            if len(ln) < 2:
                continue
        if c0 == 118:                                               # 'v'
            c1 = ln[1:2]
            if c1 == b" " or c1 == b"\t":
                v_l.append(ln[2:])
            elif c1 == b"t":
                vt_l.append(ln[3:])
            elif c1 == b"n":
                vn_l.append(ln[3:])
        elif c0 == 102:                                             # 'f'
            parts = ln.split()
            if parts[0] != b"f":
                continue
            k = len(parts) - 1
            if k < 3:
                st["degenerate_faces"] += 1
                continue
            s = parts[1].count(b"/")
            form = 1 if s == 0 else (2 if s == 1 else 3)
            st["forms"].add({1: "v", 2: "v/vt", 3: "v//vn" if b"//" in parts[1] else "v/vt/vn"}[form])
            toks[form].extend(parts[1:])
            fk[form].append(k)
            fm[form].append(cur_mat)
            fo[form].append(cur_obj)
            fb[form].extend((len(v_l), len(vt_l), len(vn_l)))
            if b"-" in ln:
                st["negative_index_faces"] += 1
        elif ln.startswith(b"usemtl"):
            cur_mat = mat_ids.setdefault(ln[6:].strip().decode("utf-8", "replace"), len(mat_ids))
        elif ln.startswith(b"mtllib"):
            mtllibs.append(ln[6:].strip().decode("utf-8", "replace"))
        elif c0 == 111 and ln[1:2] in (b" ", b"\t"):                # 'o'
            cur_o, cur_g = ln[2:].strip().decode("utf-8", "replace"), ""
            cur_obj = obj_id()
        elif c0 == 103 and ln[1:2] in (b" ", b"\t"):                # 'g'
            cur_g = ln[2:].strip().decode("utf-8", "replace")
            cur_obj = obj_id()
        elif c0 == 108 and ln[1:2] in (b" ", b"\t"):                # 'l'
            st["lines"] += 1
        elif c0 == 112 and ln[1:2] in (b" ", b"\t"):                # 'p'
            st["points"] += 1
        elif c0 == 115 and ln[1:2] in (b" ", b"\t"):                # 's'
            st["smoothing"] += 1
    del lines

    v6, per = _floats(v_l, 3, (6, 4))
    vc = np.zeros((0, 3), np.float32)
    if per == 6:
        vals = np.array(b" ".join(v_l).split(), dtype=np.float64).reshape(-1, 6)
        v6, vc = vals[:, :3].astype(np.float32), vals[:, 3:6].astype(np.float32)
    vt, _ = _floats(vt_l, 2, (3,))
    vn, _ = _floats(vn_l, 3)
    nV, nT, nN = len(v6), len(vt), len(vn)
    del v_l, vt_l, vn_l

    tris, tmat, tobj = [], [], []
    hist: dict = {}
    n_ngon = 0
    for form in (1, 2, 3):
        if not toks[form]:
            continue
        k = np.frombuffer(fk[form], np.int32).astype(np.int64)
        for kk, cnt in zip(*np.unique(k, return_counts=True)):
            hist[int(kk)] = hist.get(int(kk), 0) + int(cnt)
        s = b" ".join(toks[form])
        if form == 3:
            s = s.replace(b"//", b"/0/")
        n_c = len(toks[form])
        try:
            nums = np.array(s.replace(b"/", b" ").split(), dtype=np.int64)
        except ValueError:                                            # junk token: force the slow path
            nums = np.zeros(0, np.int64)
        if nums.size != n_c * form:                                   # irregular tokens: slow path
            rows = []
            for t in toks[form]:
                p = (t.split(b"/") + [b"", b""])[:3]
                rows.append([int(x) if x.lstrip(b"-").isdigit() else 0 for x in p])
            nums = np.asarray(rows, np.int64)
        else:
            nums = nums.reshape(n_c, form)
        if nums.shape[1] < 3:
            nums = np.hstack([nums, np.zeros((n_c, 3 - nums.shape[1]), np.int64)])
        base = np.repeat(np.frombuffer(fb[form], np.int32).reshape(-1, 3).astype(np.int64), k, axis=0)
        idx = np.where(nums > 0, nums - 1, np.where(nums < 0, base + nums, -1))
        lim = np.array([nV, nT, nN])
        bad_vt_vn = (idx[:, 1:] >= lim[1:]) | (idx[:, 1:] < -1)
        idx[:, 1:][bad_vt_vn] = -1
        idx = idx.astype(np.int32)
        mats = np.frombuffer(fm[form], np.int32)
        objs = np.frombuffer(fo[form], np.int32)
        off = np.cumsum(k) - k
        small = k <= 4                                                 # triangles + quads: vectorised fan
        ks, offs = k[small], off[small]
        nt = ks - 2
        f_of_t = np.repeat(np.arange(len(ks)), nt)
        j = np.arange(int(nt.sum())) - np.repeat(np.cumsum(nt) - nt, nt) + 1
        c0 = offs[f_of_t]
        tri_c = np.stack([c0, c0 + j, c0 + j + 1], 1)                 # corner ids (0,1,2), (0,2,3)
        qf = np.flatnonzero(ks == 4)                                   # concave quads: use diagonal 1-3
        if len(qf):
            qo = offs[qf]
            flip = _quad_split(v6, idx[np.stack([qo, qo + 1, qo + 2, qo + 3], 1), 0])
            st["quads_split_1_3"] = st.get("quads_split_1_3", 0) + int(flip.sum())
            first_t = np.searchsorted(f_of_t, qf[flip])               # first of the two triangles of each quad
            qo = qo[flip]
            tri_c[first_t] = np.stack([qo + 1, qo + 2, qo + 3], 1)
            tri_c[first_t + 1] = np.stack([qo + 1, qo + 3, qo], 1)
        tris.append(np.stack([idx[tri_c[:, 0]], idx[tri_c[:, 1]], idx[tri_c[:, 2]]], 1))
        fsel = np.nonzero(small)[0][f_of_t]
        tmat.append(mats[fsel])
        tobj.append(objs[fsel])
        for f in np.nonzero(~small)[0]:                                # n-gons: ear clipping
            corners = idx[off[f]:off[f] + k[f]]
            loc = _triangulate_ngon(v6, corners)
            tris.append(corners[loc])
            tmat.append(np.full(len(loc), mats[f], np.int32))
            tobj.append(np.full(len(loc), objs[f], np.int32))
            n_ngon += 1
    if tris:
        tri = np.concatenate(tris).astype(np.int32)
        tri_mat = np.concatenate(tmat).astype(np.int32)
        tri_obj = np.concatenate(tobj).astype(np.int32)
    else:
        tri = np.zeros((0, 3, 3), np.int32)
        tri_mat = tri_obj = np.zeros(0, np.int32)
    vi = tri[:, :, 0]
    ok = np.all((vi >= 0) & (vi < nV), axis=1)
    st["invalid_triangles"] = int((~ok).sum())
    tri, tri_mat, tri_obj = tri[ok], tri_mat[ok], tri_obj[ok]

    st["forms"] = sorted(st["forms"])
    st.update(vertices=nV, uvs=nT, normals=nN, faces=int(sum(hist.values())),
              polygon_sizes={str(k): v for k, v in sorted(hist.items())}, ngons_ear_clipped=n_ngon,
              triangles=int(len(tri)), vertex_colors=bool(len(vc)), parse_seconds=round(time.perf_counter() - t0, 3))
    mat_names = [n for n, _ in sorted(mat_ids.items(), key=lambda x: x[1])]
    obj_names = [n for n, _ in sorted(obj_ids.items(), key=lambda x: x[1])]
    return ObjFile(path, v6, vc, vt, vn, tri, tri_mat, tri_obj, mat_names, obj_names, mtllibs, st)


def _cache_path(path: Path, st) -> Path:
    where = hashlib.sha1(str(path).encode()).hexdigest()[:8]
    h = hashlib.sha1(f"{path}|{st.st_size}|{st.st_mtime_ns}|{PARSER_VERSION}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"{path.stem[:48]}-{where}-{h}.npz"


def parse_obj(path: str | os.PathLike, use_cache: bool = True) -> ObjFile:
    """Raw parse of an OBJ file, memoised in-process and cached on disk."""
    path = Path(path).resolve()
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _RAW_MEMO:
        return _RAW_MEMO[key]
    cache = _cache_path(path, st)
    raw = None
    if use_cache and cache.is_file():
        try:
            t0 = time.perf_counter()
            with np.load(cache, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                raw = ObjFile(path, z["v"], z["vc"], z["vt"], z["vn"], z["tri"], z["tri_mat"], z["tri_obj"],
                              meta["mat_names"], meta["obj_names"], meta["mtllibs"], meta["stats"])
            raw.stats["cache_load_seconds"] = round(time.perf_counter() - t0, 3)
            raw.stats["from_cache"] = True
        except Exception:                                        # corrupt / old cache: re-parse
            raw = None
    if raw is None:
        raw = _parse_obj_text(path)
        raw.stats["from_cache"] = False
        if use_cache:
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(cache.stem + ".tmp.npz")
                meta = json.dumps({"mat_names": raw.mat_names, "obj_names": raw.obj_names,
                                   "mtllibs": raw.mtllibs, "stats": raw.stats})
                np.savez(tmp, v=raw.v, vc=raw.vc, vt=raw.vt, vn=raw.vn, tri=raw.tri, tri_mat=raw.tri_mat,
                         tri_obj=raw.tri_obj, meta=np.array(meta))
                os.replace(tmp, cache)
                prefix = cache.name.rsplit("-", 1)[0]               # same file, older contents/parser
                for stale in CACHE_DIR.glob(f"{glob_escape(prefix)}-*.npz"):
                    if stale != cache:
                        stale.unlink(missing_ok=True)
            except OSError:
                pass
    _RAW_MEMO[key] = raw
    return raw


def _match(name: str, patterns) -> bool:
    n = name.lower()
    return any(fnmatch.fnmatchcase(n, p.lower()) for p in patterns)


def select_triangles(raw: ObjFile, select: dict | None) -> np.ndarray:
    """Boolean mask over raw.tri.  ``select`` keys (all optional):
       include_objects / exclude_objects / include_materials / exclude_materials : glob patterns
       region : {"min": [x,y,z], "max": [x,y,z]} box on triangle centroids (source units),
                used to cut one model out of a file that contains several."""
    mask = np.ones(len(raw.tri), bool)
    if not select:
        return mask
    for key, names, ids, keep in (("include_objects", raw.obj_names, raw.tri_obj, True),
                                  ("exclude_objects", raw.obj_names, raw.tri_obj, False),
                                  ("include_materials", raw.mat_names, raw.tri_mat, True),
                                  ("exclude_materials", raw.mat_names, raw.tri_mat, False)):
        pats = select.get(key)
        if not pats:
            continue
        hit = np.array([_match(n, pats) for n in names], bool)
        mask &= hit[ids] if keep else ~hit[ids]
    reg = select.get("region")
    if reg:
        c = raw.v[raw.tri[:, :, 0]].mean(1)
        lo = np.asarray(reg.get("min", [-np.inf] * 3), float)
        hi = np.asarray(reg.get("max", [np.inf] * 3), float)
        mask &= np.all((c >= lo) & (c <= hi), axis=1)
    return mask


def load_obj(path: str | os.PathLike, select: dict | None = None, assign: dict | None = None) -> MeshData:
    """``assign`` = {object glob: material name} re-materialises parts of a file whose author used one
    material for everything (e.g. tyres and frame of a bicycle), so they can be coloured apart."""
    path = Path(path).resolve()
    raw = parse_obj(path)
    warn: list = []
    materials: dict = {}
    libs = []
    for lib in raw.mtllibs:      # 'mtllib a.mtl b.mtl' lists several files, but names may contain spaces
        whole = lib.replace("\\", "/")
        parts = whole.split()
        if len(parts) > 1 and not (path.parent / whole).is_file() and any((path.parent / q).is_file() for q in parts):
            libs.extend(parts)                              # several libraries: load those that exist
        else:
            libs.append(whole)
    for lib in dict.fromkeys(libs):
        mtl = path.parent / lib
        if not mtl.is_file():
            alt = [p for p in path.parent.glob("*") if p.name.lower() == Path(lib).name.lower()]
            mtl = alt[0] if alt else mtl
        if mtl.is_file():
            materials.update(load_mtl(mtl, warn))
        else:
            warn.append(f"material library '{lib}' not found (default materials used)")

    mask = select_triangles(raw, select)
    tri, tmat = raw.tri[mask], raw.tri_mat[mask].copy()
    mat_names = list(raw.mat_names)
    for pat, new in (assign or {}).items():
        hit = np.array([_match(n, [pat]) for n in raw.obj_names], bool)[raw.tri_obj[mask]]
        if new not in mat_names:
            mat_names.append(new)
        tmat[hit] = mat_names.index(new)
    if not len(tri):
        raise ValueError(f"{path.name}: selection {select} left no triangles")
    order = np.argsort(tmat, kind="stable")                       # group triangles by material
    tri, tmat = tri[order], tmat[order]
    c = tri.reshape(-1, 3).astype(np.int64)
    nT, nN = len(raw.vt) + 1, len(raw.vn) + 1
    key = (c[:, 0] * nT + (c[:, 1] + 1)) * nN + (c[:, 2] + 1)       # one GPU vertex per (v, vt, vn)
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    u = c[first]
    P = raw.v[u[:, 0]]
    T = np.zeros((len(u), 2), np.float32)
    has_t = u[:, 1] >= 0
    T[has_t] = raw.vt[u[has_t, 1]]
    N = np.zeros((len(u), 3), np.float32)
    has_n = u[:, 2] >= 0
    N[has_n] = raw.vn[u[has_n, 2]]
    I = inv.reshape(-1).astype(np.uint32)
    ln = np.linalg.norm(N, axis=1)
    bad = ~np.isfinite(ln) | (ln < 1e-6)
    if bad.any():                                                 # missing or zero normals: compute
        N[bad] = compute_normals(P, I)[bad]
    N[~bad] /= ln[~bad, None]
    N[~np.isfinite(N)] = 0.0
    C = raw.vc[u[:, 0]] if len(raw.vc) else np.ones_like(P)

    subs = []
    bounds = np.flatnonzero(np.diff(tmat)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(tmat)]])
    for s, e in zip(starts, ends):
        name = mat_names[tmat[s]]
        mat = materials.get(name)
        if mat is None:
            mat = Material(name or "default")
            if name and materials and name not in (assign or {}).values():
                warn.append(f"material '{name}' not defined in the MTL")
        subs.append(SubMesh(mat, int(s) * 3, int(e - s) * 3))
    stats = dict(raw.stats, file=path.name, file_bytes=path.stat().st_size, objects=len(raw.obj_names) - 1,
                 materials=len(raw.mat_names) - 1, selected_triangles=int(len(tri)),
                 gpu_vertices=int(len(u)), normals_computed=int(bad.sum()), warnings=sorted(set(warn)))
    if os.environ.get("URBANSYNTH_VERBOSE"):
        for w in sorted(set(warn)):
            warnings.warn(f"{path.name}: {w}", stacklevel=2)
    return MeshData(path.stem, P.astype(np.float32), N.astype(np.float32), T, C.astype(np.float32), I, subs,
                    bool(len(raw.vc)), stats)


# ------------------------------------------------------------------------------------------
# PLY
# ------------------------------------------------------------------------------------------
_PLY_TYPES = {"char": "b", "int8": "b", "uchar": "B", "uint8": "B", "short": "h", "int16": "h",
              "ushort": "H", "uint16": "H", "int": "i", "int32": "i", "uint": "I", "uint32": "I",
              "float": "f", "float32": "f", "double": "d", "float64": "d"}


def _ply_ascii_element(tokens: list, cur: int, el: dict):
    """Parse one element of an ASCII PLY.  Fixed-size records are converted in bulk; lists
    of constant length (e.g. all-triangle faces) too; anything else row by row."""
    props, cnt = el["props"], el["count"]
    if all(p[1] != "list" for p in props):
        n = len(props)
        arr = np.array(tokens[cur:cur + n * cnt], dtype=np.float64).reshape(cnt, n)
        return {p[0]: arr[:, i] for i, p in enumerate(props)}, cur + n * cnt
    if len(props) == 1 and cnt:
        first = int(tokens[cur])
        width = first + 1
        block = np.array(tokens[cur:cur + width * cnt], dtype=np.float64).reshape(cnt, width) \
            if cur + width * cnt <= len(tokens) else None
        if block is not None and np.all(block[:, 0] == first):
            return {props[0][0]: block[:, 1:].astype(np.int64)}, cur + width * cnt
    rows = {p[0]: [] for p in props}
    for _ in range(cnt):
        for pr in props:
            if pr[1] == "list":
                n = int(tokens[cur])
                rows[pr[0]].append([int(float(x)) for x in tokens[cur + 1:cur + 1 + n]])
                cur += n + 1
            else:
                rows[pr[0]].append(float(tokens[cur]))
                cur += 1
    return rows, cur


def load_ply(path: str | os.PathLike) -> MeshData:
    path = Path(path)
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, elements = None, []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: PLY header has no end_header")
            tok = line.decode("ascii", errors="replace").split()
            if not tok:
                continue
            if tok[0] == "end_header":
                break
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                elements.append({"name": tok[1], "count": int(tok[2]), "props": []})
            elif tok[0] == "property":
                if tok[1] == "list":
                    elements[-1]["props"].append((tok[4], "list", tok[2], tok[3]))
                else:
                    elements[-1]["props"].append((tok[2], tok[1]))
        data = {}
        if fmt == "ascii":
            tokens = f.read().split()
            cur = 0
            for el in elements:
                data[el["name"]], cur = _ply_ascii_element(tokens, cur, el)
        else:
            end = "<" if fmt == "binary_little_endian" else ">"
            buf = f.read()
            off = 0
            for el in elements:
                props = el["props"]
                if all(p[1] != "list" for p in props):     # fast path: fixed-size records
                    dt = np.dtype([(p[0], end + _PLY_TYPES[p[1]]) for p in props])
                    arr = np.frombuffer(buf, dtype=dt, count=el["count"], offset=off)
                    off += dt.itemsize * el["count"]
                    data[el["name"]] = {p[0]: arr[p[0]] for p in props}
                    continue
                rows = {p[0]: [] for p in props}
                for _ in range(el["count"]):
                    for pr in props:
                        if pr[1] == "list":
                            cnt_fmt, item_fmt = end + _PLY_TYPES[pr[2]], _PLY_TYPES[pr[3]]
                            (n,) = struct.unpack_from(cnt_fmt, buf, off)
                            off += struct.calcsize(cnt_fmt)
                            fmt_n = end + item_fmt * n
                            rows[pr[0]].append(list(struct.unpack_from(fmt_n, buf, off)))
                            off += struct.calcsize(fmt_n)
                        else:
                            fmt1 = end + _PLY_TYPES[pr[1]]
                            (val,) = struct.unpack_from(fmt1, buf, off)
                            rows[pr[0]].append(val)
                            off += struct.calcsize(fmt1)
                data[el["name"]] = rows

    verts = data["vertex"]
    names = tuple(verts.keys())
    get = lambda k: np.asarray(verts[k], np.float32)
    P = np.stack([get("x"), get("y"), get("z")], 1)
    col = next((c for c in (("red", "green", "blue"), ("diffuse_red", "diffuse_green", "diffuse_blue"))
                if c[0] in names), None)
    if col:
        C = np.stack([get(c) for c in col], 1)
        ctype = next(p[1] for el in elements if el["name"] == "vertex" for p in el["props"] if p[0] == col[0])
        C = C / {"uchar": 255.0, "uint8": 255.0, "char": 127.0, "int8": 127.0, "ushort": 65535.0, "uint16": 65535.0,
                 "short": 32767.0, "int16": 32767.0}.get(ctype, 1.0)          # float colours are already 0..1
    else:
        C = np.ones_like(P)
    if "u" in names:
        T = np.stack([get("u"), get("v")], 1)
    elif "s" in names:
        T = np.stack([get("s"), get("t")], 1)
    elif "texture_u" in names:
        T = np.stack([get("texture_u"), get("texture_v")], 1)
    else:
        T = np.zeros((len(P), 2), np.float32)
    faces = data.get("face", {})
    fl = faces.get("vertex_indices", faces.get("vertex_index", []))
    if isinstance(fl, np.ndarray):                                # constant-length lists (bulk parsed)
        k = fl.shape[1]
        I = np.concatenate([fl[:, [0, j, j + 1]] for j in range(1, k - 1)]) if k >= 3 else np.zeros((0, 3))
    else:
        tri = []
        for vl in fl:
            if len(vl) > 4:                                   # n-gon: ear clipping, as for OBJ
                vl = np.asarray(vl, np.int64)
                tri.extend(map(tuple, vl[_triangulate_ngon(P, vl)]))
            elif len(vl) == 4 and _quad_split(P, np.asarray([vl], np.int64))[0]:
                tri.extend([(vl[1], vl[2], vl[3]), (vl[1], vl[3], vl[0])])
            else:
                for j in range(1, len(vl) - 1):
                    tri.append((vl[0], vl[j], vl[j + 1]))
        I = np.asarray(tri, np.int64).reshape(-1, 3)
    I = np.asarray(I, np.int64)
    I = I[np.all((I >= 0) & (I < len(P)), axis=1)].reshape(-1).astype(np.uint32)
    N = np.stack([get("nx"), get("ny"), get("nz")], 1) if "nx" in names else compute_normals(P, I)
    mat = Material(path.stem, kd=(1.0, 1.0, 1.0), ks=(0.03, 0.03, 0.03), ns=8.0)
    stats = {"file": path.name, "file_bytes": path.stat().st_size, "format": fmt, "vertices": len(P),
             "faces": len(fl), "triangles": len(I) // 3, "vertex_properties": list(names),
             "vertex_colors": bool(col), "normals_computed": 0 if "nx" in names else len(P),
             "parse_seconds": round(time.perf_counter() - t0, 3), "warnings": []}
    return MeshData(path.stem, P, N.astype(np.float32), T.astype(np.float32), C.astype(np.float32), I,
                    [SubMesh(mat, 0, len(I))], bool(col), stats)


def load_mesh(path: str | os.PathLike, select: dict | None = None, assign: dict | None = None) -> MeshData:
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        return load_obj(path, select, assign)
    if ext == ".ply":
        if select or assign:
            raise ValueError(f"{path}: 'select' / 'assign_materials' are only supported for OBJ files")
        return load_ply(path)
    raise ValueError(f"Unsupported mesh format: {path} (use .obj or .ply)")
