#!/usr/bin/env python3
"""
build_assets.py - authors the procedural part of the UrbanSynth asset library.

Downloaded models (Free3D, Stanford 3D Scanning Repository) live in assets/models/downloaded/
and are only *described* in the manifest.  This script writes the models that no downloaded
file covers - people (three poses), the scooter, traffic lights, signs, street lamp, planter,
building / sidewalk / road / crosswalk / ground primitives - as standard Wavefront OBJ (+ MTL)
or Stanford PLY files, and every procedural texture as a PNG.  The renderer never builds
geometry in code: it loads these files through its own OBJ/MTL/PLY parsers, exactly like it
loads the downloaded models.

Models are authored at metric scale (1 unit = 1 m), +Y up, facing -Z (forward),
with the origin on the ground plane at the centre of the footprint.  Re-running the script
rewrites the procedural entries of assets/models/manifest.json and keeps all others.

Run:  python tools/build_assets.py          (or: python main.py build-assets)
Only numpy and Pillow are required.
"""
from __future__ import annotations

import json
import math
import re
import struct
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "assets" / "models"
TEX_DIR = ROOT / "assets" / "textures"
DL_INFO = TEX_DIR / "downloaded" / "textures.json"   # written by tools/import_textures.py
RNG = np.random.default_rng(20261114)


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------
def _norm(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _basis(axis):
    """Orthonormal basis (u, v) perpendicular to `axis`."""
    a = _norm(axis)
    helper = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = _norm(np.cross(a, helper))
    v = np.cross(a, u)
    return u, v


def _triangulate(poly):
    """Ear-clipping triangulation of a simple 2D polygon. Returns index triples."""
    pts = [np.asarray(p, dtype=np.float64) for p in poly]
    n = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= -1e-12 and cross(b, c, p) >= -1e-12 and cross(c, a, p) >= -1e-12

    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cross(a, b, c) <= 1e-12:
                continue  # reflex vertex
            if any(inside(pts[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


class MeshBuilder:
    """Collects triangles grouped by material; writes OBJ/MTL or PLY."""

    def __init__(self, name: str):
        self.name = name
        self.verts: list[tuple] = []  # (px,py,pz, nx,ny,nz, u,v)
        self.faces: "OrderedDict[str, list]" = OrderedDict()

    # -- primitives -------------------------------------------------------------------
    def tri(self, mat, ps, ns=None, uvs=None):
        ps = [np.asarray(p, dtype=np.float64) for p in ps]
        fn = np.cross(ps[1] - ps[0], ps[2] - ps[0])
        ln = np.linalg.norm(fn)
        if ln < 1e-14:
            return
        fn = fn / ln
        ns = [fn, fn, fn] if ns is None else [_norm(n) for n in ns]
        uvs = [(0, 0), (1, 0), (1, 1)] if uvs is None else uvs
        # make the winding counter-clockwise when seen from the side the normals point to
        if np.dot(fn, ns[0] + ns[1] + ns[2]) < 0:
            ps, ns, uvs = [ps[0], ps[2], ps[1]], [ns[0], ns[2], ns[1]], [uvs[0], uvs[2], uvs[1]]
        base = len(self.verts)
        for p, n, t in zip(ps, ns, uvs):
            self.verts.append((*p, *n, *t))
        self.faces.setdefault(mat, []).append((base, base + 1, base + 2))

    def quad(self, mat, p0, p1, p2, p3, normal=None, uvs=None, ns=None):
        if ns is None and normal is not None:
            ns = [normal] * 4
        uvs = uvs or [(0, 0), (1, 0), (1, 1), (0, 1)]
        n012 = None if ns is None else [ns[0], ns[1], ns[2]]
        n023 = None if ns is None else [ns[0], ns[2], ns[3]]
        self.tri(mat, [p0, p1, p2], n012, [uvs[0], uvs[1], uvs[2]])
        self.tri(mat, [p0, p2, p3], n023, [uvs[0], uvs[2], uvs[3]])

    def box(self, mat, center, size, face_mats=None, skip=()):
        """Axis-aligned box. face_mats: dict with keys +x,-x,+y,-y,+z,-z."""
        c = np.asarray(center, float)
        h = np.asarray(size, float) / 2
        face_mats = face_mats or {}
        faces = {
            "+x": ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], (2, 1)),
            "-x": ((-1, 0, 0), [(-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)], (2, 1)),
            "+y": ((0, 1, 0), [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)], (0, 2)),
            "-y": ((0, -1, 0), [(-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1)], (0, 2)),
            "+z": ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], (0, 1)),
            "-z": ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)], (0, 1)),
        }
        for key, (n, corners, (ax_u, ax_v)) in faces.items():
            if key in skip:
                continue
            pts = [c + h * np.array(k) for k in corners]
            su, sv = 2 * h[ax_u], 2 * h[ax_v]
            uvs = [(0, 0), (0, sv), (su, sv), (su, 0)] if key in ("+x", "-x") else [(0, 0), (su, 0), (su, sv), (0, sv)]
            self.quad(face_mats.get(key, mat), *pts, normal=n, uvs=uvs)

    def cylinder(self, mat, p0, p1, r0, r1=None, seg=16, cap_mat="__same__", caps=(True, True)):
        """Truncated cone from p0 (radius r0) to p1 (radius r1); smooth sides."""
        r1 = r0 if r1 is None else r1
        cap_mat = mat if cap_mat == "__same__" else cap_mat
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        axis = p1 - p0
        length = np.linalg.norm(axis)
        a = axis / length
        u, v = _basis(a)
        slope = (r0 - r1) / length
        ring0, ring1, norms = [], [], []
        for i in range(seg + 1):
            t = 2 * math.pi * i / seg
            d = math.cos(t) * u + math.sin(t) * v
            ring0.append(p0 + r0 * d)
            ring1.append(p1 + r1 * d)
            norms.append(_norm(d + slope * a))
        for i in range(seg):
            uv0, uv1 = i / seg, (i + 1) / seg
            self.quad(mat, ring0[i], ring0[i + 1], ring1[i + 1], ring1[i],
                      ns=[norms[i], norms[i + 1], norms[i + 1], norms[i]],
                      uvs=[(uv0, 0), (uv1, 0), (uv1, 1), (uv0, 1)])
        if cap_mat:
            for ring, centre, n, use in ((ring0, p0, -a, caps[0]), (ring1, p1, a, caps[1])):
                if not use:
                    continue
                for i in range(seg):
                    t0, t1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
                    self.tri(cap_mat, [centre, ring[i], ring[i + 1]], [n, n, n],
                             [(0.5, 0.5), (0.5 + 0.5 * math.cos(t0), 0.5 + 0.5 * math.sin(t0)),
                              (0.5 + 0.5 * math.cos(t1), 0.5 + 0.5 * math.sin(t1))])

    def sphere(self, mat, center, radius, seg=16, rings=10, y_min=-1.0):
        """UV (ellipsoid) sphere. `radius` may be scalar or (rx,ry,rz). y_min clips (hemisphere)."""
        c = np.asarray(center, float)
        r = np.asarray(radius if np.ndim(radius) else (radius,) * 3, float)
        grid = []
        for j in range(rings + 1):
            phi = math.pi * j / rings
            row = []
            for i in range(seg + 1):
                th = 2 * math.pi * i / seg
                d = np.array([math.sin(phi) * math.cos(th), math.cos(phi), math.sin(phi) * math.sin(th)])
                row.append((c + r * d, _norm(d / r), (i / seg, 1 - j / rings), d[1]))
            grid.append(row)
        for j in range(rings):
            for i in range(seg):
                a, b, cc, d = grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]
                if min(a[3], b[3], cc[3], d[3]) < y_min - 1e-9:
                    continue
                self.quad(mat, a[0], b[0], cc[0], d[0], ns=[a[1], b[1], cc[1], d[1]],
                          uvs=[a[2], b[2], cc[2], d[2]])

    def icosphere(self, mat, center, radius, jitter=0.0, subdiv=1, squash=(1, 1, 1)):
        """Faceted (flat-shaded) icosphere - gives the low-poly foliage look."""
        t = (1 + 5 ** 0.5) / 2
        verts = [_norm(v) for v in [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                                     (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]]
        faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                 (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                 (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        for _ in range(subdiv):
            cache, nf = {}, []

            def mid(i, j):
                key = (min(i, j), max(i, j))
                if key not in cache:
                    verts.append(_norm((verts[i] + verts[j]) / 2))
                    cache[key] = len(verts) - 1
                return cache[key]

            for a, b, c in faces:
                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
            faces = nf
        scale = np.array([radius * (1 + jitter * RNG.uniform(-1, 1)) for _ in verts])
        pts = [np.asarray(center) + np.asarray(squash) * v * s for v, s in zip(verts, scale)]
        for a, b, c in faces:
            fn = _norm(np.cross(pts[b] - pts[a], pts[c] - pts[a]))
            centroid = (pts[a] + pts[b] + pts[c]) / 3 - np.asarray(center)
            if np.dot(fn, centroid) < 0:
                fn = -fn
            self.tri(mat, [pts[a], pts[b], pts[c]], [fn, fn, fn])

    def torus(self, mat, center, axis, R, r, seg=24, tube_seg=8):
        c = np.asarray(center, float)
        a = _norm(axis)
        u, v = _basis(a)
        grid = []
        for i in range(seg + 1):
            th = 2 * math.pi * i / seg
            d = math.cos(th) * u + math.sin(th) * v
            row = []
            for j in range(tube_seg + 1):
                ph = 2 * math.pi * j / tube_seg
                n = math.cos(ph) * d + math.sin(ph) * a
                row.append((c + R * d + r * n, n))
            grid.append(row)
        for i in range(seg):
            for j in range(tube_seg):
                p = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
                self.quad(mat, *[q[0] for q in p], ns=[q[1] for q in p])

    def extrude_profile(self, profile_zy, half_width, seg_mats, cap_mat, x_center=0.0):
        """Extrude a side-view polygon (z, y) along X.  seg_mats[i] = material of edge i->i+1."""
        P = [np.asarray(p, float) for p in profile_zy]
        n = len(P)
        area = sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
        if area < 0:  # make counter-clockwise in (z, y)
            P = P[::-1]
            seg_mats = [seg_mats[(n - 2 - j) % n] for j in range(n)]
        xl, xr = x_center - half_width, x_center + half_width
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            d = b - a
            nz, ny = d[1], -d[0]  # outward normal of a CCW polygon edge
            nrm = _norm((0.0, ny, nz))
            pa_l, pb_l = (xl, a[1], a[0]), (xl, b[1], b[0])
            pa_r, pb_r = (xr, a[1], a[0]), (xr, b[1], b[0])
            L = float(np.linalg.norm(d))
            self.quad(seg_mats[i], pa_l, pa_r, pb_r, pb_l, normal=nrm,
                      uvs=[(0, 0), (2 * half_width, 0), (2 * half_width, L), (0, L)])
        if cap_mat:
            for tri in _triangulate([(p[0], p[1]) for p in P]):
                for x, nx in ((xl, -1.0), (xr, 1.0)):
                    pts = [(x, P[k][1], P[k][0]) for k in tri]
                    self.tri(cap_mat, pts, [(nx, 0, 0)] * 3, [(P[k][0], P[k][1]) for k in tri])

    def plate(self, mat_front, mat_back, poly_xy, center, thickness=0.02, uv_extent=None):
        """Flat sign plate in the XY plane facing +Z; UVs map the polygon bbox to [0,1]."""
        c = np.asarray(center, float)
        pts = np.asarray(poly_xy, float)
        lo, hi = pts.min(0), pts.max(0)
        if uv_extent is not None:
            lo, hi = -np.asarray(uv_extent, float), np.asarray(uv_extent, float)
        tris = _triangulate(poly_xy)
        zf, zb = c[2] + thickness / 2, c[2] - thickness / 2
        for t in tris:
            front = [(c[0] + pts[k][0], c[1] + pts[k][1], zf) for k in t]
            uvs = [tuple((pts[k] - lo) / (hi - lo)) for k in t]
            self.tri(mat_front, front, [(0, 0, 1)] * 3, uvs)
            back = [(c[0] + pts[k][0], c[1] + pts[k][1], zb) for k in t]
            self.tri(mat_back, back, [(0, 0, -1)] * 3)
        m = len(pts)
        for i in range(m):
            a, b = pts[i], pts[(i + 1) % m]
            e = b - a
            nrm = _norm((e[1], -e[0], 0))
            if np.dot(nrm[:2], (a + b) / 2 - pts.mean(0)) < 0:
                nrm = -nrm
            self.quad(mat_back, (c[0] + a[0], c[1] + a[1], zb), (c[0] + b[0], c[1] + b[1], zb),
                      (c[0] + b[0], c[1] + b[1], zf), (c[0] + a[0], c[1] + a[1], zf), normal=nrm)

    # -- writers ------------------------------------------------------------------------
    def fit_ground(self, scale=1.0, lift=True):
        """Uniformly scale about the origin, then lift so the lowest vertex sits on y = 0."""
        p = np.array([v[:3] for v in self.verts]) * scale
        if lift:
            p[:, 1] -= p[:, 1].min()
        self.verts = [(*p[i], *v[3:]) for i, v in enumerate(self.verts)]
        return self

    def bounds(self):
        p = np.array([v[:3] for v in self.verts])
        return p.min(0), p.max(0)

    def triangle_count(self):
        return sum(len(f) for f in self.faces.values())

    def write_obj(self, path: Path, materials: dict):
        mtl_path = path.with_suffix(".mtl")
        lo, hi = self.bounds()
        with open(path, "w") as f:
            f.write(f"# UrbanSynth low-poly asset: {self.name}\n")
            f.write(f"# units: metres, +Y up, forward -Z; bounds min {lo.round(3).tolist()} max {hi.round(3).tolist()}\n")
            f.write(f"# vertices {len(self.verts)}, triangles {self.triangle_count()}\n")
            f.write(f"mtllib {mtl_path.name}\no {self.name}\n")
            for v in self.verts:
                f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
            for v in self.verts:
                f.write(f"vt {v[6]:.5f} {v[7]:.5f}\n")
            for v in self.verts:
                f.write(f"vn {v[3]:.5f} {v[4]:.5f} {v[5]:.5f}\n")
            for mat, tris in self.faces.items():
                f.write(f"g {mat}\nusemtl {mat}\n")
                for a, b, c in tris:
                    a, b, c = a + 1, b + 1, c + 1
                    f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
        with open(mtl_path, "w") as f:
            f.write(f"# materials for {path.name}\n")
            for mat in self.faces:
                m = materials[mat]
                kd = m.get("kd", (0.8, 0.8, 0.8))
                ks = m.get("ks", (0.1, 0.1, 0.1))
                f.write(f"\nnewmtl {mat}\n")
                f.write(f"Ka {kd[0]*0.2:.4f} {kd[1]*0.2:.4f} {kd[2]*0.2:.4f}\n")
                f.write(f"Kd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}\n")
                f.write(f"Ks {ks[0]:.4f} {ks[1]:.4f} {ks[2]:.4f}\n")
                f.write(f"Ns {m.get('ns', 16):.1f}\n")
                if "ke" in m:
                    ke = m["ke"]
                    f.write(f"Ke {ke[0]:.4f} {ke[1]:.4f} {ke[2]:.4f}\n")
                f.write("d 1.0\nillum 2\n")
                if "map_kd" in m:
                    f.write(f"map_Kd ../textures/{m['map_kd']}\n")

    def write_ply(self, path: Path, materials: dict, binary=True):
        """PLY with per-vertex colour (materials are baked into vertex colours)."""
        verts, faces = [], []
        for mat, tris in self.faces.items():
            kd = materials[mat].get("kd", (0.8, 0.8, 0.8))
            col = tuple(int(round(255 * min(max(c, 0), 1))) for c in kd)
            for tri in tris:
                base = len(verts)
                for k in tri:
                    verts.append((self.verts[k][:3], col))
                faces.append((base, base + 1, base + 2))
        header = ["ply", f"format {'binary_little_endian' if binary else 'ascii'} 1.0",
                  f"comment UrbanSynth low-poly asset: {self.name} (metres, +Y up)",
                  f"element vertex {len(verts)}", "property float x", "property float y", "property float z",
                  "property uchar red", "property uchar green", "property uchar blue",
                  f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
        with open(path, "wb") as f:
            f.write(("\n".join(header) + "\n").encode("ascii"))
            if binary:
                for p, c in verts:
                    f.write(struct.pack("<fffBBB", *p, *c))
                for a, b, c in faces:
                    f.write(struct.pack("<Biii", 3, a, b, c))
            else:
                for p, c in verts:
                    f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]}\n".encode())
                for a, b, c in faces:
                    f.write(f"3 {a} {b} {c}\n".encode())


# --------------------------------------------------------------------------------------
# Shared materials (colours are sRGB in [0,1])
# --------------------------------------------------------------------------------------
MAT = {
    "paint": {"kd": (0.75, 0.75, 0.78), "ks": (0.55, 0.55, 0.55), "ns": 64},
    "paint2": {"kd": (0.92, 0.92, 0.90), "ks": (0.3, 0.3, 0.3), "ns": 32},
    "glass": {"kd": (0.10, 0.13, 0.16), "ks": (0.9, 0.9, 0.9), "ns": 128},
    "chassis": {"kd": (0.08, 0.08, 0.08), "ks": (0.05, 0.05, 0.05), "ns": 8},
    "tire": {"kd": (0.06, 0.06, 0.06), "ks": (0.08, 0.08, 0.08), "ns": 8},
    "rim": {"kd": (0.62, 0.63, 0.65), "ks": (0.7, 0.7, 0.7), "ns": 64},
    "trim": {"kd": (0.12, 0.12, 0.13), "ks": (0.2, 0.2, 0.2), "ns": 16},
    "headlight": {"kd": (0.95, 0.95, 0.9), "ks": (0.9, 0.9, 0.9), "ns": 96, "ke": (0.25, 0.25, 0.22)},
    "taillight": {"kd": (0.7, 0.05, 0.05), "ks": (0.6, 0.6, 0.6), "ns": 64, "ke": (0.25, 0.0, 0.0)},
    "plate": {"kd": (0.92, 0.92, 0.88), "ks": (0.1, 0.1, 0.1), "ns": 8},
    "cargo": {"kd": (0.88, 0.88, 0.86), "ks": (0.15, 0.15, 0.15), "ns": 16},
    "display": {"kd": (0.2, 0.1, 0.0), "ks": (0.2, 0.2, 0.2), "ns": 16, "ke": (1.0, 0.55, 0.05)},
    "metal": {"kd": (0.55, 0.56, 0.58), "ks": (0.6, 0.6, 0.6), "ns": 48},
    "seat": {"kd": (0.07, 0.06, 0.06), "ks": (0.2, 0.2, 0.2), "ns": 16},
    # people
    "skin": {"kd": (0.80, 0.62, 0.50), "ks": (0.05, 0.05, 0.05), "ns": 8},
    "hair": {"kd": (0.07, 0.05, 0.04), "ks": (0.05, 0.05, 0.05), "ns": 8},
    "shirt": {"kd": (0.30, 0.45, 0.70), "ks": (0.03, 0.03, 0.03), "ns": 4},
    "pants": {"kd": (0.15, 0.17, 0.25), "ks": (0.03, 0.03, 0.03), "ns": 4},
    "shoes": {"kd": (0.10, 0.09, 0.09), "ks": (0.1, 0.1, 0.1), "ns": 8},
    "helmet": {"kd": (0.85, 0.15, 0.15), "ks": (0.6, 0.6, 0.6), "ns": 64},
    # street furniture
    "pole_metal": {"kd": (0.42, 0.44, 0.46), "ks": (0.4, 0.4, 0.4), "ns": 32},
    "tl_housing": {"kd": (0.10, 0.10, 0.10), "ks": (0.2, 0.2, 0.2), "ns": 16},
    "lamp_red": {"kd": (0.35, 0.03, 0.03), "ks": (0.8, 0.8, 0.8), "ns": 96},
    "lamp_yellow": {"kd": (0.35, 0.25, 0.02), "ks": (0.8, 0.8, 0.8), "ns": 96},
    "lamp_green": {"kd": (0.02, 0.30, 0.12), "ks": (0.8, 0.8, 0.8), "ns": 96},
    "sign_back": {"kd": (0.55, 0.56, 0.57), "ks": (0.3, 0.3, 0.3), "ns": 16},
    "lamp_body": {"kd": (0.30, 0.31, 0.33), "ks": (0.4, 0.4, 0.4), "ns": 32},
    "lamp_light": {"kd": (1.0, 0.95, 0.80), "ks": (0.5, 0.5, 0.5), "ns": 32, "ke": (0.15, 0.13, 0.10)},
    "bark": {"kd": (0.36, 0.25, 0.16), "ks": (0.02, 0.02, 0.02), "ns": 4},
    "leaves": {"kd": (0.24, 0.48, 0.18), "ks": (0.03, 0.03, 0.03), "ns": 4},
    "leaves2": {"kd": (0.18, 0.40, 0.14), "ks": (0.03, 0.03, 0.03), "ns": 4},
    "leaves3": {"kd": (0.32, 0.55, 0.22), "ks": (0.03, 0.03, 0.03), "ns": 4},
    "soil": {"kd": (0.25, 0.19, 0.13), "ks": (0.0, 0.0, 0.0), "ns": 2},
    # environment
    "asphalt": {"kd": (1, 1, 1), "ks": (0.08, 0.08, 0.08), "ns": 12, "map_kd": "road_4lane.png"},
    "sidewalk": {"kd": (1, 1, 1), "ks": (0.05, 0.05, 0.05), "ns": 8, "map_kd": "sidewalk_tiles.png"},
    "facade": {"kd": (1, 1, 1), "ks": (0.25, 0.25, 0.25), "ns": 32, "map_kd": "facade_01.png"},
    "terrain": {"kd": (1, 1, 1), "ks": (0.0, 0.0, 0.0), "ns": 2, "map_kd": "grass.png"},
    "road_paint": {"kd": (0.92, 0.92, 0.90), "ks": (0.1, 0.1, 0.1), "ns": 8},
}


def mats(*extra):
    """Material dictionary used when writing a model (shared + per-model extras)."""
    out = dict(MAT)
    for e in extra:
        out.update(e)
    return out


# --------------------------------------------------------------------------------------
# Vehicles
# --------------------------------------------------------------------------------------
def build_motorcycle():
    mb = MeshBuilder("motorcycle_scooter")
    prof = [(-0.70, 0.30), (-0.80, 0.60), (-0.64, 1.02), (-0.50, 1.02), (-0.42, 0.62),
            (0.05, 0.42), (0.18, 0.70), (0.80, 0.80), (0.90, 0.55), (0.62, 0.30)]
    mb.extrude_profile(prof, 0.17, ["paint"] * 9 + ["chassis"], "paint")
    mb.box("seat", (0, 0.86, 0.46), (0.30, 0.10, 0.66))
    mb.cylinder("metal", (0, 1.00, -0.58), (0, 0.28, -0.66), 0.025, seg=8)        # fork
    mb.cylinder("metal", (-0.34, 1.10, -0.56), (0.34, 1.10, -0.56), 0.022, seg=8)  # handlebar
    for sx in (-1, 1):
        mb.cylinder("seat", (sx * 0.26, 1.10, -0.56), (sx * 0.36, 1.10, -0.56), 0.03, seg=8)
        mb.cylinder("metal", (sx * 0.22, 1.10, -0.56), (sx * 0.28, 1.32, -0.58), 0.01, seg=6)
        mb.sphere("glass", (sx * 0.29, 1.34, -0.58), (0.05, 0.035, 0.015), seg=8, rings=5)
    mb.box("headlight", (0, 0.95, -0.76), (0.18, 0.10, 0.06))
    mb.box("taillight", (0, 0.72, 0.90), (0.16, 0.07, 0.05))
    for wz in (-0.66, 0.62):
        mb.cylinder("tire", (-0.06, 0.27, wz), (0.06, 0.27, wz), 0.27, seg=16, cap_mat="tire")
        for sx in (-1, 1):
            mb.cylinder("rim", (sx * 0.06, 0.27, wz), (sx * 0.065, 0.27, wz), 0.15, seg=10, cap_mat="rim")
    return mb


# --------------------------------------------------------------------------------------
# People
# --------------------------------------------------------------------------------------
def limb(mb, mat, p0, direction, length, r0, r1=None):
    d = _norm(direction)
    p1 = np.asarray(p0, float) + d * length
    mb.cylinder(mat, p0, p1, r0, r1, seg=8)
    mb.sphere(mat, p1, r1 if r1 else r0, seg=8, rings=5)
    return p1


def build_person(name, pose):
    """pose: 'standing' | 'walking' | 'riding'  (riding origin = hip on the seat)."""
    mb = MeshBuilder(name)
    head_mat = "helmet" if pose == "riding" else "hair"
    if pose in ("standing", "walking"):
        hip_y = 0.87
        swing = 0.0 if pose == "standing" else math.radians(24)
        lean = 0.0
        legs = []
        for sx, s in ((-1, 1), (1, -1)):
            hip = np.array((sx * 0.10, hip_y, 0.0))
            a = s * swing
            thigh_dir = (0, -math.cos(a), -math.sin(a))
            knee = limb(mb, "pants", hip, thigh_dir, 0.44, 0.085, 0.07)
            b = a - (0.25 if (pose == "walking" and s < 0) else 0.0)
            ankle = limb(mb, "pants", knee, (0, -math.cos(b), -math.sin(b)), 0.40, 0.065, 0.05)
            mb.box("shoes", ankle + (0, -0.035, -0.06), (0.11, 0.08, 0.26))
            legs.append(ankle)
        pelvis = np.array((0, hip_y + 0.04, 0))
    else:  # riding
        hip_y = 0.0
        lean = math.radians(18)
        for sx in (-1, 1):
            hip = np.array((sx * 0.11, 0.06, 0.0))
            knee = limb(mb, "pants", hip, (sx * 0.12, -0.05, -1.0), 0.44, 0.085, 0.07)
            ankle = limb(mb, "pants", knee, (0, -1.0, 0.12), 0.40, 0.065, 0.05)
            mb.box("shoes", ankle + (0, -0.035, -0.06), (0.11, 0.08, 0.26))
        pelvis = np.array((0, 0.10, 0))
    mb.box("pants", pelvis, (0.34, 0.18, 0.22))
    # torso (leans forward when riding)
    up = np.array((0, math.cos(lean), -math.sin(lean)))
    t0 = pelvis + (0, 0.07, 0)
    torso_c = t0 + up * 0.28
    mb.cylinder("shirt", t0, t0 + up * 0.48, 0.15, 0.19, seg=10)
    shoulder_c = t0 + up * 0.47
    mb.sphere("shirt", shoulder_c, (0.20, 0.07, 0.11), seg=10, rings=6)
    neck = shoulder_c + up * 0.04
    mb.cylinder("skin", neck, neck + up * 0.08, 0.05, seg=8)
    head_c = neck + up * 0.165
    mb.sphere("skin", head_c, (0.092, 0.115, 0.105), seg=12, rings=8)
    if head_mat == "helmet":
        mb.sphere("helmet", head_c + up * 0.03 + np.array((0, 0, 0.01)), (0.13, 0.12, 0.14), seg=12, rings=8, y_min=-0.2)
    else:
        mb.sphere("hair", head_c + up * 0.025 + np.array((0, 0, 0.02)), (0.098, 0.11, 0.105), seg=12, rings=8, y_min=-0.1)
    # arms
    for sx in (-1, 1):
        sh = shoulder_c + (sx * 0.21, -0.02, 0)
        if pose == "standing":
            elbow = limb(mb, "shirt", sh, (sx * 0.12, -1, 0.02), 0.30, 0.055, 0.048)
            hand = limb(mb, "skin", elbow, (sx * 0.05, -1, -0.05), 0.27, 0.045, 0.04)
        elif pose == "walking":
            a = -sx * math.radians(22)
            elbow = limb(mb, "shirt", sh, (sx * 0.1, -math.cos(a), -math.sin(a)), 0.30, 0.055, 0.048)
            hand = limb(mb, "skin", elbow, (sx * 0.05, -math.cos(a * 1.4), -math.sin(a * 1.4) - 0.15), 0.27, 0.045, 0.04)
        else:  # reach forward to the handlebar
            elbow = limb(mb, "shirt", sh, (sx * 0.15, -0.55, -0.85), 0.30, 0.055, 0.048)
            hand = limb(mb, "skin", elbow, (sx * 0.05, -0.15, -1.0), 0.27, 0.045, 0.04)
        mb.sphere("skin", hand, 0.048, seg=8, rings=5)
    return mb


# --------------------------------------------------------------------------------------
# Street furniture, vegetation, environment
# --------------------------------------------------------------------------------------
def build_traffic_light():
    mb = MeshBuilder("traffic_light_overhead")
    mb.cylinder("pole_metal", (0, 0, 0), (0, 5.9, 0), 0.11, 0.09, seg=12)
    mb.cylinder("pole_metal", (0, 5.55, 0), (-4.2, 5.55, 0), 0.075, 0.06, seg=10)
    mb.cylinder("pole_metal", (0, 4.9, 0), (-1.6, 5.55, 0), 0.04, seg=8)              # brace
    hx = -3.7
    mb.box("tl_housing", (hx, 5.0, 0), (0.38, 1.05, 0.30))
    mb.box("tl_housing", (hx, 5.0, -0.17), (0.62, 1.30, 0.03))                         # back plate
    mb.cylinder("tl_housing", (hx, 5.43, 0), (hx, 5.55, 0), 0.03, seg=6)               # hanger
    for y, m in ((5.33, "lamp_red"), (5.0, "lamp_yellow"), (4.67, "lamp_green")):
        mb.sphere(m, (hx, y, 0.15), (0.115, 0.115, 0.05), seg=12, rings=6)
        mb.box("tl_housing", (hx, y + 0.135, 0.22), (0.30, 0.02, 0.16))                # visor
    return mb


def build_sign(name, shape, tex):
    mb = MeshBuilder(name)
    mb.cylinder("pole_metal", (0, 0, 0), (0, 2.55, 0), 0.035, seg=10)
    if shape == "octagon":
        poly = [(0.38 * math.cos(math.radians(22.5 + 45 * k)), 0.38 * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)]
        ext = (0.38, 0.38)
    elif shape == "circle":
        poly = [(0.35 * math.cos(2 * math.pi * k / 28), 0.35 * math.sin(2 * math.pi * k / 28)) for k in range(28)]
        ext = (0.35, 0.35)
    else:  # square
        poly = [(-0.32, -0.32), (0.32, -0.32), (0.32, 0.32), (-0.32, 0.32)]
        ext = (0.32, 0.32)
    mb.plate("sign_face", "sign_back", poly, (0, 2.22, 0.045), thickness=0.02, uv_extent=ext)
    material = {"sign_face": {"kd": (1, 1, 1), "ks": (0.25, 0.25, 0.25), "ns": 24, "map_kd": tex}}
    return mb, material


def build_street_lamp():
    mb = MeshBuilder("street_lamp")
    mb.cylinder("pole_metal", (0, 0, 0), (0, 8.0, 0), 0.13, 0.07, seg=12)
    mb.cylinder("pole_metal", (0, 7.75, 0), (-1.0, 8.15, 0), 0.05, seg=8)
    mb.cylinder("pole_metal", (-1.0, 8.15, 0), (-1.75, 8.1, 0), 0.05, seg=8)
    mb.box("lamp_body", (-1.95, 8.05, 0), (0.65, 0.16, 0.30))
    mb.box("lamp_light", (-1.95, 7.965, 0), (0.55, 0.015, 0.24))
    mb.cylinder("pole_metal", (0, 0, 0), (0, 0.5, 0), 0.20, 0.15, seg=12)             # base
    return mb


def build_bush():
    mb = MeshBuilder("bush")
    mb.box("soil", (0, 0.15, 0), (1.6, 0.30, 0.9))
    for c, r, m in (((-0.4, 0.55, 0), 0.45, "leaves2"), ((0.35, 0.55, 0.05), 0.48, "leaves"), ((0, 0.75, -0.05), 0.4, "leaves3")):
        mb.icosphere(m, c, r, jitter=0.15, subdiv=1, squash=(1, 0.8, 0.9))
    return mb


def build_unit_box(name, mat):
    mb = MeshBuilder(name)
    mb.box(mat, (0, 0.5, 0), (1, 1, 1))
    return mb


def build_road():
    mb = MeshBuilder("road_4lane")
    z0, z1, tile = -280.0, 80.0, 12.0
    step = 24.0
    z = z0
    while z < z1:
        za, zb = z, min(z + step, z1)
        mb.quad("asphalt", (-7, 0, zb), (7, 0, zb), (7, 0, za), (-7, 0, za), normal=(0, 1, 0),
                uvs=[(0, -zb / tile), (1, -zb / tile), (1, -za / tile), (0, -za / tile)])
        z = zb
    return mb


def build_ground():
    mb = MeshBuilder("ground_plane")
    mb.quad("terrain", (-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 0, -0.5), (-0.5, 0, -0.5), normal=(0, 1, 0))
    return mb


def build_crosswalk():
    mb = MeshBuilder("crosswalk")
    for k in range(13):
        x = -6.0 + k * 1.0
        mb.box("road_paint", (x, 0.008, 0), (0.5, 0.016, 4.0), skip=("-y",))
    mb.box("road_paint", (3.5, 0.008, 2.6), (7.0, 0.016, 0.35), skip=("-y",))  # stop line (ego side)
    return mb


# --------------------------------------------------------------------------------------
# Textures
# --------------------------------------------------------------------------------------
def _noise(h, w, scale, octaves=4, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = max(1, int(scale * 2 ** o))
        g = rng.random((s + 1, s + 1)).astype(np.float32)
        img = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        out += amp * np.asarray(img, np.float32) / 255.0
        tot += amp
        amp *= 0.5
    return out / tot


def tex_road(path, asphalt: Path | None = None, asphalt_tile_m: float = 2.0):
    """4-lane road, 14 m (x) by 12 m (z).  With a photographic asphalt (ambientCG) the base is
    that photo tiled at its real size; otherwise value noise.  Lane markings, worn paint and
    tyre tracks are always painted procedurally at their metric positions."""
    W, H = (2048, 2048) if asphalt else (1024, 1024)
    ppm_x, ppm_z = W / 14.0, H / 12.0
    n = _noise(H, W, 8, 5, 1)
    if asphalt:
        tile = Image.open(asphalt).convert("RGB").resize((round(asphalt_tile_m * ppm_x), round(asphalt_tile_m * ppm_z)),
                                                         Image.LANCZOS)
        t = np.asarray(tile, np.float32) / 255.0
        reps = (H // t.shape[0] + 1, W // t.shape[1] + 1, 1)
        img = np.tile(t, reps)[:H, :W]
        lum = img.mean()
        img = img * (0.30 / lum) * (0.94 + 0.12 * n[..., None])          # dark asphalt + large-scale patches
    else:
        fine = RNG.random((H, W)).astype(np.float32)
        g = 0.30 + 0.07 * (n - 0.5) + 0.05 * (fine - 0.5)
        img = np.stack([g, g, g * 1.02], -1)
    xs = np.arange(W) / ppm_x - 7.0
    for c in (-5.25, -1.75, 1.75, 5.25):                     # tyre tracks
        for off in (-0.85, 0.85):
            m = np.exp(-((xs - (c + off)) ** 2) / (2 * 0.25 ** 2)) * 0.05
            img -= m[None, :, None]
    paint_wear = 0.75 + 0.25 * _noise(H, W, 40, 3, 5)[..., None]        # worn, slightly transparent paint
    def vline(x_m, width_m, color, dashed=False):
        x0, x1 = int((x_m + 7 - width_m / 2) * ppm_x), int((x_m + 7 + width_m / 2) * ppm_x)
        rows = slice(0, int(3.0 * ppm_z)) if dashed else slice(0, H)
        a = paint_wear[rows, x0:x1]
        img[rows, x0:x1] = a * np.asarray(color) + (1 - a) * img[rows, x0:x1]
    white, yellow = (0.86, 0.86, 0.84), (0.88, 0.72, 0.18)
    vline(-6.75, 0.15, white)
    vline(6.75, 0.15, white)
    vline(-0.12, 0.12, yellow)
    vline(0.12, 0.12, yellow)
    vline(-3.5, 0.13, white, dashed=True)
    vline(3.5, 0.13, white, dashed=True)
    wear = _noise(H, W, 24, 3, 2)[..., None]
    img = img * (0.92 + 0.08 * wear)
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def tex_sidewalk(path):
    S = 512                      # covers 2 m x 2 m, 0.5 m pavers
    n = _noise(S, S, 6, 4, 3)
    base = np.array((0.62, 0.58, 0.54))
    img = np.ones((S, S, 3)) * base * (0.9 + 0.15 * n[..., None])
    tile = S // 4
    for i in range(4):
        for j in range(4):
            tint = 1 + RNG.uniform(-0.06, 0.06)
            img[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] *= tint
            if (i + j) % 2 == 0:
                img[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] *= (1.05, 0.92, 0.85)
    for k in range(5):
        p = min(k * tile, S - 3)
        img[p:p + 3, :] *= 0.55
        img[:, p:p + 3] *= 0.55
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def tex_grass(path):
    S = 512
    n = _noise(S, S, 10, 5, 4)
    f = RNG.random((S, S))
    g = np.stack([0.20 + 0.10 * n, 0.33 + 0.14 * n + 0.04 * f, 0.13 + 0.05 * n], -1)
    dirt = _noise(S, S, 4, 2, 5)[..., None] > 0.62
    g = np.where(dirt, np.array((0.36, 0.30, 0.22)) * (0.8 + 0.3 * n[..., None]), g)
    Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8)).save(path)


FACADES = [  # wall colour, frame colour, glass colour, style
    ((0.78, 0.76, 0.72), (0.35, 0.33, 0.30), (0.20, 0.26, 0.32), "punched"),
    ((0.86, 0.78, 0.55), (0.95, 0.95, 0.93), (0.18, 0.22, 0.28), "balcony"),
    ((0.55, 0.30, 0.24), (0.85, 0.83, 0.78), (0.16, 0.20, 0.25), "punched"),
    ((0.82, 0.84, 0.86), (0.40, 0.42, 0.45), (0.22, 0.34, 0.45), "curtain"),
    ((0.62, 0.78, 0.68), (0.95, 0.95, 0.93), (0.18, 0.22, 0.28), "balcony"),
    ((0.92, 0.90, 0.86), (0.55, 0.45, 0.35), (0.20, 0.24, 0.30), "punched"),
]


def tex_facade(path, wall, frame, glass, style, seed):
    """512x1024 RGBA: lower half = ground-floor shopfront, upper half = typical floor.
    Each half covers one 3.0 m wide x 3.2 m tall bay.  Alpha = window mask (night lights)."""
    W, H = 512, 1024
    rng = np.random.default_rng(seed)
    n = _noise(H, W, 6, 4, seed)
    img = np.ones((H, W, 3)) * np.array(wall) * (0.92 + 0.12 * n[..., None])
    alpha = np.zeros((H, W))
    def rect(arr, x0, y0, x1, y1, col):
        arr[int(y0):int(y1), int(x0):int(x1)] = col
    up = slice(0, 512)  # image rows 0..511 = top half = upper floors (v in [0.5,1])
    top = img[up]
    if style == "curtain":
        rect(top, 20, 30, 492, 470, frame)
        rect(top, 30, 40, 482, 460, glass)
        rect(alpha[up], 30, 40, 482, 460, 1.0)
        top[30:460, 30:482] *= (0.85 + 0.3 * np.linspace(0, 1, 452)[None, :, None])
        rect(top, 250, 40, 262, 460, frame)
    else:
        x0, x1 = (110, 402) if style == "punched" else (70, 442)
        y0, y1 = 90, 380 if style == "punched" else 400
        rect(top, x0 - 12, y0 - 12, x1 + 12, y1 + 12, frame)
        rect(top, x0, y0, x1, y1, glass)
        rect(alpha[up], x0, y0, x1, y1, 1.0)
        grad = np.linspace(1.15, 0.8, y1 - y0)[:, None, None]
        top[y0:y1, x0:x1] *= grad
        rect(top, (x0 + x1) // 2 - 5, y0, (x0 + x1) // 2 + 5, y1, frame)
        rect(top, x0 - 20, y1 + 12, x1 + 20, y1 + 26, frame)              # sill
        if style == "balcony":
            rect(top, 30, 400, 482, 420, frame)
            for bx in range(40, 480, 28):
                rect(top, bx, 420, bx + 8, 500, frame)
            rect(top, 30, 495, 482, 505, frame)
    img[400:512] *= 1.0  # floor band
    img[505:512] *= 0.75
    # ground floor shopfront (rows 512..1023)
    shop = img[512:]
    awning = np.array(rng.choice([(0.75, 0.15, 0.12), (0.12, 0.35, 0.65), (0.15, 0.50, 0.25), (0.85, 0.65, 0.10)]))
    rect(shop, 0, 40, 512, 120, awning)                                  # sign board
    rect(shop, 30, 150, 482, 500, frame)
    rect(shop, 40, 160, 472, 500, np.minimum(np.array(glass) * 1.3, 1.0))
    rect(alpha[512:], 40, 160, 472, 500, 1.0)
    shop[160:500, 40:472] *= (0.8 + 0.4 * _noise(340, 432, 3, 2, seed + 7)[..., None])
    rect(shop, 250, 160, 262, 500, frame)
    img[500 + 512:] = np.array((0.35, 0.34, 0.33))
    rgba = np.concatenate([np.clip(img, 0, 1), alpha[..., None]], -1)
    Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").save(path)


def tex_bus_livery(path):
    """Side livery for the UV-less downloaded bus, applied by model-space box projection:
    u runs along the bus (front = 0), v from the ground (0) to the roof (1).  White paint is
    tinted per instance; the front/back faces sample the central strip, so the window band
    doubles as wind-screen and rear window."""
    W, H = 1024, 256
    img = np.ones((H, W, 3)) * 0.93
    v = 1.0 - (np.arange(H) + 0.5) / H                       # image row -> v (bottom = 0)
    def band(v0, v1, col):
        img[(v >= v0) & (v < v1)] = col
    band(0.0, 0.13, (0.18, 0.18, 0.19))                        # skirt / bumper zone
    band(0.24, 0.27, (0.55, 0.55, 0.56))                       # rub strip
    glass = np.array((0.10, 0.13, 0.16))
    win = (v >= 0.50) & (v < 0.88)
    img[win] = (glass * (0.8 + 0.5 * v[win, None]))[:, None, :]     # slight vertical gradient
    u = (np.arange(W) + 0.5) / W
    for u0 in np.arange(0.17, 0.98, 0.115):                    # window pillars, none in the central strip
        if 0.33 < u0 < 0.67:
            continue
        cols = (u >= u0) & (u < u0 + 0.012)
        img[np.ix_(win, cols)] = 0.93
    for u0, u1 in ((0.045, 0.135), (0.70, 0.79)):              # front and middle doors (glass to the floor)
        cols = (u >= u0) & (u < u1)
        rows = (v >= 0.13) & (v < 0.88)
        img[np.ix_(rows, cols)] = glass
        img[np.ix_(rows, (u >= (u0 + u1) / 2 - 0.002) & (u < (u0 + u1) / 2 + 0.002))] = 0.6
    band(0.92, 1.0, (0.93, 0.93, 0.93))
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def _font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def tex_signs():
    S = 512
    c = S / 2
    # STOP (octagon)
    im = Image.new("RGB", (S, S), (180, 20, 25))
    d = ImageDraw.Draw(im)
    oct_pts = [(c + 0.93 * c * math.cos(math.radians(22.5 + 45 * k)), c + 0.93 * c * math.sin(math.radians(22.5 + 45 * k))) for k in range(8)]
    d.polygon(oct_pts, outline=(245, 245, 245), width=14)
    d.text((c, c), "STOP", fill=(245, 245, 245), font=_font(150), anchor="mm")
    im.save(TEX_DIR / "sign_stop.png")
    # speed limit 40
    im = Image.new("RGB", (S, S), (240, 240, 240))
    d = ImageDraw.Draw(im)
    d.ellipse((8, 8, S - 8, S - 8), outline=(200, 20, 25), width=70)
    d.text((c, c), "40", fill=(20, 20, 20), font=_font(210), anchor="mm")
    im.save(TEX_DIR / "sign_speed40.png")
    # no parking (VN style P.130)
    im = Image.new("RGB", (S, S), (20, 70, 170))
    d = ImageDraw.Draw(im)
    d.ellipse((8, 8, S - 8, S - 8), outline=(200, 20, 25), width=60)
    d.line((90, 90, S - 90, S - 90), fill=(200, 20, 25), width=60)
    im.save(TEX_DIR / "sign_noparking.png")
    # pedestrian crossing (blue square)
    im = Image.new("RGB", (S, S), (20, 80, 180))
    d = ImageDraw.Draw(im)
    d.rectangle((30, 30, S - 30, S - 30), outline=(240, 240, 240), width=14)
    d.polygon([(c, 80), (S - 90, S - 110), (90, S - 110)], fill=(240, 240, 240))
    d.ellipse((c - 22, 170, c + 22, 214), fill=(20, 20, 20))
    d.line((c, 214, c - 10, 300), fill=(20, 20, 20), width=18)
    d.line((c - 10, 300, c - 50, 370), fill=(20, 20, 20), width=16)
    d.line((c - 10, 300, c + 35, 370), fill=(20, 20, 20), width=16)
    d.line((c - 4, 240, c - 55, 280), fill=(20, 20, 20), width=14)
    d.line((c - 4, 240, c + 45, 275), fill=(20, 20, 20), width=14)
    for k in range(4):
        d.rectangle((110 + k * 80, S - 100, 150 + k * 80, S - 75), fill=(20, 20, 20))
    im.save(TEX_DIR / "sign_crossing.png")


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------
PALETTES = {
    "car_paint": [[0.92, 0.92, 0.92], [0.08, 0.08, 0.09], [0.62, 0.63, 0.66], [0.35, 0.36, 0.38],
                  [0.65, 0.07, 0.08], [0.10, 0.22, 0.50], [0.05, 0.10, 0.25], [0.78, 0.72, 0.60],
                  [0.95, 0.75, 0.10], [0.15, 0.35, 0.22], [0.85, 0.85, 0.80], [0.45, 0.10, 0.12]],
    "bus_paint": [[0.10, 0.55, 0.30], [0.85, 0.20, 0.15], [0.95, 0.80, 0.15], [0.15, 0.40, 0.75], [0.92, 0.92, 0.92]],
    "truck_paint": [[0.92, 0.92, 0.92], [0.15, 0.30, 0.70], [0.75, 0.12, 0.10], [0.20, 0.45, 0.25], [0.95, 0.65, 0.10]],
    "cargo": [[0.90, 0.90, 0.88], [0.75, 0.75, 0.74], [0.20, 0.35, 0.60], [0.85, 0.55, 0.15], [0.55, 0.20, 0.15]],
    "moto_paint": [[0.08, 0.08, 0.09], [0.70, 0.08, 0.10], [0.92, 0.92, 0.92], [0.15, 0.30, 0.70],
                   [0.62, 0.63, 0.66], [0.85, 0.60, 0.10], [0.30, 0.55, 0.65]],
    "bike_paint": [[0.08, 0.08, 0.09], [0.75, 0.10, 0.10], [0.15, 0.30, 0.70], [0.92, 0.92, 0.92], [0.20, 0.55, 0.30]],
    "shirt": "random",
    "pants": [[0.12, 0.15, 0.28], [0.08, 0.08, 0.09], [0.55, 0.48, 0.35], [0.35, 0.35, 0.37], [0.30, 0.38, 0.55]],
    "skin": [[0.93, 0.76, 0.64], [0.85, 0.66, 0.52], [0.72, 0.53, 0.40], [0.55, 0.38, 0.27], [0.40, 0.27, 0.19]],
    "hair": [[0.05, 0.04, 0.03], [0.20, 0.13, 0.08], [0.35, 0.25, 0.15], [0.10, 0.08, 0.06]],
    "helmet": [[0.92, 0.92, 0.92], [0.80, 0.12, 0.12], [0.12, 0.25, 0.65], [0.95, 0.75, 0.10], [0.08, 0.08, 0.09], [0.20, 0.55, 0.30]],
    "statue": [[0.55, 0.40, 0.22], [0.42, 0.30, 0.18], [0.80, 0.79, 0.76], [0.55, 0.56, 0.58], [0.30, 0.31, 0.33]],
    "plinth": [[0.62, 0.61, 0.58], [0.48, 0.47, 0.45], [0.70, 0.66, 0.58]],
}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    dl = json.loads(DL_INFO.read_text()) if DL_INFO.exists() else None      # tools/import_textures.py
    if dl:
        ground = {}
        for k, v in dl["ground"].items():                 # first texture of each role is the MTL default
            ground.setdefault(v["role"], (k, v))
        MAT["terrain"]["map_kd"] = "downloaded/" + ground["grass"][0]
        MAT["sidewalk"]["map_kd"] = "downloaded/" + ground["paving"][0]
        MAT["facade"]["map_kd"] = "downloaded/" + next(iter(dl["facades"]))
    print("textures ..." + (" (photographic base textures from assets/textures/downloaded)" if dl else ""))
    if dl:
        k, v = ground["asphalt"]
        tex_road(TEX_DIR / "road_4lane.png", TEX_DIR / "downloaded" / k, v["tile_m"])
    else:
        tex_road(TEX_DIR / "road_4lane.png")
    tex_sidewalk(TEX_DIR / "sidewalk_tiles.png")
    tex_grass(TEX_DIR / "grass.png")
    for k, (wall, frame, glass, style) in enumerate(FACADES):
        tex_facade(TEX_DIR / f"facade_{k + 1:02d}.png", wall, frame, glass, style, 100 + k)
    tex_signs()
    tex_bus_livery(TEX_DIR / "bus_livery.png")

    manifest = OrderedDict()

    def reg(key, mb, fmt, cls, materials=None, binary=True, **extra):
        path = MODEL_DIR / f"{key}.{fmt}"
        m = materials or mats()
        if fmt == "obj":
            mb.write_obj(path, m)
        else:
            mb.write_ply(path, m, binary=binary)
        lo, hi = mb.bounds()
        entry = {"file": path.name, "class": cls, "source": {"origin": "procedural", "tool": "tools/build_assets.py"},
                 "triangles": mb.triangle_count(),
                 "bounds_min": [round(float(v), 4) for v in lo], "bounds_max": [round(float(v), 4) for v in hi]}
        entry.update(extra)
        manifest[key] = entry
        print(f"  {path.name:28s} {mb.triangle_count():6d} tris  size {np.round(hi - lo, 2).tolist()}")

    print("models ...")
    reg("motorcycle_scooter", build_motorcycle(), "obj", "motorcycle", tints={"paint": "moto_paint"},
        seat=[0.0, 0.84, 0.22])
    ptints = {"shirt": "shirt", "pants": "pants", "skin": "skin", "hair": "hair"}
    reg("person_standing", build_person("person_standing", "standing").fit_ground(0.94), "obj", "person", tints=ptints,
        role="standing")
    reg("person_walking", build_person("person_walking", "walking").fit_ground(0.94), "obj", "person", tints=ptints,
        role="walking")
    reg("person_riding", build_person("person_riding", "riding").fit_ground(0.94, lift=False), "obj", "person",
        tints={"shirt": "shirt", "pants": "pants", "skin": "skin", "helmet": "helmet"}, role="rider")
    reg("traffic_light_overhead", build_traffic_light(), "obj", "traffic_light",
        part_labels={"pole_metal": "pole"},
        states={"red": "lamp_red", "yellow": "lamp_yellow", "green": "lamp_green"})
    for key, shape, tex, stype in (("sign_stop", "octagon", "sign_stop.png", "stop"),
                                   ("sign_speed40", "circle", "sign_speed40.png", "speed_limit_40"),
                                   ("sign_noparking", "circle", "sign_noparking.png", "no_parking"),
                                   ("sign_crossing", "square", "sign_crossing.png", "pedestrian_crossing")):
        mb, extra_mat = build_sign(key, shape, tex)
        reg(key, mb, "obj", "traffic_sign", materials=mats(extra_mat), part_labels={"pole_metal": "pole"}, sign_type=stype)
    reg("street_lamp", build_street_lamp(), "obj", "pole", light_offset=[-1.95, 7.9, 0.0])
    reg("bush_planter", build_bush(), "ply", "vegetation", binary=True, role="planter")
    if dl:   # photographic facades (tile = whole floors) and paving stones at their real size
        fac = {"downloaded/" + k: {"uv_scale": [round(1 / v["tile_m"][0], 6), round(1 / v["tile_m"][1], 6)],
                                   "facade_mode": "photo", "cells": v["cells"]} for k, v in dl["facades"].items()}
        first = next(iter(fac.values()))
        reg("building_block", build_unit_box("building_block", "facade"), "obj", "building",
            material_params={"facade": {"uv_mode": "world", "uv_scale": first["uv_scale"], "facade": True,
                                        "facade_mode": "photo", "cells": first["cells"]}},
            textures=list(fac), texture_params=fac)
        pav = {"downloaded/" + k: {"uv_scale": [round(1 / v["tile_m"], 6)] * 2} for k, v in dl["ground"].items()
               if v["role"] == "paving"}
        reg("sidewalk_block", build_unit_box("sidewalk_block", "sidewalk"), "obj", "sidewalk",
            material_params={"sidewalk": {"uv_mode": "world", "uv_scale": next(iter(pav.values()))["uv_scale"]}},
            textures=list(pav), texture_params=pav)
    else:
        reg("building_block", build_unit_box("building_block", "facade"), "obj", "building",
            material_params={"facade": {"uv_mode": "world", "uv_scale": [0.3333, 0.3125], "facade": True}},
            textures=[f"facade_{k + 1:02d}.png" for k in range(len(FACADES))])
        reg("sidewalk_block", build_unit_box("sidewalk_block", "sidewalk"), "obj", "sidewalk",
            material_params={"sidewalk": {"uv_mode": "world", "uv_scale": [0.5, 0.5]}})
    manifest["plinth"] = {"file": "sidewalk_block.obj", "class": "static", "role": "plinth",
                          "source": {"origin": "procedural", "tool": "tools/build_assets.py",
                                     "notes": "same file as sidewalk_block, used as the base of a statue"},
                          "triangles": 12, "bounds_min": [-0.5, 0.0, -0.5], "bounds_max": [0.5, 1.0, 0.5],
                          "material_params": {"sidewalk": {"uv_mode": "world", "uv_scale": [1.5, 1.5]}},
                          "tints": {"sidewalk": "plinth"}}
    if dl:
        k, v = ground["concrete"]
        manifest["plinth"]["material_params"]["sidewalk"]["uv_scale"] = [round(1 / v["tile_m"], 6)] * 2
        manifest["plinth"]["materials"] = {"sidewalk": {"map_kd": "downloaded/" + k}}
    reg("road_4lane", build_road(), "obj", "road")
    reg("crosswalk", build_crosswalk(), "obj", "road")
    grass_scale = round(1 / ground["grass"][1]["tile_m"], 6) if dl else 0.25
    reg("ground_plane", build_ground(), "obj", "terrain",
        material_params={"terrain": {"uv_mode": "world", "uv_scale": [grass_scale, grass_scale]}})

    # merge: procedural entries are rewritten, downloaded / hand-written entries are kept
    mpath = MODEL_DIR / "manifest.json"
    old = json.loads(mpath.read_text()) if mpath.exists() else {}
    models = OrderedDict(manifest)
    for key, entry in old.get("models", {}).items():
        if entry.get("source", {}).get("origin") != "procedural" and key not in models:
            models[key] = entry
    palettes = dict(old.get("palettes", {}))
    palettes.update(PALETTES)
    out = {"_comment": old.get("_comment", "Asset manifest: maps a model key to its file, semantic class and options."),
           "palettes": palettes, "models": models}
    mpath.write_text(dumps_compact(out) + "\n")
    print(f"wrote {len(manifest)} procedural models; manifest now lists {len(models)} models")


def dumps_compact(obj) -> str:
    """json.dumps with indentation, but lists of numbers kept on one line."""
    txt = json.dumps(obj, indent=2)
    return re.sub(r"\[\s*(-?[\d.e+-]+(?:,\s*-?[\d.e+-]+)*)\s*\]",
                  lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", txt)


if __name__ == "__main__":
    main()
