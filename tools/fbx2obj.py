#!/usr/bin/env python3
"""
fbx2obj.py - convert an Autodesk FBX 7.x file (binary or ASCII) to Wavefront OBJ + MTL.

  python tools/fbx2obj.py IN.fbx OUT.obj

UrbanSynth only loads .obj / .ply files (assignment rule).  Some downloads ship their full
model only as FBX (the Free3D "building" archive) or ship an OBJ that lost parts in export
(the Mercedes OBJ has no tyres, its FBX has them).  This converter, written with numpy and the
standard library only, turns the FBX into an OBJ that then goes through the normal loader.

What is read:
  * the node tree of binary FBX (7.0-7.7: 32/64-bit record headers, zlib-compressed arrays)
    or ASCII FBX (arrays given as "*N { a: ... }");
  * every Geometry (Mesh): Vertices, PolygonVertexIndex (a negative index -i-1 closes a polygon),
    LayerElementNormal / LayerElementUV (ByPolygonVertex | ByVertex | ByPolygon | AllSame,
    Direct | IndexToDirect) and LayerElementMaterial;
  * Models and their transforms: Lcl Translation / Rotation / Scaling, Pre- / PostRotation,
    rotation / scaling pivots and offsets, and the geometric (non-inherited) transform,
    composed along the parent chain given by the "OO" connections:
        W = W_parent * T * Roff * Rp * Rpre * R * Rpost^-1 * Rp^-1 * Soff * Sp * S * Sp^-1
    with R built from Euler angles in the model's rotation order (XYZ by default);
  * Materials (DiffuseColor / Diffuse, SpecularColor, Shininess, Opacity) and the file name
    of a texture connected to a material's diffuse colour.
Vertex positions and normals are written in the file's own units and axes; scale and up axis
are fixed afterwards by the manifest, like for any other downloaded model.
"""
from __future__ import annotations

import re
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Node:
    name: str
    props: list
    children: list = field(default_factory=list)

    def find(self, name):
        return next((c for c in self.children if c.name == name), None)

    def findall(self, name):
        return [c for c in self.children if c.name == name]


# ----------------------------------------------------------------------------------------------
# Binary FBX
# ----------------------------------------------------------------------------------------------
_ARR = {b"f": "<f4", b"d": "<f8", b"l": "<i8", b"i": "<i4", b"b": "?"}
_SCALAR = {b"Y": "<h", b"C": "?", b"I": "<i", b"F": "<f", b"D": "<d", b"L": "<q"}


def _read_binary(data: bytes) -> Node:
    version = struct.unpack_from("<I", data, 23)[0]
    wide = version >= 7500
    head = struct.Struct("<QQQB" if wide else "<IIIB")

    def prop(off):
        t = data[off:off + 1]
        off += 1
        if t in _SCALAR:
            fmt = _SCALAR[t]
            return struct.unpack_from(fmt, data, off)[0], off + struct.calcsize(fmt)
        if t in _ARR:
            n, enc, clen = struct.unpack_from("<III", data, off)
            off += 12
            raw = data[off:off + clen]
            if enc == 1:
                raw = zlib.decompress(raw)
            return np.frombuffer(raw, _ARR[t], count=n).copy(), off + clen
        if t in (b"S", b"R"):
            n = struct.unpack_from("<I", data, off)[0]
            raw = data[off + 4:off + 4 + n]
            return (raw.decode("utf-8", "replace") if t == b"S" else raw), off + 4 + n
        raise ValueError(f"unknown FBX property type {t!r} at {off}")

    def node(off):
        end, nprops, _plen, nlen = head.unpack_from(data, off)
        if end == 0:
            return None, off + head.size
        off += head.size
        name = data[off:off + nlen].decode("ascii", "replace")
        off += nlen
        props = []
        for _ in range(nprops):
            v, off = prop(off)
            props.append(v)
        n = Node(name, props)
        while off < end:
            child, off = node(off)
            if child is None:
                break
            n.children.append(child)
        return n, end

    root, off = Node("", []), 27
    while off < len(data) - head.size:
        n, off = node(off)
        if n is None:
            break
        root.children.append(n)
    return root


# ----------------------------------------------------------------------------------------------
# ASCII FBX
# ----------------------------------------------------------------------------------------------
_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$")
_VAL = re.compile(r'\s*("[^"]*"|[^,"]+)')


def _values(s: str) -> list:
    out = []
    for tok in _VAL.findall(s):                     # group 1: a quoted string or a bare value
        tok = tok.strip()
        if not tok:
            continue
        if tok.startswith('"'):
            out.append(tok[1:-1])
            continue
        try:
            out.append(int(tok))
        except ValueError:
            try:
                out.append(float(tok))
            except ValueError:
                out.append(tok)
    return out


def _read_ascii(text: str) -> Node:
    root = Node("", [])
    stack, cur = [root], None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("}"):
            if len(stack) > 1:
                stack.pop()
            cur = None
            continue
        m = _KEY.match(line)
        if m:
            rest = m.group(2).rstrip()
            opens = rest.endswith("{")
            node = Node(m.group(1), _values(rest[:-1] if opens else rest))
            stack[-1].children.append(node)
            cur = node
            if opens:
                stack.append(node)
        elif cur is not None:                       # array values continued on the next line
            cur.props.extend(_values(line))
    return root


def read_fbx(path: Path) -> Node:
    data = path.read_bytes()
    if data.startswith(b"Kaydara FBX Binary"):
        return _read_binary(data)
    return _read_ascii(data.decode("utf-8", "replace"))


# ----------------------------------------------------------------------------------------------
# Scene interpretation
# ----------------------------------------------------------------------------------------------
def arr(node: Node | None, dtype=float) -> np.ndarray:
    if node is None:
        return np.zeros(0, dtype)
    a = node.find("a")
    if a is not None:
        return np.asarray(a.props, dtype)
    if node.props and isinstance(node.props[0], np.ndarray):
        return node.props[0].astype(dtype)
    return np.asarray([p for p in node.props if isinstance(p, (int, float))], dtype)


def text(node: Node | None, default="") -> str:
    if node is None or not node.props:
        return default
    v = node.props[0]
    return v.decode() if isinstance(v, bytes) else str(v)


def obj_name(s) -> str:
    s = s.decode("utf-8", "replace") if isinstance(s, bytes) else str(s)
    if "\x00\x01" in s:                         # binary: "Name\x00\x01Class"
        return s.split("\x00\x01")[0]
    return s.split("::", 1)[1] if "::" in s else s


def props70(node: Node) -> dict:
    out = {}
    p70 = node.find("Properties70")
    for p in (p70.findall("P") if p70 else []):
        if p.props:
            out[str(p.props[0])] = p.props[4:]
    return out


def _euler(deg, order=0) -> np.ndarray:
    x, y, z = np.radians(np.asarray(deg, float)[:3])
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    seq = {0: "xyz", 1: "xzy", 2: "yzx", 3: "yxz", 4: "zxy", 5: "zyx"}.get(int(order), "xyz")
    R = np.eye(3)
    for a in seq:                                # first axis applied first
        R = {"x": Rx, "y": Ry, "z": Rz}[a] @ R
    M = np.eye(4)
    M[:3, :3] = R
    return M


def _T(v) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = np.asarray(v, float)[:3]
    return M


def _S(v) -> np.ndarray:
    return np.diag(list(np.asarray(v, float)[:3]) + [1.0])


def local_matrix(p: dict) -> tuple[np.ndarray, np.ndarray]:
    g = lambda k, d: p.get(k, d)[:3] if len(p.get(k, [])) >= 3 else d
    order = p.get("RotationOrder", [0])[0] if p.get("RotationOrder") else 0
    T, R = _T(g("Lcl Translation", [0, 0, 0])), _euler(g("Lcl Rotation", [0, 0, 0]), order)
    S = _S(g("Lcl Scaling", [1, 1, 1]))
    Rpre, Rpost = _euler(g("PreRotation", [0, 0, 0])), _euler(g("PostRotation", [0, 0, 0]))
    Roff, Rp = _T(g("RotationOffset", [0, 0, 0])), _T(g("RotationPivot", [0, 0, 0]))
    Soff, Sp = _T(g("ScalingOffset", [0, 0, 0])), _T(g("ScalingPivot", [0, 0, 0]))
    L = T @ Roff @ Rp @ Rpre @ R @ np.linalg.inv(Rpost) @ np.linalg.inv(Rp) @ Soff @ Sp @ S @ np.linalg.inv(Sp)
    G = _T(g("GeometricTranslation", [0, 0, 0])) @ _euler(g("GeometricRotation", [0, 0, 0])) @ \
        _S(g("GeometricScaling", [1, 1, 1]))
    return L, G


def layer(geo: Node, name: str, data_key: str, index_key: str, n_poly_vert: int, poly_of_pv: np.ndarray,
          vert_of_pv: np.ndarray, width: int) -> np.ndarray | None:
    """Per-polygon-vertex values of a layer element, or None."""
    el = geo.find(name)
    if el is None:
        return None
    vals = arr(el.find(data_key)).reshape(-1, width)
    if not len(vals):
        return None
    mapping = text(el.find("MappingInformationType"), "ByPolygonVertex")
    ref = text(el.find("ReferenceInformationType"), "Direct")
    if mapping == "ByPolygonVertex":
        idx = np.arange(n_poly_vert)
    elif mapping in ("ByVertice", "ByVertex", "ByControlPoint"):
        idx = vert_of_pv
    elif mapping == "ByPolygon":
        idx = poly_of_pv
    else:                                        # AllSame
        idx = np.zeros(n_poly_vert, int)
    if ref == "IndexToDirect":
        ii = arr(el.find(index_key), np.int64)
        idx = ii[idx] if len(ii) else idx
    return vals[np.clip(idx, 0, len(vals) - 1)]


def convert(src: Path, dst: Path) -> dict:
    root = read_fbx(src)
    objects = root.find("Objects")
    conns = root.find("Connections")
    nodes = {}
    for n in objects.children:
        if n.props:
            nodes[n.props[0]] = n
    parent, children_of, op = {}, {}, []
    for c in (conns.findall("C") if conns else []):
        kind = str(c.props[0])
        a, b = c.props[1], c.props[2]
        if kind == "OO":
            children_of.setdefault(b, []).append(a)
            if a in nodes and nodes[a].name == "Model" and (b == 0 or (b in nodes and nodes[b].name == "Model")):
                parent[a] = b
        elif kind == "OP":
            op.append((a, b, str(c.props[3]) if len(c.props) > 3 else ""))

    world_cache = {}

    def world(mid):
        if mid in world_cache:
            return world_cache[mid]
        L, _ = local_matrix(props70(nodes[mid]))
        p = parent.get(mid)
        W = (world(p) if p in nodes and nodes[p].name == "Model" else np.eye(4)) @ L
        world_cache[mid] = W
        return W

    # materials and their diffuse textures
    tex_of = {}
    for a, b, prop in op:
        if a in nodes and nodes[a].name == "Texture" and "Diffuse" in prop:
            t = nodes[a]
            fn = text(t.find("RelativeFilename")) or text(t.find("FileName"))
            tex_of[b] = Path(fn.replace("\\", "/")).name if fn else None
    mats, used_names = {}, set()
    for mid, n in nodes.items():
        if n.name == "Material":
            p = props70(n)
            kd = p.get("DiffuseColor") or p.get("Diffuse") or [0.8, 0.8, 0.8]
            ks = p.get("SpecularColor") or p.get("Specular") or [0.2, 0.2, 0.2]
            kd_f = float((p.get("DiffuseFactor") or [1.0])[0])
            ks_f = float((p.get("SpecularFactor") or [1.0])[0])
            name = obj_name(n.props[1]) or "material"
            if name in used_names:                       # distinct materials sharing a name
                name = f"{name}_{mid}"
            used_names.add(name)
            mats[mid] = {"name": name, "kd": [float(v) * kd_f for v in kd[:3]], "ks": [float(v) * ks_f for v in ks[:3]],
                         "ns": float((p.get("Shininess") or p.get("ShininessExponent") or [20])[0]),
                         "d": float((p.get("Opacity") or [1.0])[0]), "map": tex_of.get(mid)}

    out_v, out_vt, out_vn, lines = [], [], [], []
    nv = nvt = nvn = 0
    stats = {"meshes": 0, "polygons": 0, "vertices": 0, "instances": 0, "mirrored": 0}
    for gid, geo in nodes.items():
        if geo.name != "Geometry" or str(geo.props[2] if len(geo.props) > 2 else "") != "Mesh":
            continue
        owners = [b for b, kids in children_of.items() if gid in kids and b in nodes and nodes[b].name == "Model"]
        V = arr(geo.find("Vertices")).reshape(-1, 3)
        PVI = arr(geo.find("PolygonVertexIndex"), np.int64)
        if not owners or not len(V) or not len(PVI):
            continue
        ends = PVI < 0
        vert_of_pv = np.where(ends, -PVI - 1, PVI)
        poly_of_pv = np.concatenate([[0], np.cumsum(ends)[:-1]])
        n_pv = len(PVI)
        N = layer(geo, "LayerElementNormal", "Normals", "NormalsIndex", n_pv, poly_of_pv, vert_of_pv, 3)
        UV = layer(geo, "LayerElementUV", "UV", "UVIndex", n_pv, poly_of_pv, vert_of_pv, 2)
        mat_el = geo.find("LayerElementMaterial")
        pm = arr(mat_el.find("Materials"), np.int64) if mat_el is not None else np.zeros(0, np.int64)
        if not len(pm):
            pm = np.zeros(1, np.int64)
        if mat_el is not None and text(mat_el.find("MappingInformationType")) == "AllSame":
            pm = pm[:1]                                  # one index for every polygon
        stop = np.flatnonzero(ends) + 1
        start = np.concatenate([[0], stop[:-1]])
        uv_idx = None
        if UV is not None:                               # de-duplicate per-corner UVs (OBJ indexes them)
            uq, uv_idx = np.unique(np.round(UV, 6), axis=0, return_inverse=True)
        for mid in owners:                               # a geometry shared by several models = instances
            _, G = local_matrix(props70(nodes[mid]))
            W = world(mid) @ G
            M3 = W[:3, :3]
            Nm = np.linalg.pinv(M3).T                    # pinv: a zero scale must not crash the conversion
            flip = np.linalg.det(M3) < 0                 # mirrored: reverse the winding to match the normals
            model_mats = [mats[c] for c in children_of.get(mid, []) if c in mats]
            lines.append(f"o {obj_name(nodes[mid].props[1])}")
            out_v.append((np.c_[V, np.ones(len(V))] @ W.T)[:, :3])
            n_idx = None
            if UV is not None:
                out_vt.append(uq)
            if N is not None:
                Nw = N @ Nm.T
                Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
                nq, n_idx = np.unique(np.round(Nw, 5), axis=0, return_inverse=True)
                out_vn.append(nq)
            cur_mat = None
            for p_i, (s0, e0) in enumerate(zip(start, stop)):
                m = (model_mats[int(pm[min(p_i, len(pm) - 1)]) % len(model_mats)]["name"]
                     if model_mats else "default")
                if m != cur_mat:
                    lines.append(f"usemtl {m}")
                    cur_mat = m
                corners = []
                for k in (range(e0 - 1, s0 - 1, -1) if flip else range(s0, e0)):
                    v = nv + vert_of_pv[k] + 1
                    t = f"{nvt + uv_idx[k] + 1}" if UV is not None else ""
                    n = f"{nvn + n_idx[k] + 1}" if N is not None else ""
                    corners.append(f"{v}/{t}/{n}" if (t or n) else f"{v}")
                lines.append("f " + " ".join(corners))
            nv += len(V)
            nvt += len(uq) if UV is not None else 0
            nvn += len(out_vn[-1]) if N is not None else 0
            stats["instances"] += 1
            stats["mirrored"] += int(flip)
            stats["polygons"] += len(start)
            stats["vertices"] += len(V)
        stats["meshes"] += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    mtl = dst.with_suffix(".mtl")
    with open(mtl, "w") as f:
        f.write(f"# converted from {src.name} by tools/fbx2obj.py\n")
        for m in {m["name"]: m for m in mats.values()}.values():
            f.write(f"\nnewmtl {m['name']}\nKd {m['kd'][0]:.4f} {m['kd'][1]:.4f} {m['kd'][2]:.4f}\n"
                    f"Ks {m['ks'][0]:.4f} {m['ks'][1]:.4f} {m['ks'][2]:.4f}\nNs {m['ns']:.1f}\nd {m['d']:.3f}\n")
            if m["map"]:
                f.write(f"map_Kd {m['map']}\n")
    with open(dst, "w") as f:
        f.write(f"# converted from {src.name} by tools/fbx2obj.py: {stats}\nmtllib {mtl.name}\n")
        for a in out_v:
            np.savetxt(f, a, fmt="v %.6f %.6f %.6f")
        for a in out_vt:
            np.savetxt(f, a, fmt="vt %.6f %.6f")
        for a in out_vn:
            np.savetxt(f, a, fmt="vn %.5f %.5f %.5f")
        f.write("\n".join(lines) + "\n")
    stats["materials"] = len(mats)
    return stats


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(convert(Path(sys.argv[1]), Path(sys.argv[2])))
