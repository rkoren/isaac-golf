"""A hole on flat ground with surfaces"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HOLES = Path(__file__).with_name("holes")
SURFACES = ("ob", "rough", "fairway", "green", "tee")
OB, ROUGH, FAIRWAY, GREEN, TEE = range(5)


def _shape(s: dict, n: int = 48) -> np.ndarray:
    if "ellipse" in s:
        cx, cy, rx, ry = s["ellipse"]
        a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        return np.column_stack([cx + rx * np.cos(a), cy + ry * np.sin(a)])
    return np.asarray(s["poly"], dtype=float)


def inside(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd ray casting: (N, 2) points in an (M, 2) polygon."""
    x, y = pts[:, :1], pts[:, 1:2]
    a, b = poly, np.roll(poly, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    t = (y - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])
    return (crosses & (x < a[:, 0] + t * (b[:, 0] - a[:, 0]))).sum(-1) % 2 == 1


def edge_dist(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance from each point to a boundary"""
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = (((pts[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1).clip(1e-12)).clip(0.0, 1.0)
    return np.linalg.norm(pts[:, None] - (a + t[..., None] * ab), axis=-1).min(-1)


@dataclass
class Hole:
    name: str
    par: int
    tee: np.ndarray
    pin: np.ndarray
    shapes: dict  # surface name -> list of (M, 2) polygons, "in_bounds" too

    @classmethod
    def load(cls, path: str | Path) -> Hole:
        p = Path(path)
        if not p.exists():
            p = HOLES / f"{path}.json"
        d = json.loads(p.read_text())
        shapes = {k: [_shape(s) for s in d[k]] for k in ("in_bounds", "fairway", "green", "tee_box")}
        return cls(d["name"], d["par"], np.asarray(d["tee"], float), np.asarray(d["pin"], float), shapes)

    def surface_at(self, pts) -> np.ndarray:
        """Surface code (SURFACES) at each (N, 2) point"""
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        code = np.full(len(pts), OB)
        for key, c in (("in_bounds", ROUGH), ("fairway", FAIRWAY), ("green", GREEN), ("tee_box", TEE)):
            for poly in self.shapes[key]:
                code[inside(pts, poly)] = c
        return code

    def green_dist(self, pts) -> np.ndarray:
        """Distance to the green's edge (0 on the green)"""
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        d = np.min([edge_dist(pts, g) for g in self.shapes["green"]], axis=0)
        on = np.any([inside(pts, g) for g in self.shapes["green"]], axis=0)
        return np.where(on, 0.0, d)

    def to_local(self, pts, ball, aim_deg: float) -> np.ndarray:
        """Hole points into a golfer's frame at the ball: x right of the aim, y along it"""
        a = np.radians(aim_deg)
        fwd, right = np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)])
        d = np.atleast_2d(np.asarray(pts, dtype=float)) - np.asarray(ball, dtype=float)
        return np.column_stack([d @ right, d @ fwd])

    def to_hole(self, local, ball, aim_deg: float) -> np.ndarray:
        """The inverse of to_local"""
        a = np.radians(aim_deg)
        fwd, right = np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)])
        local = np.atleast_2d(np.asarray(local, dtype=float))
        return np.asarray(ball, dtype=float) + local[:, :1] * right + local[:, 1:2] * fwd


def triangulate(poly) -> list[tuple[int, int, int]]:
    """Ear clipping: counter-clockwise triangles of a polygon"""
    p = np.asarray(poly, dtype=float)
    idx = list(range(len(p)))
    x, y = p[:, 0], p[:, 1]
    if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0:
        idx.reverse()

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    tris = []
    while len(idx) > 3:
        for i in range(len(idx)):
            a, b, c = idx[i - 1], idx[i], idx[(i + 1) % len(idx)]
            if cross(p[a], p[b], p[c]) <= 0:
                continue  # reflex corner
            if any(cross(p[a], p[b], p[j]) >= 0 and cross(p[b], p[c], p[j]) >= 0 and cross(p[c], p[a], p[j]) >= 0
                   for j in idx if j not in (a, b, c)):
                continue  # another vertex inside the ear
            tris.append((a, b, c))
            idx.pop(i)
            break
        else:
            break  # degenerate polygon
    tris.append(tuple(idx[:3]))
    return tris
