"""Doodle Buddy's brain: a nearest-neighbour sketch recogniser (in the spirit of the "$1 recogniser").

A drawing is a list of (x, y) points. To compare two drawings fairly:
  1. resample   → exactly N points, evenly spaced along the stroke (drawing speed stops mattering)
  2. normalise  → move the centre to (0, 0) and scale the bigger side to 1 (position and size stop mattering)
  3. compare    → mean distance between matching points, plus (weighted by DIR_WEIGHT) the mean
                  difference in stroke *direction* at those points – this is what tells a wobbly
                  square (straight edges, sharp corners) from a circle (smooth, constant turning).
                  For closed shapes the user can start anywhere and go either way round, so we take
                  the minimum over every start point and both directions ("start-point invariance").
The guess is the label of the closest stored example (1-nearest neighbour).
"""
from __future__ import annotations

import math
import random

import numpy as np

N = 32
SHAPES = ["circle", "square", "triangle", "star", "heart", "lightning"]
CLOSED = {"circle", "square", "triangle", "star", "heart"}


# ------------------------------------------------------------------ preprocessing
def resample(points, n: int = N) -> np.ndarray:
    pts = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] == 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])], axis=1)


def normalise(pts: np.ndarray) -> np.ndarray:
    pts = pts - pts.mean(axis=0)
    span = (pts.max(axis=0) - pts.min(axis=0)).max()
    return pts / span if span > 0 else pts


def prepare(points) -> np.ndarray:
    return normalise(resample(points))


# ------------------------------------------------------------------ distance + classifier
DIR_WEIGHT = 1.5    # middle of the 1–5 plateau on the validation set (see train.py)


def directions(pts: np.ndarray) -> np.ndarray:
    """Unit tangent at each point (central differences)."""
    d = np.gradient(pts, axis=0)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return d / np.where(n == 0, 1, n)


def _variants(b: np.ndarray, invariant: bool) -> np.ndarray:
    """All start points × both directions of b, shape (V, N, 2)."""
    if not invariant:
        return b[None]
    idx = (np.arange(len(b))[:, None] + np.arange(len(b))[None, :]) % len(b)
    return np.concatenate([b[idx], b[::-1][idx]])


def distance(a: np.ndarray, b: np.ndarray, invariant: bool = True, dir_weight: float | None = None) -> float:
    """Shape distance; with `invariant`, minimised over start point and direction (vectorised)."""
    w = DIR_WEIGHT if dir_weight is None else dir_weight
    vb = _variants(b, invariant)
    pos = np.linalg.norm(vb - a[None], axis=2).mean(axis=1)
    if w:
        da = directions(a)
        db = np.stack([directions(v) for v in vb])
        cos = np.clip((db * da[None]).sum(axis=2), -1, 1)
        pos = pos + w * np.arccos(cos).mean(axis=1) / np.pi
    return float(pos.min())


class Recogniser:
    def __init__(self, invariant: bool = True, dir_weight: float | None = None):
        self.invariant = invariant
        self.dir_weight = dir_weight
        self.templates: list[tuple[str, np.ndarray]] = []

    def add(self, label: str, points) -> None:
        self.templates.append((label, prepare(points)))

    def scores(self, points) -> dict:
        """Best (smallest) distance per label → turned into soft 'confidence' scores."""
        q = prepare(points)
        best = {}
        for label, t in self.templates:
            d = distance(q, t, self.invariant, self.dir_weight)
            best[label] = min(best.get(label, math.inf), d)
        sim = {k: math.exp(-v / 0.08) for k, v in best.items()}
        z = sum(sim.values())
        return {k: v / z for k, v in sorted(sim.items(), key=lambda kv: -kv[1])}

    def predict(self, points) -> str:
        return next(iter(self.scores(points)))


# ------------------------------------------------------------------ synthetic doodles
def _outline(shape: str, rng: random.Random) -> list:
    if shape == "circle":
        return [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 40)]
    if shape == "square":
        return [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
    if shape == "triangle":
        return [(0, -1), (1, 0.8), (-1, 0.8), (0, -1)]
    if shape == "star":
        pts = []
        for i in range(11):
            r = 1 if i % 2 == 0 else 0.42
            a = -math.pi / 2 + i * math.pi / 5
            pts.append((r * math.cos(a), r * math.sin(a)))
        return pts
    if shape == "heart":
        ts = np.linspace(0, 2 * math.pi, 50)
        return [(16 * math.sin(t) ** 3 / 16, -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)) / 16) for t in ts]
    if shape == "lightning":
        return [(0.3, -1), (-0.4, 0.05), (0.35, 0.05), (-0.3, 1)]
    raise ValueError(shape)


def _densify(pts, per_unit: int = 40):
    out = []
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) * per_unit))
        out += [(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n) for k in range(n)]
    out.append(pts[-1])
    return out


def make_doodle(shape: str, rng: random.Random, wobble: float = 0.04) -> list:
    """A hand-drawn-ish doodle: random start point and direction (closed shapes), stretch,
    slight rotation, smooth wobble, a small overshoot, and random size/position."""
    pts = _outline(shape, rng)
    if shape in CLOSED:
        ring = pts[:-1]
        s = rng.randrange(len(ring))
        ring = ring[s:] + ring[:s]
        if rng.random() < 0.5:
            ring = ring[::-1]
        pts = ring + [ring[0]]
    pts = np.array(_densify(pts))
    pts = pts * np.array([rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)])
    a = math.radians(rng.uniform(-12, 12))
    pts = pts @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    phase = rng.uniform(0, 6.28)
    k = np.arange(len(pts))[:, None]
    pts = pts + wobble * np.hstack([np.sin(k / 6 + phase), np.cos(k / 7 + phase)]) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, wobble / 3, pts.shape)
    if shape in CLOSED and rng.random() < 0.6:                      # overshoot past the start
        pts = np.vstack([pts, pts[1 : max(2, len(pts) // 12)]])
    return (pts * rng.uniform(40, 120) + rng.uniform(100, 300)).tolist()
