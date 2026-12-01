"""Putts to hole out from the ball's distance to the hole: one-, two- or three-putt probabilities by skill"""

from __future__ import annotations

from math import atan, degrees, erf, exp, log, sqrt

import numpy as np

YD = 1.09361  # m -> yd
FT = 3.28084  # m -> ft
HOLE_R = 2.125 / 36.0  # [yd]
T, H = 0.5, 2.0 / 3.0  # [yd] aim past the hole, the furthest past that still drops
SIGMA_A, SIGMA_D = 1.46, 0.057
SKILLS = {"tour": (8.0, 33.0), "am80": (5.8, 25.0), "am90": (5.0, 19.0), "am110": (3.8, 12.0)}


def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _one_putt(d_yd: float, k: float) -> float:
    if d_yd <= HOLE_R:
        return 1.0
    sa, sd = SIGMA_A * k, SIGMA_D * k * (d_yd + T)
    return (2.0 * _phi(degrees(atan(HOLE_R / d_yd)) / sa) - 1.0) * (_phi((H - T) / sd) - _phi(-T / sd))


def _solve(f, lo: float, hi: float) -> float:
    """Bisection for f(x) = 0 with f(lo), f(hi) of opposite signs"""
    flo = f(lo)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (f(mid) > 0) == (flo > 0):
            lo, flo = mid, f(mid)
        else:
            hi = mid
    return 0.5 * (lo + hi)


class Putter:
    """Putting skill with distances (m)"""

    def __init__(self, skill: str = "am90"):
        d50, d2 = SKILLS[skill]
        self.skill = skill
        self.k = _solve(lambda k: _one_putt(d50 / 3.0, k) - 0.5, 0.2, 5.0)
        k_tour = _solve(lambda k: _one_putt(8.0 / 3.0, k) - 0.5, 0.2, 5.0)
        p33 = _one_putt(11.0, k_tour)
        self.a1 = (log(1.0 / 0.10 - 1.0) - log(1.0 / p33 - 1.0)) / log(40.0 / 33.0)  # per log ft
        p_d2 = _one_putt(d2 / 3.0, self.k)
        self.a0 = log(1.0 / p_d2 - 1.0) - self.a1 * log(d2)

    def one(self, d_m: float) -> float:
        return _one_putt(d_m * YD, self.k)

    def three(self, d_m: float) -> float:
        p3 = 1.0 / (1.0 + exp(self.a0 + self.a1 * log(max(d_m * FT, 0.1))))
        return min(p3, 1.0 - self.one(d_m))

    def expected(self, d_m: float) -> float:
        p1, p3 = self.one(d_m), self.three(d_m)
        return p1 + 2.0 * (1.0 - p1 - p3) + 3.0 * p3

    def sample(self, d_m: float, rng: np.random.Generator) -> int:
        u = rng.random()
        p1, p3 = self.one(d_m), self.three(d_m)
        return 1 if u < p1 else 3 if u > 1.0 - p3 else 2
