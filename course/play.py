"""Play a hole: the caddie plans each stroke, an executor swings (live Isaac in scripts/play_shot.py, a stub in tests), the
ball flies, bounces and rolls on the hole's surfaces, and putts come from the distance left (putting.py)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from flight import ball as flight_ball
from flight.ground import FAIRWAY as FAIRWAY_GROUND
from flight.ground import GREEN as GREEN_GROUND
from flight.ground import ROUGH as ROUGH_GROUND
from flight.ground import trajectory

from .hole import FAIRWAY, GREEN, OB, ROUGH, SURFACES, TEE, Hole
from .putting import Putter

BAG = Path(__file__).resolve().parents[1] / "envs" / "golf" / "bag.json"
GROUND = [ROUGH_GROUND, ROUGH_GROUND, FAIRWAY_GROUND, GREEN_GROUND, FAIRWAY_GROUND]  # by hole surface code, OB rolls like rough
LIE = {ROUGH: (0.92, 0.6)}  # ball speed and spin kept from the rough: assumed (a flier: less spin, a little less speed)
FRINGE = 1  # [m] (~1 yard) of fairway around the green
FRINGE_PUTT = 1.2 # putting from fringe is treated as longer
FULL = ("5iron", "6iron", "7iron", "8iron", "9iron", "pw", "gw", "sw", "lw") # our bag of clubs


@dataclass
class Plan:
    kind: str                 # "full" | "partial" | "putt"
    club: str                 # bag key ("driver", "7iron", "sw_partial", "putter")
    aim_deg: float = 0.0      # heading on the hole, + = right of its +y
    cmd: float | None = None  # partial shots: the policy's command (carry or backswing [m], bag sw_partial "command")
    carry: float | None = None  # partial shots: the carry it is meant to fly [m]


@dataclass
class Stroke:
    n: int
    lie: str
    start: list
    plan: dict
    rest: list
    surface: str
    carry: float = 0.0
    path: list = field(default_factory=list)  # hole-frame (x, y, z)
    dt: float = 0.05
    putts: int = 0
    penalty: int = 0


def fly_on_hole(hole: Hole, launch, ball, aim_deg: float, lie: int) -> dict:
    """A launch (flight frame: velocity, spin, ball height) from ball, aimed aim_deg: path to rest on the hole's surfaces."""
    launch = np.asarray(launch, dtype=float)
    k_speed, k_spin = LIE.get(lie, (1.0, 1.0))
    vel, spin, z0 = launch[None, :3] * k_speed, launch[None, 3:6] * k_spin, float(launch[6])

    def at(p):
        return hole.surface_at(hole.to_hole(p, ball, aim_deg))

    path, dt, times = trajectory(vel, spin, z0, course=(GROUND, at))
    land = flight_ball.fly(vel, spin, z0=z0)["land_pos"][0, :2]
    rest = hole.to_hole(path[-1:, :2], ball, aim_deg)[0]
    xy = hole.to_hole(path[:, :2], ball, aim_deg)
    return {"path_local": path, "path": np.column_stack([xy, path[:, 2]]), "dt": dt, "times": times, "rest": rest,
            "surface": int(hole.surface_at(rest[None])[0]), "carry": float(np.linalg.norm(land))}


def launch_for(carry: float, angle: float = 25.0, rpm: float = 6000.0, azimuth: float = 0.0) -> np.ndarray:
    """A launch (flight frame: velocity, spin, ball height 0), for tests and play_hole.py --dry."""
    lo, hi = 1.0, 90.0
    for _ in range(40):
        v = 0.5 * (lo + hi)
        vel = flight_ball.launch_vector(np.array([v]), np.array([angle]), np.array([azimuth]))
        spin = flight_ball.spin_vector(np.array([rpm]), np.array([0.0]), vel)
        lo, hi = (v, hi) if flight_ball.fly(vel, spin)["carry"][0] < carry else (lo, v)
    return np.concatenate([vel[0], spin[0], [0.0]])


def heading(a, b) -> float:
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    return float(np.degrees(np.arctan2(d[0], d[1])))


class Caddie:
    """Club and aim from the bag table. For now always driver off the tee, the nearest full club by mean total, the partial wedge inside its
    range, aim corrected for each club's mean miss."""

    def __init__(self, hole: Hole, bag: dict | None = None):
        self.hole = hole
        self.bag = bag if bag is not None else json.loads(BAG.read_text())
        self.partial = self.bag.get("sw_partial", {}).get("cmds")  # command -> carry, total, side
        if self.partial:  # interp needs rising carries and totals: stop where a longer command stops flying further
            keep = [self.partial[0]]
            for r in self.partial[1:]:
                if r["carry"] > keep[-1]["carry"] and r["total"] > keep[-1]["total"]:
                    keep.append(r)
                else:
                    break
            self.partial = keep

    def _aim(self, ball, target, row) -> float:
        return heading(ball, target) - float(np.degrees(np.arctan2(row["side"], max(row["total"], 1.0))))

    def plan(self, ball, lie: int) -> Plan:
        pin = self.hole.pin
        dist = float(np.linalg.norm(pin - ball))
        if lie == GREEN or (lie == FAIRWAY and self.hole.green_dist(ball[None])[0] <= FRINGE):
            return Plan("putt", "putter", heading(ball, pin))
        need = dist / (LIE.get(lie, (1.0, 1.0))[0])  # club up from the rough
        drv = self.bag.get("driver")
        if lie == TEE and drv and self.hole.par >= 4 and dist > 1.2 * drv["total"]:
            target = ball + (pin - ball) / dist * drv["total"]
            return Plan("full", "driver", self._aim(ball, target, drv))
        if self.partial and need <= self.partial[-1]["total"]:
            rows = self.partial
            totals, carries, cmds = (np.array([r[k] for r in rows]) for k in ("total", "carry", "cmd"))
            carry_need = need - float(np.interp(need, totals, totals - carries))  # less the roll it expects
            cmd = float(np.interp(carry_need, carries, cmds))
            row = {"side": float(np.interp(need, totals, [r["side"] for r in rows])), "total": need}
            return Plan("partial", "sw_partial", self._aim(ball, pin, row), cmd, carry_need)
        clubs = [c for c in FULL if c in self.bag]
        club = min(clubs, key=lambda c: abs(self.bag[c]["total"] - need))
        return Plan("full", club, self._aim(ball, pin, self.bag[club]))


def play_hole(hole: Hole, caddie: Caddie, execute, putter: Putter, rng: np.random.Generator, max_strokes: int = 10):
    """execute(plan, ball, lie), then launch (7,) or None for a whiff. Return the strokes and the score"""
    ball, lie, score, strokes = hole.tee.copy(), TEE, 0, []
    while score < max_strokes:
        plan = caddie.plan(ball, lie)
        if plan.kind == "putt":
            d = float(np.linalg.norm(hole.pin - ball)) * (FRINGE_PUTT if lie != GREEN else 1.0)
            n = putter.sample(d, rng)
            strokes.append(Stroke(score + 1, SURFACES[lie], ball.tolist(), asdict(plan), hole.pin.tolist(), "hole", putts=n))
            score += n
            break
        launch = execute(plan, ball, lie)
        score += 1
        if launch is None:  # whiff counts
            strokes.append(Stroke(score, SURFACES[lie], ball.tolist(), asdict(plan), ball.tolist(), SURFACES[lie]))
            continue
        shot = fly_on_hole(hole, launch, ball, plan.aim_deg, lie)
        st = Stroke(score, SURFACES[lie], ball.tolist(), asdict(plan), shot["rest"].tolist(), SURFACES[shot["surface"]],
                    shot["carry"], shot["path"].round(2).tolist(), shot["dt"])
        if shot["surface"] == OB:  # stroke and distance, rehit from same spot for now
            st.penalty = 1
            score += 1
        else:
            ball, lie = shot["rest"], shot["surface"]
        strokes.append(st)
    return strokes, min(score, max_strokes)
