"""Clubs scaled to ~1.6 m golfer"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

ADDRESS_DIR = Path(__file__).with_name("address")
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"


@dataclass(frozen=True)
class Club:
    grip: float                        # [m] head centre to the lead hand
    shaft_deg: float                   # shaft angle from vertical at address
    head_z: float                      # [m] head centre height at address
    hand_x: float                      # [m] lead hand in front of the ankles
    stance: float                      # [m] ankle to ankle
    head_size: tuple[float, float, float]  # [m] collider: face normal, toe-heel, height
    mass: float                        # [kg]
    loft_deg: float                    # loft for launch angle and spin (flight/)
    smash_max: float                   # ball speed / head speed, dead centre
    look: str                          # "driver" | "iron"
    tee: bool                          # False: the ball rests on the ground (analytic turf)
    trackman: str                      # row of flight/data.py whose spin rate this club's is calibrated on
    sweet_toe: float = 0.022           # [m] smash falloff toe-heel
    sweet_high: float = 0.011          # [m] smash falloff up-down
    body: str | None = None            # asset and address borrowed from this key (same-length irons)


CLUBS = {
    "driver": Club(0.85, 42.0, 0.089, 0.25, 0.40, (0.04, 0.10, 0.05), 0.31, 10.5, 1.47, "driver", True, "Driver", 0.040, 0.020),
    "7iron": Club(0.69, 34.0, 0.0213, 0.24, 0.34, (0.02, 0.065, 0.04), 0.40, 34.0, 1.33, "iron", False, "7 Iron"),
    "pw": Club(0.66, 32.0, 0.0223, 0.23, 0.30, (0.02, 0.065, 0.042), 0.42, 46.0, 1.24, "iron", False, "PW"),
}
CLUBS["7iron_arm"] = CLUBS["7iron"]  # trial: the 7-iron addressed with a straight lead arm
CLUBS["driver_arm"] = CLUBS["driver"]  # trial: the driver addressed the same way
CLUBS["driver_fa"] = replace(CLUBS["driver"], shaft_deg=48.0, head_z=0.055)
# same-length set from the 7-iron body: loft, smash and spin row change
for _k, _loft, _smash, _row in (("5iron", 24.0, 1.41, "5 Iron"), ("6iron", 28.0, 1.39, "6 Iron"), ("8iron", 38.0, 1.33, "8 Iron"),
                                ("9iron", 42.0, 1.29, "9 Iron"), ("pw7", 46.0, 1.24, "PW"), ("gw", 50.0, 1.20, "PW"),
                                ("sw", 56.0, 1.15, "PW"), ("lw", 60.0, 1.12, "PW")):
    CLUBS[_k] = replace(CLUBS["7iron"], loft_deg=_loft, smash_max=_smash, trackman=_row, body="7iron_arm")


WRIST = "lead_wrist" 


def golfer_usd(club: str, wrist: bool = False, arms: str = "stock") -> str:
    suffix = "_full" if arms == "full" else "_wrist" if wrist else ""
    return str(ASSETS_DIR / f"golfer_{club}{suffix}.usda")


def address_path(club: str, arms: str = "stock") -> Path:
    return ADDRESS_DIR / f"{club}{'_full' if arms == 'full' else ''}.json"


def address(club: str, arms: str = "stock") -> dict:
    """Solved address (scripts/solve_address.py): root pose, joints, ball, weld."""
    path = address_path(club, arms)
    if not path.exists():  # unsolved: the stock body's, then the driver's (the solver's first pass)
        fallback = address_path(club) if address_path(club).exists() else ADDRESS_DIR / "driver.json"
        print(f"[WARN] no address {path.name}, using {fallback.name}")
        path = fallback
    return json.loads(path.read_text())
