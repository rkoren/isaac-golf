"""Record and view our swing attempts

  uv run --env-file omni.env python scripts/record_swings.py logs/rsl_rl/golf_swing/<run> physics=isaacsim_physx
  uv run --env-file omni.env python scripts/record_swings.py <run>/model_0.pt <run>/model_199.pt physics=isaacsim_physx

"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

VIEWER = Path(__file__).with_name("swing_viewer.html")
MOVED = 0.3  # [m/s] ball speed that means something touched it

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("checkpoints", nargs="+", help="model_*.pt files, or run dirs (every checkpoint in them)")
ap.add_argument("--task", default="Isaac-Golf-Swing-Direct")
ap.add_argument("--num_envs", type=int, default=64, help="episodes rolled out per checkpoint")
ap.add_argument("--keep", type=int, default=12, help="episodes saved per checkpoint, spread best to worst")
ap.add_argument("--stochastic", action="store_true", help="sample actions like training does, not the mean")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=None, help="output .html (default: <run>/swings/swings_<iters>.html)")
add_launcher_args(ap)

hydra = [a for a in sys.argv[1:] if "=" in a and not a.startswith("-")]
args = ap.parse_args([a for a in sys.argv[1:] if a not in hydra])
sys.argv = [sys.argv[0]] + hydra


def iteration(path: Path) -> int:
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else -1


ckpts: list[Path] = []
for c in map(Path, args.checkpoints):
    ckpts += sorted(c.glob("model_*.pt"), key=iteration) if c.is_dir() else [c]
if not ckpts:
    sys.exit(f"no checkpoints found in {args.checkpoints}")

import gymnasium as gym

import envs.golf
from envs.golf.golf_env_cfg import FLIGHT_KEYS, MPH, STRIKE_CLASSES, YD
from envs.golf.golfer import CLUB_BODY
from envs.golf.shapes import body_shapes
from flight import ground as flight_ground
from isaaclab.utils.math import quat_apply
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config

env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
args.device = env_cfg.sim.device


def part(body: str) -> str:
    # left arm leads for a right-hander
    return "club" if body == CLUB_BODY else "lead" if body.startswith("left_") else (
        "trail" if body.startswith("right_") else "core"
    )


def surface_dist(ball: np.ndarray, pts: np.ndarray, prim: dict) -> float:
    """Ball centre to a shape's surface [m]. Only used to vote on what struck the ball."""
    if prim["k"] == "cap":
        a, b = pts[prim["a"]], pts[prim["b"]]
        s = np.clip(np.dot(ball - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0.0, 1.0)
        return float(np.linalg.norm(ball - (a + s * (b - a))) - prim["r"])
    if prim["k"] == "sph":
        return float(np.linalg.norm(ball - pts[prim["c"]]) - prim["r"])
    c = pts[prim["c"]]
    axes = [pts[prim[k]] - c for k in "xyz"]
    half = np.array([np.linalg.norm(e) for e in axes])
    local = np.array([np.dot(ball - c, e / h) for e, h in zip(axes, half)])
    return float(np.linalg.norm(local - np.clip(local, -half, half)))


def striker(prim: dict) -> str:
    if prim["body"] == CLUB_BODY:
        return "clubhead" if prim["k"] == "box" else "shaft"
    return prim["body"]


def pack(a: torch.Tensor) -> str:
    return base64.b64encode(a.contiguous().cpu().numpy().tobytes()).decode("ascii")


with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
    env = gym.make(args.task, cfg=env_cfg)
    cleanup.callback(env.close)
    u = env.unwrapped
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = create_rsl_rl_runner(env, agent_cfg)

    # every shape as body-local points; the viewer only gets world points
    shapes = body_shapes(u.cfg.scene.robot.spawn.usd_path)
    names = u.robot.body_names
    local, owner, prims = [], [], []

    def add(body: int, pt: tuple) -> int:
        local.append(pt)
        owner.append(body)
        return len(local) - 1

    for b, name in enumerate(names):
        for s in shapes.get(name, []):
            if s[0] == "cap":
                prims.append({"k": "cap", "a": add(b, s[1]), "b": add(b, s[2]), "r": s[3]})
            elif s[0] == "sph":
                prims.append({"k": "sph", "c": add(b, s[1]), "r": s[2]})
            else:
                c = add(b, s[1])
                prims.append({"k": "box", "c": c, "x": add(b, s[2]), "y": add(b, s[3]), "z": add(b, s[4])})
            prims[-1].update(part=part(name), body=name)
    missing = [n for n in names if n not in shapes]
    if missing:
        print(f"[WARN] no collision shapes for bodies {missing}; they won't be drawn")
    local_t = torch.tensor(local, dtype=torch.float32, device=u.device)
    owner_t = torch.tensor(owner, dtype=torch.long, device=u.device)
    K = len(local)  # ball goes in slot K
    club_idx = names.index(CLUB_BODY)

    N, T = u.num_envs, u.max_episode_length + 1
    out_ckpts = []
    for ckpt in ckpts:
        runner.load(str(ckpt))
        policy = runner.get_inference_policy(device=u.device)
        dist = policy.distribution
        std = torch.zeros(1) if dist is None else (
            dist.std_param if hasattr(dist, "std_param") else dist.log_std_param.exp()
        )

        pts = torch.zeros(N, T, K + 1, 3, device=u.device)
        # club speed, ball speed, club-ball dist, torso height, armed, impacted, step reward
        sc = torch.zeros(N, T, 7, device=u.device)
        length = torch.zeros(N, dtype=torch.long, device=u.device)
        alive = torch.ones(N, dtype=torch.bool, device=u.device)
        smash = torch.zeros(N, device=u.device)  # 0 if no strike
        backwards = torch.zeros(N, dtype=torch.bool, device=u.device)
        impact = torch.zeros(N, 3, device=u.device)  # club speed, lead hand speed, time since address
        offline = torch.zeros(N, device=u.device)  # launch angle off the target line [deg], + = right
        strike_off = torch.zeros(N, 2, device=u.device)  # ball on the face: heel +, high + [m]
        face_path = torch.zeros(N, 2, device=u.device)  # face and path angles off the target line [deg], + = right
        lead_moved = torch.zeros(N, device=u.device)  # lead foot's distance from its address spot [m]
        shift = torch.zeros(N, 2, device=u.device)  # CoM share from trail to lead foot
        outside = torch.zeros(N, 2, device=u.device)  # upright frames after impact
        trail_lift = torch.zeros(N, device=u.device)  # trail sole's highest low point before impact [m]
        caned = torch.zeros(N, dtype=torch.bool, device=u.device)  # shaft on the ground after impact
        still = torch.zeros(N, 2, device=u.device)  # body speed summed over upright frames from still_after, frames
        flight = torch.zeros(N, len(FLIGHT_KEYS), device=u.device)  # flight/ per strike, FLIGHT_KEYS
        launch_state = torch.zeros(N, 7, device=u.device)  # flight frame: launch velocity, spin, ball height
        ground = getattr(u, "ground", False)  # ball on the ground: strike class, leading edge [m], turf factor
        strike_cls = torch.zeros(N, dtype=torch.long, device=u.device)
        turf = torch.stack([torch.zeros(N, device=u.device), torch.ones(N, device=u.device)], -1)

        # reset inside inference mode too, or the next checkpoint's reset fails
        with torch.inference_mode():
            obs, _ = env.reset()
            org = u.scene.env_origins
            bs_cmd = u.backswing_cmd.clone() if u.cfg.backswing_cmd[1] > 0 else None  # commanded backswing [m]
            cmd = u.carry_cmd.clone() if u.cfg.carry_cmd[1] > 0 else None  # caddie carry [m]
            for t in range(T):
                # read the sim directly: env caches are stale at frame 0
                d = u.robot.data
                world = d.body_link_pos_w.torch[:, owner_t] + quat_apply(
                    d.body_link_quat_w.torch[:, owner_t], local_t.expand(N, K, 3)
                )
                ball = u.ball.data.root_pos_w.torch
                frame = torch.cat([world, ball[:, None]], dim=1) - org[:, None]
                club_pos = d.body_link_pos_w.torch[:, club_idx]
                row = torch.stack(
                    [
                        torch.linalg.norm(d.body_link_lin_vel_w.torch[:, club_idx], dim=-1),
                        torch.linalg.norm(u.ball.data.root_lin_vel_w.torch, dim=-1),
                        torch.linalg.norm(ball - club_pos, dim=-1),
                        d.root_pos_w.torch[:, 2],
                        u.armed.float(),
                        u.impacted.float(),
                    ],
                    dim=-1,
                )
                pts[alive, t] = frame[alive]
                if hasattr(u, "smash"):
                    smash = torch.where(alive, torch.maximum(smash, u.smash), smash)
                if hasattr(u, "backwards"):
                    backwards |= alive & u.backwards
                now = torch.stack([u.impact_speed, u.impact_hand_speed, u.impact_time], dim=-1)
                impact = torch.where(alive[:, None], now, impact)
                if hasattr(u, "offline"):
                    offline = torch.where(alive, u.offline, offline)
                if hasattr(u, "strike_off"):
                    strike_off = torch.where(alive[:, None], u.strike_off, strike_off)
                if hasattr(u, "face_deg"):
                    face_path = torch.where(alive[:, None], torch.stack([u.face_deg, u.path_deg], -1), face_path)
                    moved_now = torch.linalg.norm(u.feet_xy[:, 0] - u.feet_home[:, 0], dim=-1)
                    lead_moved = torch.where(alive, moved_now, lead_moved)
                if hasattr(u, "flight_out"):
                    flight = torch.where(alive[:, None], u.flight_out, flight)
                    launch_state = torch.where(alive[:, None], u.launch_state, launch_state)
                if ground:
                    strike_cls = torch.where(alive, u.strike_class, strike_cls)
                    turf = torch.where(alive[:, None], torch.stack([u.leading_edge, u.turf_factor], -1), turf)
                if hasattr(u, "xcom_out") and t > 0:
                    first = alive & u.impacted & (shift[:, 0] == 0)
                    shift[:, 0] = torch.where(first, u.shift, shift[:, 0])
                    shift[:, 1] = torch.where(alive, u.shift, shift[:, 1])
                    up = alive & u.impacted & (d.root_pos_w.torch[:, 2] >= 0.6)
                    outside += torch.stack([up & (u.xcom_out > 0), up], -1).float()
                    trail_lift = torch.where(alive, u.trail_lift, trail_lift)
                if hasattr(u, "caned") and t > 0:
                    # still up: a club that drops after a fall leans on nothing
                    caned |= alive & u.caned & (d.root_pos_w.torch[:, 2] >= 0.6)
                    settled = up & (u.post_impact > round(u.cfg.still_after / u.step_dt))
                    still += torch.stack([u.body_speed * settled, settled.float()], -1)
                sc[alive, t, :6] = row[alive]
                length += alive.long()
                if t == T - 1:
                    break
                obs, rew, dones, _ = env.step(policy(obs, stochastic_output=args.stochastic))
                sc[alive, t, 6] = rew[alive]
                # envs auto-reset inside step: stop recording an env at its first episode end
                alive &= ~dones.bool()
                if not alive.any():
                    break

        # per-episode stats over ALL rollouts; only --keep of them get saved
        idx = torch.arange(T, device=u.device)[None].expand(N, T)
        valid = idx < length[:, None]
        max_ball = (sc[..., 1] * valid).amax(1)
        max_club = (sc[..., 0] * valid).amax(1)
        min_dist = torch.where(valid, sc[..., 2], 1e3).amin(1)
        min_torso = torch.where(valid, sc[..., 3], 1e3).amin(1)
        hit = (sc[..., 5] > 0.5).any(1)
        hit_frame = torch.where(hit, (sc[..., 5] > 0.5).float().argmax(1), -1)
        ret = sc[..., 6].sum(1)
        fell = min_torso < 0.6
        # first frame below 0.6 m after impact, for how long the finish holds
        down = valid & (sc[..., 3] < 0.6) & (idx >= hit_frame[:, None]) & hit[:, None]
        fall_after = torch.where(down.any(1), (down.float().argmax(1) - hit_frame).float() * u.step_dt, float("nan"))
        finish_torso = sc[torch.arange(N, device=u.device), (length - 1).clamp_min(0), 3]  # kneeling shows here, not in fell
        # top of the backswing: farthest the head gets from the ball before impact
        before = valid & ((idx < hit_frame[:, None]) | ~hit[:, None])
        top = torch.where(before, sc[..., 2], 0.0).max(1)
        backswing, top_time = top.values, top.indices * u.step_dt
        # what the reward pays: armed gain over the running max
        ball_v = sc[..., 1] * valid
        prev_max = torch.cat([torch.zeros_like(ball_v[:, :1]), ball_v.cummax(1).values[:, :-1]], 1)
        paid = (torch.relu(ball_v - prev_max) * (sc[..., 4] > 0.5) * valid).sum(1)

        # first toucher: nearest shape when the ball started moving
        moved = (sc[..., 1] > MOVED) & valid
        first = moved.float().argmax(1)
        pts_np, sc_np = pts.cpu().numpy(), sc.cpu().numpy()
        struck: list[dict | None] = []
        for i in range(N):
            if not moved[i].any():
                struck.append(None)
                continue
            t1 = int(first[i]); t0 = max(t1 - 1, 0)
            ball = pts_np[i, t0, K]
            near = min(prims, key=lambda pr: min(surface_dist(ball, pts_np[i, f], pr) for f in (t0, t1)))
            struck.append({"by": striker(near), "frame": t1, "armed": bool(sc_np[i, t1, 4] > 0.5)})
        # touched before arming
        early = [s is not None and not s["armed"] for s in struck]
        swung = [s["by"] for s in struck if s is not None and s["armed"]]

        # best first by what the reward pays; closest approach breaks ties among misses
        order = sorted(range(N), key=lambda i: (-paid[i].item(), min_dist[i].item()))
        n = min(args.keep, N)
        picks = sorted({order[round(j * (N - 1) / max(n - 1, 1))] for j in range(n)}, key=order.index)

        # shot shape for a right-hander from face-to-path
        ftp = face_path[hit, 0] - face_path[hit, 1]
        bands = {"hook": ftp < -6, "draw": (ftp >= -6) & (ftp < -2), "straight": ftp.abs() <= 2,
                 "fade": (ftp > 2) & (ftp <= 6), "slice": ftp > 6}
        downswing = impact[hit, 2] - top_time[hit]
        # flown: struck forward, and the env computed a flight
        flown = hit & ~backwards & (flight.abs().sum(-1) > 0)
        fl = dict(zip(FLIGHT_KEYS, flight[flown].T))
        summary = {
            "contact_rate": hit.float().mean().item(),
            "moved_rate": moved.any(1).float().mean().item(),
            "pre_arm_touch_rate": sum(early) / N,
            "clubhead_strike_rate": swung.count("clubhead") / N,
            "body_strike_rate": sum(b not in ("clubhead", "shaft") for b in swung) / N,
            "struck_by": {b: swung.count(b) for b in sorted(set(swung), key=swung.count, reverse=True)},
            "mean_paid_ball_speed": paid.mean().item(),
            "mean_smash": smash[smash > 0].mean().item() if (smash > 0).any() else 0.0,
            "mean_impact_club_speed": impact[hit, 0].mean().item() if hit.any() else 0.0,
            "mean_impact_hand_speed": impact[hit, 1].mean().item() if hit.any() else 0.0,
            "mean_impact_time": impact[hit, 2].mean().item() if hit.any() else 0.0,
            "backwards_rate": backwards.float().mean().item(),
            "mean_backswing": backswing[hit].mean().item() if hit.any() else 0.0,
            "mean_top_time": top_time[hit].mean().item() if hit.any() else 0.0,
            "mean_offline_deg": offline[hit].abs().mean().item() if hit.any() else 0.0,
            "offline_bias_deg": offline[hit].mean().item() if hit.any() else 0.0,
            "offline_p90_deg": offline[hit].abs().quantile(0.9).item() if hit.any() else 0.0,
            "smash_p10": smash[smash > 0].quantile(0.1).item() if (smash > 0).any() else 0.0,
            "strike_heel_m": strike_off[hit, 0].mean().item() if hit.any() else 0.0,
            "strike_high_m": strike_off[hit, 1].mean().item() if hit.any() else 0.0,
            "strike_heel_abs_m": strike_off[hit, 0].abs().mean().item() if hit.any() else 0.0,
            "strike_high_abs_m": strike_off[hit, 1].abs().mean().item() if hit.any() else 0.0,
            "mean_face_deg": face_path[hit, 0].mean().item() if hit.any() else 0.0,
            "mean_path_deg": face_path[hit, 1].mean().item() if hit.any() else 0.0,
            "mean_face_to_path_deg": ftp.mean().item() if hit.any() else 0.0,
            "face_to_path_abs_deg": ftp.abs().mean().item() if hit.any() else 0.0,
            "shot_shapes": {k: v.float().mean().item() for k, v in bands.items()} if hit.any() else {},
            "mean_downswing_time": downswing.mean().item() if hit.any() else 0.0,
            "tempo_ratio": (top_time[hit].mean() / downswing.mean().clamp_min(1e-6)).item() if hit.any() else 0.0,
            "mean_lead_foot_moved": lead_moved.mean().item(),
            "mean_shift_impact": shift[hit, 0].mean().item() if hit.any() else 0.0,
            "mean_shift_finish": shift[hit & ~fell, 1].mean().item() if (hit & ~fell).any() else 0.0,
            "xcom_outside_share": (outside[:, 0].sum() / outside[:, 1].sum().clamp_min(1)).item(),
            "mean_trail_lift_m": trail_lift[hit].mean().item() if hit.any() else 0.0,
            "trail_off_share": (trail_lift[hit] > 0.03).float().mean().item() if hit.any() else 0.0,
            "fell_rate": fell.float().mean().item(),
            "cane_rate": caned.float().mean().item(),
            "finish_body_speed": (still[:, 0].sum() / still[:, 1].sum().clamp_min(1)).item(),
            "median_fall_after_impact": fall_after.nanmedian().item() if down.any() else 0.0,
            "mean_finish_torso": finish_torso.mean().item(),
            "tall_finish_rate": (finish_torso >= 0.9).float().mean().item(),
            "mean_max_ball_speed": max_ball.mean().item(),
            "best_ball_speed": max_ball.max().item(),
            "mean_max_club_speed": max_club.mean().item(),
            "mean_min_dist": min_dist.mean().item(),
            "mean_return": ret.mean().item(),
            "action_std": std.mean().item(),
        }
        if ground and hit.any():
            summary |= {"strike_classes": {k: (strike_cls[hit] == i).float().mean().item() for i, k in enumerate(STRIKE_CLASSES)},
                        "mean_leading_edge_m": turf[hit, 0].mean().item(), "mean_turf_factor": turf[hit, 1].mean().item()}
        if flown.any():
            summary |= {f"mean_{k}": v.mean().item() for k, v in fl.items()}
            summary |= {"side_abs": fl["side"].abs().mean().item(), "curve_abs": fl["curve"].abs().mean().item(),
                        "carry_p10": fl["carry"].quantile(0.1).item(), "side_abs_p90": fl["side"].abs().quantile(0.9).item()}
            if cmd is not None:
                err = fl["carry"] - cmd[flown]
                summary |= {"mean_cmd": cmd[flown].mean().item(), "carry_err_abs": err.abs().mean().item(),
                            "carry_bias": err.mean().item(), "carry_err_sd": err.std().item() if len(err) > 1 else 0.0}
        if bs_cmd is not None and hit.any():
            miss = backswing[hit] - bs_cmd[hit]
            summary |= {"mean_bs_cmd": bs_cmd[hit].mean().item(), "bs_err_abs": miss.abs().mean().item(), "bs_bias": miss.mean().item()}
            if flown.sum() > 2:
                c, k = bs_cmd[flown].cpu().numpy(), fl["carry"].cpu().numpy()
                summary |= {"carry_per_bs": float(np.polyfit(c, k, 1)[0]), "carry_bs_corr": float(np.corrcoef(c, k)[0, 1])}
        print(
            f"[{ckpt.stem}] contact {summary['contact_rate']:.0%}  fell {summary['fell_rate']:.0%}  "
            f"leaned on the club {summary['cane_rate']:.0%}  "
            f"torso at finish {summary['mean_finish_torso']:.2f} m  "
            f"ball {MPH * summary['mean_max_ball_speed']:.1f} mph (best {MPH * summary['best_ball_speed']:.1f})  "
            f"club {MPH * summary['mean_max_club_speed']:.1f} mph  closest {summary['mean_min_dist']:.3f} m  "
            f"return {summary['mean_return']:.1f}  action std {summary['action_std']:.2f}"
        )
        print(
            f"    paid ball speed {MPH * summary['mean_paid_ball_speed']:.1f} mph  smash {summary['mean_smash']:.2f}  "
            f"touched before backswing "
            f"{summary['pre_arm_touch_rate']:.0%}  struck after backswing by: {summary['struck_by'] or 'nothing'}"
        )
        print(
            f"    backswing {summary['mean_backswing']:.2f} m at {summary['mean_top_time']:.2f} s  "
            f"at impact: club {MPH * summary['mean_impact_club_speed']:.1f} mph  "
            f"lead hand {MPH * summary['mean_impact_hand_speed']:.1f} mph  "
            f"{summary['mean_impact_time']:.2f} s after address  "
            f"offline {summary['mean_offline_deg']:.0f} deg (mean {summary['offline_bias_deg']:+.0f}, + = right)"
        )
        print(
            f"    spread: offline p90 {summary['offline_p90_deg']:.1f} deg  smash p10 {summary['smash_p10']:.2f}  "
            f"finish torso >= 0.9 m {summary['tall_finish_rate']:.0%}  "
            f"median fall {summary['median_fall_after_impact']:.2f} s after impact"
        )
        print(
            f"    strike on the face: heel {100 * summary['strike_heel_m']:+.1f} cm "
            f"(|{100 * summary['strike_heel_abs_m']:.1f}|), high {100 * summary['strike_high_m']:+.1f} cm "
            f"(|{100 * summary['strike_high_abs_m']:.1f}|)"
        )
        shapes = "  ".join(f"{k} {v:.0%}" for k, v in summary["shot_shapes"].items())
        print(
            f"    face {summary['mean_face_deg']:+.1f} deg  path {summary['mean_path_deg']:+.1f} deg  "
            f"face-to-path {summary['mean_face_to_path_deg']:+.1f} (|{summary['face_to_path_abs_deg']:.1f}|)  {shapes}"
        )
        print(
            f"    tempo: top {summary['mean_top_time']:.2f} s, downswing {summary['mean_downswing_time']:.2f} s "
            f"({summary['tempo_ratio']:.1f}:1)  lead foot moved {summary['mean_lead_foot_moved']:.2f} m"
        )
        print(
            f"    balance: weight on lead side {summary['mean_shift_impact']:.2f} at impact, "
            f"{summary['mean_shift_finish']:.2f} at a held finish (0 trail foot, 1 lead foot)  "
            f"extrapolated CoM off the feet {summary['xcom_outside_share']:.0%} of upright time after impact  "
            f"trail foot off the ground before impact {summary['trail_off_share']:.0%} (highest {summary['mean_trail_lift_m']:.2f} m)  "
            f"body speed in the finish {summary['finish_body_speed']:.2f} m/s"
        )
        if "strike_classes" in summary:
            classes = "  ".join(f"{k} {v:.0%}" for k, v in summary["strike_classes"].items())
            print(
                f"    off the ground: {classes}  leading edge {1000 * summary['mean_leading_edge_m']:+.0f} mm at impact  "
                f"ball speed kept through the turf {summary['mean_turf_factor']:.2f}"
            )
        if flown.any():
            print(
                f"    flight: carry {YD * summary['mean_carry']:.0f} yd (p10 {YD * summary['carry_p10']:.0f})  "
                f"side {YD * summary['mean_side']:+.1f} yd (|{YD * summary['side_abs']:.1f}|, p90 {YD * summary['side_abs_p90']:.1f})  "
                f"curve {YD * summary['mean_curve']:+.1f} yd  apex {YD * summary['mean_apex']:.1f} yd  (+ = right)"
            )
            print(
                f"    on the ground: total {YD * summary['mean_total']:.0f} yd  run {YD * summary['mean_run']:+.1f} yd  "
                f"lands at {summary['mean_land_deg']:.0f} deg  comes to rest {YD * summary['mean_total_side']:+.1f} yd offline"
            )
            print(
                f"    launch {summary['mean_launch_deg']:.1f} deg  spin {summary['mean_spin_rpm']:.0f} rpm, axis "
                f"{summary['mean_axis_deg']:+.1f} deg  attack {summary['mean_attack_deg']:+.1f} deg  "
                f"dynamic loft {summary['mean_dynamic_loft_deg']:.1f} deg  spin loft {summary['mean_spin_loft_deg']:.1f} deg"
            )
            if cmd is not None:
                print(
                    f"    commanded carry {YD * summary['mean_cmd']:.0f} yd: off by {YD * summary['carry_err_abs']:.1f} yd "
                    f"(mean {YD * summary['carry_bias']:+.1f}, sd {YD * summary['carry_err_sd']:.1f})"
                )
        if "mean_bs_cmd" in summary:
            print(
                f"    commanded backswing {summary['mean_bs_cmd']:.2f} m: the top off by {summary['bs_err_abs']:.2f} m "
                f"(mean {summary['bs_bias']:+.2f})"
                + (f", carry {YD * summary['carry_per_bs']:.0f} yd per m commanded (r {summary['carry_bs_corr']:.2f})"
                   if "carry_per_bs" in summary else "")
            )

        # every flown shot, for the viewer's chart [m, deg]; ftp picks its shape
        shots = None
        if flown.any():
            shots = {k: [round(x, 2) for x in fl[k].tolist()]
                     for k in ("carry", "side", "apex", "launch_deg", "land_deg", "total", "total_side", "run")}
            shots["ftp"] = [round(x, 1) for x in (face_path[flown, 0] - face_path[flown, 1]).tolist()]
            if cmd is not None:
                shots["cmd"] = [round(x, 2) for x in cmd[flown].tolist()]
            if bs_cmd is not None:
                shots["bs_cmd"] = [round(x, 3) for x in bs_cmd[flown].tolist()]

        episodes = []
        for i in picks:
            path = []
            if flown[i]:
                state = launch_state[i].cpu().numpy()
                path = flight_ground.trajectory(state[None, :3], state[None, 3:6], float(state[6]))[0].round(2).ravel().tolist()
            L = length[i].item()
            mm = (pts[i, :L] * 1000).round().clamp(-32767, 32767).to(torch.int16)
            episodes.append(
                {
                    "rank": order.index(i) + 1, "env": i, "frames": L, "hit": bool(hit[i]),
                    "hitFrame": hit_frame[i].item(), "maxBall": max_ball[i].item(),
                    "maxClub": max_club[i].item(), "minDist": min_dist[i].item(),
                    "fell": bool(fell[i]), "ret": ret[i].item(), "paid": paid[i].item(), "struck": struck[i],
                    "smash": smash[i].item(), "backwards": bool(backwards[i]),
                    "impactClub": impact[i, 0].item(), "impactHand": impact[i, 1].item(), "impactTime": impact[i, 2].item(),
                    "offline": offline[i].item(), "backswing": backswing[i].item(), "topTime": top_time[i].item(),
                    **({"carry": flight[i, 0].item(), "curve": flight[i, 2].item(), "side": flight[i, 1].item(),
                        "spin": flight[i, 4].item(), "axis": flight[i, 5].item(), "launch": flight[i, 6].item(),
                        "total": flight[i, FLIGHT_KEYS.index("total")].item(), "run": flight[i, FLIGHT_KEYS.index("run")].item(),
                        "ftp": (face_path[i, 0] - face_path[i, 1]).item(), "path": path}
                       if flown[i] else {}),
                    "pts": pack(mm), "sc": pack(sc[i, :L].float()),
                }
            )
        out_ckpts.append({"name": ckpt.stem, "iter": iteration(ckpt), "path": str(ckpt),
                          "summary": summary, "episodes": episodes, "shots": shots})

    data = {
        "meta": {
            "task": args.task,
            "physics": type(env_cfg.sim.physics).__name__,
            "stochastic": args.stochastic,
            "numEnvs": N,
            "dt": u.step_dt,
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "run": ckpts[0].parent.name,
            "ballR": u.scene["ball"].cfg.spawn.radius,
            "teeH": u.cfg.ball_pos[2] - u.scene["ball"].cfg.spawn.radius,
            "targetDir": list(u.cfg.target_dir),
            "impactRadius": u.cfg.impact_radius,
            "armDist": u.cfg.impact_arm_dist,
        },
        "nPts": K + 1,
        "prims": prims,
        "checkpoints": out_ckpts,
    }
    # written inside the launch block: closing the app can hard-exit the process
    out = Path(args.out) if args.out else (
        ckpts[0].parent / "swings" / ("swings_" + "_".join(str(iteration(c)) for c in ckpts)
                                      + ("_stoch" if args.stochastic else "") + ".html")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(VIEWER.read_text(encoding="utf-8").replace("__SWING_DATA__", blob), encoding="utf-8")
    print(f"[INFO] wrote {out} ({out.stat().st_size / 1e6:.1f} MB) - open it in a browser")
