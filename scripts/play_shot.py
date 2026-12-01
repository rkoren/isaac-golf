"""One live shot on a hole, filmed in Kit: the club's policy swings from the ball's spot, and the tracer flies, bounces and rolls
across the hole's surfaces (course/play.py) with the camera following it out (scripts/play_hole.py runs one per stroke)

  uv run --env-file omni.env python scripts/play_shot.py <model.pt> --club 7iron_arm --hole par4_1 --ball 3.0 171.0 --aim -1.5
      --lie fairway [--command backswing --cmd 1.1] --out <dir>/shot_2

writes <out>.mp4 and <out>.json: the launch (flight frame), whether it struck, and where it came to rest on the hole
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import replay_overrides  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("checkpoint")
ap.add_argument("--task", default="Isaac-Golf-Swing-Direct")
ap.add_argument("--club", required=True, help="clubs.py key")
ap.add_argument("--hole", default="par4_1")
ap.add_argument("--ball", type=float, nargs=2, default=(0.0, 0.0), help="[m] ball on the hole")
ap.add_argument("--aim", type=float, default=0.0, help="[deg] heading on the hole, + = right")
ap.add_argument("--lie", default="tee", help="course/hole.py SURFACES name")
ap.add_argument("--cmd", type=float, default=None, help="[m] the partial wedge's command")
ap.add_argument("--command", default="carry", choices=("carry", "backswing"), help="what --cmd commands")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True, help="output path without extension")
add_launcher_args(ap)
args = ap.parse_args()
args.video, args.video_length, args.video_interval, args.enable_cameras = True, 600, 100000, True

ckpt = Path(args.checkpoint)
replayed = [o for o in replay_overrides(ckpt.parent) if not o.startswith(("env.club=", "env.carry_cmd=", "env.backswing_cmd="))]
ball_env = None  # set after the env exists
sys.argv = [sys.argv[0], "physics=isaacsim_physx", *replayed, f"env.club={args.club}", f"env.hole={args.hole}",
            f"env.hole_ball=[{args.ball[0]},{args.ball[1]}]", f"env.hole_aim_deg={args.aim}", "env.post_impact_steps=240",
            "env.tracer_flight_s=3.5", *([f"env.{args.command}_cmd=[{args.cmd},{args.cmd}]"] if args.cmd else [])]

import gymnasium as gym  # noqa: E402

import envs.golf  # noqa: E402, F401
from course.hole import SURFACES, Hole  # noqa: E402
from course.play import fly_on_hole  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_video_recording, pre_launch_video_config  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner  # noqa: E402
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

hole, lie = Hole.load(args.hole), SURFACES.index(args.lie)
env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
env_cfg.seed = args.seed
args.device = env_cfg.sim.device
pre_launch_video_config(env_cfg, args)
tmp = Path(tempfile.mkdtemp(prefix="play_shot_"))
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)


def lerp(a, b, s):
    return tuple(float(x + (y - x) * s) for x, y in zip(a, b))


def set_view(u, eye, look):
    """sim.set_camera_view doesn't move headless Kit's camera: its pose lives in the session layer (translate, rotateXYZ, scale),
    which outranks the root-layer ops the visualizer writes, so author translate + orient there"""
    from pxr import Usd, UsdGeom, Vt

    from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

    origin = u.scene.env_origins[0].cpu()
    e, l = (torch.tensor([p], dtype=torch.float32) + origin for p in (eye, look))
    st = u.sim.stage
    q = quat_from_matrix(create_rotation_matrix_from_view(e, l, up_axis=UsdGeom.GetStageUpAxis(st), device="cpu"))[0]  # x, y, z, w
    prim = st.GetPrimAtPath("/OmniverseKit_Persp")
    with Usd.EditContext(st, st.GetSessionLayer()):
        UsdGeom.Xformable(prim).GetXformOpOrderAttr().Set(Vt.TokenArray(["xformOp:translate", "xformOp:orient"]))
        t, o = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
        t.Set(type(t.Get())(*(float(v) for v in e[0])))
        o.Set(type(o.Get())(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
    if getattr(u, "tracer", None) is not None:  # the tracer's width grows with distance from the camera
        u.tracer_eye = e[0].to(u.device)


result = {"club": args.club, "lie": args.lie, "ball": list(args.ball), "aim_deg": args.aim, "cmd": args.cmd,
          "struck": False, "launch": None, "fell": False}
with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
    apply_video_recording(env_cfg, str(tmp), args, subdir="shot")
    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=u.device)

    # the sim ball flies straight and gravity-free (the policy may see it), so after the strike it is hidden and a visual-only
    # ball rides the tracer's tip
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from pxr import UsdGeom

    from envs.golf.golf_env_cfg import BALL_COLOR, BALL_GLOW, BALL_R

    shown_ball = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/ShotBall", markers={"ball": sim_utils.SphereCfg(
        radius=1.0, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BALL_COLOR, emissive_color=BALL_GLOW))}))
    shown_ball.set_visibility(False)
    sim_ball = [UsdGeom.Imageable(p) for p in u.sim.stage.Traverse() if p.GetName() == "Ball"]
    print(f"[play_shot] sim ball prims: {[str(b.GetPath()) for b in sim_ball]}", flush=True)
    flying = False

    def tracer_tip() -> torch.Tensor:
        """where env._draw_tracer's line will end in the next frame (it draws, then the video captures, then we move the ball)"""
        path, dt, t_flight = u.flight_path
        shown = min(1.0, (u.trace_step + 1) * u.step_dt / u.cfg.tracer_flight_s) * t_flight
        k = min(shown / dt, len(path) - 1)
        lo = min(int(k), len(path) - 2)
        return torch.lerp(path[lo], path[lo + 1], k - lo)

    bx, by = (float(v) for v in u.cfg.ball_pos[:2])
    # down the line, behind the golfer (who faces +X and hits toward +Y)
    eye0, look0 = (bx - 0.15, by - 3.25, 1.4), (bx, by + 1.45, 0.5)
    set_view(u, eye0, look0)
    eye1 = look1 = eye2 = look2 = None
    cam, zoom_from = [eye0, look0], None
    since, hold, ease, zoom = 0, 40, 60, 45  # steps: stay on the finish, follow the ball out, close in where it stops

    def view(eye, look):
        set_view(u, eye, look)
        cam[:] = [eye, look]

    def eased(x):
        return 0.5 - 0.5 * np.cos(np.pi * min(max(x, 0.0), 1.0))
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(int(u.max_episode_length) + 5):
            obs, _, dones, _ = env.step(policy(obs))
            if not result["struck"] and bool(u.impacted[0]):
                result["struck"] = True
                state = u.launch_state[0].cpu().numpy()
                if np.abs(state[:6]).sum() > 0:  # a forward strike the env flew
                    result["launch"] = state.round(5).tolist()
                    shot = fly_on_hole(hole, state, np.array(args.ball), args.aim, lie)
                    pts = torch.tensor(shot["path_local"], dtype=torch.float32, device=u.device) @ u.flight_frame
                    base = u.tee_pose[0, :3].clone()
                    base[2] -= float(state[6])
                    u.flight_path = (base + pts, shot["dt"], shot["times"]["rest"])
                    u.cfg.tracer_flight_s = min(shot["times"]["rest"], 2.5)  # real time if it leaves the zoom room in the 4 s
                    for b in sim_ball:
                        b.MakeInvisible()
                    flying = True
                    rx, ry = (float(v) for v in shot["path_local"][-1, :2])
                    d = float(np.hypot(rx, ry))
                    eye1 = (bx + 0.25 * rx, by - 6.0 - 0.05 * d, 3.0 + 0.12 * d)
                    look1 = (bx + 0.75 * rx, by + 0.75 * ry, 0.0)
                    # where it stops, from behind the ball on its line to the pin, framing the ball and the flagstick
                    rest = np.array([bx + rx, by + ry])
                    pin = hole.to_local(hole.pin[None], np.array(args.ball), args.aim)[0] + np.array([bx, by])
                    to_pin = pin - rest if np.linalg.norm(pin - rest) > 0.3 else np.array([rx, ry + 1e-6])
                    fx, fy = to_pin / np.linalg.norm(to_pin)
                    eye2 = np.array([rest[0] - 2.2 * fx + 0.45 * fy, rest[1] - 2.2 * fy - 0.45 * fx, 0.55])
                    dirs = [p - eye2 for p in (np.array([*rest, BALL_R]), np.array([*pin, 2.1]))]  # the ball and the flag's top
                    aim2 = sum(v / np.linalg.norm(v) for v in dirs)
                    look2 = tuple(eye2 + 5.0 * aim2 / np.linalg.norm(aim2))
                    eye2 = tuple(eye2)
                    result |= {"rest": shot["rest"].tolist(), "surface": SURFACES[shot["surface"]], "carry": shot["carry"]}
            if flying:  # the real ball's size wherever the camera is: the tracer shows the flight
                tip = tracer_tip() + torch.tensor([0.0, 0.0, BALL_R], device=u.device)
                shown_ball.visualize(translations=tip[None], scales=torch.full((1, 3), BALL_R, device=u.device))
                shown_ball.set_visibility(True)
            if eye1 is not None:
                since += 1
                at_rest = int(np.ceil(u.cfg.tracer_flight_s / u.step_dt)) + 6
                if since > at_rest:
                    zoom_from = zoom_from or tuple(cam)
                    s = eased((since - at_rest) / zoom)
                    view(lerp(zoom_from[0], eye2, s), lerp(zoom_from[1], look2, s))
                elif hold < since <= hold + ease:
                    s = eased((since - hold) / ease)
                    view(lerp(eye0, eye1, s), lerp(look0, look1, s))
            if bool(dones[0]):
                break
            result["fell"] |= bool(u.fallen[0])  # before the episode's end resets it
    env.close()  # finishes the video

    # inside the block: Kit's shutdown ends the process
    clips = sorted(tmp.rglob("*.mp4"))
    if clips:
        shutil.move(str(clips[-1]), out.with_suffix(".mp4"))
    shutil.rmtree(tmp, ignore_errors=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    print(f"[play_shot] {out}: struck {result['struck']}, rest {result.get('rest')}, {result.get('surface')}", flush=True)
