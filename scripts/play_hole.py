"""Play a hole live: the caddie (course/play.py) plans each stroke from envs/golf/bag.json, scripts/play_shot.py swings the
club's policy in Kit and films it, and the putts come from the distance left (course/putting.py)

  uv run python scripts/play_hole.py --hole par4_1 --seed 1 [--skill am90] [--out media/<date>_hole_par4_1]

writes hole.mp4 (each shot captioned, the putts on a closing card), hole.html (the hole from above, each shot's path, the
scorecard) and hole.json, and adds a row to media/index.md. --dry films nothing: each launch is drawn from the club's bag row
(carry and side spreads), to check the caddie, the map and the card without Isaac.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from course.hole import SURFACES, Hole  # noqa: E402
from course.play import Caddie, Plan, launch_for, play_hole  # noqa: E402
from course.putting import FT, SKILLS, YD, Putter  # noqa: E402

UV = ["uv", "run", "--env-file", "omni.env"]
NAMES = {"driver": "Driver", "5iron": "5-iron", "6iron": "6-iron", "7iron": "7-iron", "8iron": "8-iron", "9iron": "9-iron",
         "pw": "PW", "gw": "GW", "sw": "SW", "lw": "LW", "sw_partial": "SW", "putter": "Putter"}
COLORS = {"ob": "#6f7559", "rough": "#2f5f22", "fairway": "#5f9c3c", "green": "#7cc456", "tee": "#5f9c3c"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--hole", default="par4_1")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--skill", default="am90", choices=list(SKILLS), help="putting (course/putting.py)")
ap.add_argument("--out", default=None, help="default media/<date>_hole_<hole>_s<seed>")
ap.add_argument("--dry", action="store_true", help="no Isaac: launches drawn from the bag table")
args = ap.parse_args()

hole = Hole.load(args.hole)
caddie = Caddie(hole)
bag = caddie.bag
rng = np.random.default_rng(args.seed)
out = Path(args.out).resolve() if args.out else REPO / "media" / f"{time.strftime('%Y-%m-%d')}_hole_{hole.name}_s{args.seed}{'_dry' if args.dry else ''}"
out.mkdir(parents=True, exist_ok=True)
work = REPO / "logs" / "holes" / out.name  # each shot's clip, outcome and Kit log (media/ keeps the film and map)
clips: list[Path | None] = []  # one per swing, in order (stroke numbers skip penalties)


def row_of(plan: Plan) -> dict:
    return bag["sw_partial"] if plan.kind == "partial" else bag[plan.club]


def execute(plan: Plan, ball, lie):
    n = len(clips) + 1
    if args.dry:
        r = row_of(plan)
        if plan.kind == "partial":
            carry = plan.carry + rng.normal(0.0, 2.0)
            side = rng.normal(0.0, 1.5)
        else:
            carry, side = rng.normal(r["carry"], r["carry_sd"]), rng.normal(r["side"], r["side_sd"])
        clips.append(None)
        driver = plan.club == "driver"
        return launch_for(max(carry, 2.0), 14.0 if driver else 28.0, 2500.0 if driver else 7000.0,
                          float(np.degrees(np.arctan2(side, max(carry, 2.0)))))
    r = row_of(plan)
    stem = work / f"shot_{n}"
    cmd = [*UV, "python", "scripts/play_shot.py", str(REPO / r["checkpoint"]), "--club", r["club"], "--hole", args.hole,
           "--ball", f"{ball[0]:.3f}", f"{ball[1]:.3f}", "--aim", f"{plan.aim_deg:.3f}", "--lie", SURFACES[lie],
           "--seed", str(args.seed * 100 + n), "--out", str(stem),
           *(["--cmd", f"{plan.cmd:.3f}", "--command", r.get("command", "carry")] if plan.cmd else [])]
    print(f"[play_hole] shot {n}: {NAMES[plan.club]} from the {SURFACES[lie]}, aim {plan.aim_deg:+.1f} deg"
          + (f", carry {YD * plan.carry:.0f} yd" if plan.carry else ""))
    work.mkdir(parents=True, exist_ok=True)
    with open(work / f"shot_{n}.log", "w") as log:
        subprocess.run(cmd, cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT)
    res = json.loads(stem.with_suffix(".json").read_text())
    clips.append(stem.with_suffix(".mp4") if stem.with_suffix(".mp4").exists() else None)
    return np.array(res["launch"]) if res["launch"] else None


strokes, score = play_hole(hole, caddie, execute, Putter(args.skill), rng)
par = hole.par
to_par = score - par
verdict = {-2: "eagle", -1: "birdie", 0: "par", 1: "bogey", 2: "double bogey"}.get(to_par, f"{to_par:+d}")
json.dump({"hole": hole.name, "par": par, "score": score, "seed": args.seed, "skill": args.skill, "dry": args.dry,
           "strokes": [asdict(s) for s in strokes]}, open(out / "hole.json", "w"), indent=1)


def describe(s) -> str:
    d0 = float(np.linalg.norm(hole.pin - np.array(s.start)))
    if s.putts:
        return f"{s.putts} putt{'s' if s.putts > 1 else ''} from {FT * d0:.0f} ft"
    club = NAMES[s.plan["club"]] + (f" ({YD * s.plan['carry']:.0f} yd carry)" if s.plan.get("carry") else "")
    left = float(np.linalg.norm(hole.pin - np.array(s.rest)))
    end = "out of bounds, 1 stroke penalty" if s.penalty else f"{s.surface}, {YD * left:.0f} yd left"
    return f"{club} from the {s.lie}, {YD * d0:.0f} yd: carry {YD * s.carry:.0f} yd, {end}"


lines = [f"Stroke {s.n}: {describe(s)}" for s in strokes]
summary = f"{hole.name}, par {par}: {score} ({verdict})"
print("\n".join(lines) + f"\n{summary}")

# the hole from above, yards, the tee at the bottom
pts = np.concatenate(hole.shapes["in_bounds"]) * YD
x0, x1, y0, y1 = pts[:, 0].min() - 8, pts[:, 0].max() + 8, pts[:, 1].min() - 8, pts[:, 1].max() + 8


def poly(p, color, extra=""):
    q = " ".join(f"{x * YD:.1f},{-y * YD:.1f}" for x, y in p)
    return f'<polygon points="{q}" fill="{color}" {extra}/>'


svg = [f'<rect x="{x0 - 200}" y="{-y1 - 200}" width="{x1 - x0 + 400}" height="{y1 - y0 + 400}" fill="{COLORS["ob"]}"/>']
for key, color in (("in_bounds", COLORS["rough"]), ("fairway", COLORS["fairway"]), ("tee_box", COLORS["tee"]), ("green", COLORS["green"])):
    svg += [poly(p, color) for p in hole.shapes[key]]
px, py = hole.pin * YD
svg.append(f'<circle cx="{px:.1f}" cy="{-py:.1f}" r="0.9" fill="#111"/><line x1="{px:.1f}" y1="{-py:.1f}" x2="{px:.1f}" '
           f'y2="{-py - 7:.1f}" stroke="#eee" stroke-width="0.5"/><polygon points="{px:.1f},{-py - 7:.1f} {px + 4:.1f},{-py - 6:.1f} '
           f'{px:.1f},{-py - 5:.1f}" fill="#f2d21b"/>')
for s in strokes:
    sx, sy = np.array(s.start) * YD
    if s.putts:
        svg.append(f'<line x1="{sx:.1f}" y1="{-sy:.1f}" x2="{px:.1f}" y2="{-py:.1f}" stroke="#fff" stroke-width="0.6" '
                   f'stroke-dasharray="1.5 1"><title>{html.escape(describe(s))}</title></line>')
        continue
    if s.path:
        p = np.array(s.path)[:, :2] * YD
        q = " ".join(f"{x:.1f},{-y:.1f}" for x, y in p)
        svg.append(f'<polyline points="{q}" fill="none" stroke="#e8321e" stroke-width="0.9"><title>{html.escape(describe(s))}</title></polyline>')
    rx, ry = np.array(s.rest) * YD
    svg.append(f'<circle cx="{rx:.1f}" cy="{-ry:.1f}" r="1.6" fill="#fff" stroke="#111" stroke-width="0.4"/>'
               f'<text x="{rx + 2.5:.1f}" y="{-ry + 1.5:.1f}" font-size="5" fill="#fff">{s.n}</text>')
rows = "".join(f"<tr><td>{s.n}</td><td>{html.escape(describe(s))}</td></tr>" for s in strokes)
page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{hole.name} scorecard</title><style>
:root{{--bg:#f6f6f2;--ink:#1d211b;--muted:#5c6358;--line:#d9dbd2}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151813;--ink:#e9ebe4;--muted:#a3a99c;--line:#2d3229}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:16px;display:grid;grid-template-columns:minmax(0,320px) 1fr;gap:24px}}
@media (max-width:760px){{main{{grid-template-columns:1fr}}}}
svg{{width:100%;height:auto;max-height:88vh;border-radius:8px}} h1{{font-size:20px;margin:0 0 4px}}
p.sub{{color:var(--muted);margin:0 0 16px}} table{{border-collapse:collapse;width:100%}}
td{{border-top:1px solid var(--line);padding:6px 4px;vertical-align:top}} td:first-child{{color:var(--muted);width:2em}}
</style></head><body><main>
<svg viewBox="{x0:.0f} {-y1:.0f} {x1 - x0:.0f} {y1 - y0:.0f}" role="img" aria-label="hole map">{''.join(svg)}</svg>
<section><h1>{html.escape(summary)}</h1><p class="sub">{YD * np.linalg.norm(hole.pin - hole.tee):.0f} yd, putting as
{args.skill}, seed {args.seed}{', dry run (no swings filmed)' if args.dry else ''}. Hover a shot for its line.</p>
<table>{rows}</table></section></main></body></html>"""
(out / "hole.html").write_text(page, encoding="utf-8")

# the film: each shot captioned, then a card with the putts and the score
made = [(s, c) for s, c in zip([s for s in strokes if not s.putts], clips) if c]
if made:
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    font = "fontfile='C\\:/Windows/Fonts/arial.ttf':fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=12"
    inputs, chains = [], []
    for i, (s, clip) in enumerate(made):
        (out / f"cap_{i}.txt").write_text(f"Stroke {s.n}: {describe(s)}", encoding="utf-8")
        inputs += ["-i", str(clip)]
        chains.append(f"[{i}]scale=1280:720,fps=30,setsar=1,drawtext=textfile=cap_{i}.txt:{font}:fontsize=30:x=24:y=24[v{i}];")
    last = strokes[-1]
    card = (f"{describe(last)}\n{summary}" if last.putts else summary)
    (out / "card.txt").write_text(card, encoding="utf-8")
    k = len(made)
    inputs += ["-f", "lavfi", "-i", "color=c=0x1f3d1a:s=1280x720:d=3:r=30"]
    chains.append(f"[{k}]drawtext=textfile=card.txt:{font}:fontsize=44:line_spacing=18:x=(w-tw)/2:y=(h-th)/2,setsar=1[v{k}];")
    graph = "".join(chains) + "".join(f"[v{i}]" for i in range(k + 1)) + f"concat=n={k + 1}:v=1:a=0[o]"
    subprocess.run([ff, "-loglevel", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[o]", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "hole.mp4"], cwd=out, check=True)
    for f in out.glob("*.txt"):
        f.unlink()

if not args.dry:
    index = REPO / "media" / "index.md"
    rel = out.relative_to(REPO / "media").as_posix()
    files = " ".join(f"[{n}]({rel}/{n})" for n in ("hole.mp4", "hole.html") if (out / n).exists())
    with index.open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"| {time.strftime('%Y-%m-%d')} | hole | {hole.name} | seed {args.seed}, putting {args.skill} | {summary} | {files} |\n")
print(f"[play_hole] {out}")
