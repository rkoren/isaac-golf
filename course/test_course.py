"""uv run python -m unittest course.test_course -v"""

import unittest

import numpy as np

from flight import ball as flight_ball
from flight import ground

from .hole import FAIRWAY, GREEN, OB, ROUGH, TEE, Hole, triangulate
from .play import Caddie, Plan, fly_on_hole, launch_for, play_hole
from .putting import Putter

BAG = {  # meters, shaped like envs/golf/bag.json
    "driver": {"carry": 142.0, "total": 171.0, "side": 11.7},
    "7iron": {"carry": 97.6, "total": 96.8, "side": -1.5},
    "pw": {"carry": 72.0, "total": 69.0, "side": -1.9},
    "sw": {"carry": 52.0, "total": 48.0, "side": -1.4},
    "sw_partial": {"cmds": [{"cmd": c, "carry": c * 0.97, "total": c * 0.95, "side": -1.0} for c in (14.0, 23.0, 32.0, 41.0, 50.0)]},
}


def stub(plan: Plan, ball, lie):
    carry = plan.cmd if plan.kind == "partial" else BAG[plan.club]["carry"]
    return launch_for(carry, 14.0 if plan.club == "driver" else 25.0, 2500.0 if plan.club == "driver" else 6000.0)


class TestHole(unittest.TestCase):
    def setUp(self):
        self.h = Hole.load("par4_1")

    def test_surfaces(self):
        codes = self.h.surface_at([[0, 0], [0, 30], [0, 150], [25, 150], [0, 274], [60, 100]])
        self.assertEqual(list(codes), [TEE, ROUGH, FAIRWAY, ROUGH, GREEN, OB])
        self.assertEqual(self.h.green_dist([[0, 274.3]])[0], 0.0)
        self.assertAlmostEqual(self.h.green_dist([[0, 274.3 - 21.9]])[0], 10.0, places=1)

    def test_frames(self):
        p = np.array([[3.0, 40.0]])
        back = self.h.to_hole(self.h.to_local(p, [1.0, 2.0], 17.0), [1.0, 2.0], 17.0)
        np.testing.assert_allclose(back, p, atol=1e-9)
        # aiming right puts a straight-ahead point on the left
        self.assertLess(self.h.to_local([[0.0, 10.0]], [0.0, 0.0], 10.0)[0, 0], 0.0)

    def test_triangulate_concave(self):
        L = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float)
        cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
        area = sum(0.5 * abs(cross(L[b] - L[a], L[c] - L[a])) for a, b, c in triangulate(L))
        self.assertAlmostEqual(area, 3.0)


class TestGround(unittest.TestCase):
    def _land(self):
        x = launch_for(140.0, 14.0, 2500.0)
        out = flight_ball.fly(x[None, :3], x[None, 3:6])
        return out["land_pos"][:, :2], out["land_vel"], out["land_spin"]

    def test_one_surface_is_run(self):
        xy, v, w = self._land()
        a = ground.run(v, w)
        b = ground.run_on(xy, v, w, [ground.FAIRWAY], lambda p: np.zeros(len(p), dtype=int))
        np.testing.assert_allclose(xy + a["rest"], b["rest"], atol=1e-9)

    def test_green_runs_further_rough_less(self):
        xy, v, w = self._land()
        one = lambda s: ground.run_on(xy, v, w, [s], lambda p: np.zeros(len(p), dtype=int))["rest"][0, 1]
        self.assertGreater(one(ground.GREEN), one(ground.FAIRWAY))
        self.assertLess(one(ground.ROUGH), one(ground.FAIRWAY))
        # fairway then green from 1 m past the first bounce: further than the fairway alone
        y0 = xy[0, 1] + 1.0
        mixed = ground.run_on(xy, v, w, [ground.FAIRWAY, ground.GREEN], lambda p: (p[:, 1] > y0).astype(int))
        self.assertGreater(mixed["rest"][0, 1], one(ground.FAIRWAY))
        self.assertEqual(mixed["surface"][0], 1)


class TestPutting(unittest.TestCase):
    def test_published_points(self):
        ft = 1.0 / 3.28084
        self.assertAlmostEqual(Putter("tour").one(8 * ft), 0.5, places=2)
        self.assertAlmostEqual(Putter("am90").one(5 * ft), 0.5, places=2)
        for skill, d2 in (("tour", 33), ("am90", 19)):
            p = Putter(skill)
            self.assertAlmostEqual(p.one(d2 * ft), p.three(d2 * ft), places=3)  # averages two putts there
            self.assertAlmostEqual(p.expected(d2 * ft), 2.0, places=3)

    def test_monotone_and_skill_order(self):
        ds = np.linspace(0.3, 25.0, 40)
        for skill in ("tour", "am80", "am90", "am110"):
            e = [Putter(skill).expected(d) for d in ds]
            self.assertTrue(np.all(np.diff(e) >= -1e-9), skill)
        self.assertLess(Putter("tour").expected(6.0), Putter("am90").expected(6.0))

    def test_sampling_matches_expected(self):
        p, rng = Putter("am90"), np.random.default_rng(0)
        for d in (1.0, 5.0, 12.0):
            mean = np.mean([p.sample(d, rng) for _ in range(20000)])
            self.assertAlmostEqual(mean, p.expected(d), delta=0.02)


class TestPlay(unittest.TestCase):
    def setUp(self):
        self.h = Hole.load("par4_1")
        self.c = Caddie(self.h, BAG)

    def test_caddie(self):
        self.assertEqual(self.c.plan(self.h.tee, TEE).club, "driver")
        self.assertLess(self.c.plan(self.h.tee, TEE).aim_deg, 0.0)  # it slices: aim left
        self.assertEqual(self.c.plan(self.h.pin - [0.0, 97.0], FAIRWAY).club, "7iron")
        p = self.c.plan(self.h.pin - [0.0, 30.0], FAIRWAY)
        self.assertEqual((p.kind, p.club), ("partial", "sw_partial"))
        self.assertGreater(p.cmd, 29.0)  # the calibration carries 97% of the command
        self.assertEqual(self.c.plan(self.h.pin - [0.0, 5.0], GREEN).kind, "putt")
        self.assertEqual(self.c.plan(np.array([0.0, 274.3 - 12.4]), FAIRWAY).kind, "putt")  # 0.5 m off the green: fringe

    def test_on_line_shot_lands_on_line(self):
        shot = fly_on_hole(self.h, launch_for(100.0), self.h.tee, 0.0, TEE)
        self.assertAlmostEqual(shot["rest"][0], 0.0, places=6)
        self.assertAlmostEqual(shot["carry"], 100.0, delta=0.5)
        rough = fly_on_hole(self.h, launch_for(100.0), self.h.tee, 0.0, ROUGH)
        self.assertLess(rough["carry"], shot["carry"])

    def test_round_finishes(self):
        strokes, score = play_hole(self.h, self.c, stub, Putter("am90"), np.random.default_rng(1))
        self.assertTrue(4 <= score <= 7, score)
        self.assertEqual(strokes[-1].surface, "hole")
        self.assertEqual(score, sum(1 for s in strokes if not s.putts) + strokes[-1].putts + sum(s.penalty for s in strokes))

    def test_out_of_bounds(self):
        calls = []

        def wild(plan, ball, lie):
            calls.append(plan.club)
            if len(calls) == 1:
                return launch_for(150.0, 14.0, 2500.0, azimuth=40.0)  # way right, out of bounds
            return stub(plan, ball, lie)

        strokes, score = play_hole(self.h, self.c, wild, Putter("am90"), np.random.default_rng(1))
        self.assertEqual(strokes[0].surface, "ob")
        self.assertEqual(strokes[0].penalty, 1)
        self.assertEqual(strokes[1].start, strokes[0].start)  # stroke and distance: same spot
        self.assertEqual(calls[1], "driver")


if __name__ == "__main__":
    unittest.main()
