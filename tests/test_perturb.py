"""Unit tests for eval/perturb.py: camera, actuation and physics perturbations.

    python tests/test_perturb.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval")]
import perturb  # noqa: E402

N, H, W = 64, 8, 8


class Recorder:
    """A stand-in policy: remembers what it was shown and returns a known action per call."""

    def __init__(self):
        self.seen, self.calls = [], 0

    def get_action(self, info_dict, **kwargs):
        self.seen.append(np.asarray(info_dict["pixels"]).copy())
        self.calls += 1
        return np.full((N, 2), float(self.calls), dtype=np.float32)


def frames(step=0, dtype=np.uint8):
    rng = np.random.default_rng(step)
    return rng.integers(30, 220, size=(N, 1, H, W, 3)).astype(dtype)


def info(step=0, dtype=np.uint8):
    return {"pixels": frames(step, dtype), "goal": np.zeros((N, 1, H, W, 3), dtype), "action": np.zeros((N, 2))}


def wrap(spec, policy=None, envs=(), seed=42):
    return perturb.PerturbedPolicy(policy or Recorder(), list(envs), spec, seed)


class Parse(unittest.TestCase):
    def test_accepts_every_kind(self):
        for spec in ("nudge:20", "friction:3", "damping:0.5", "pixels:25", "blank:0.2", "lag:3", "delay:5"):
            self.assertEqual(perturb.parse(spec)[0], spec.split(":")[0])

    def test_rejects_bad_values(self):
        for spec in ("weight:3", "pixels", "blank:1.5", "lag:-1", "lag:1.5", "delay:2.5", "delay:-1", "pixels:-3"):
            with self.assertRaises(ValueError, msg=spec):
                perturb.parse(spec)


class Camera(unittest.TestCase):
    def test_pixel_noise_size_dtype_and_clean_world(self):
        world = info()
        clean = world["pixels"].copy()
        p = wrap("pixels:25")
        p.get_action(world)
        seen = p.policy.seen[0]
        self.assertEqual(seen.dtype, np.uint8)
        self.assertEqual(seen.shape, clean.shape)
        noise = seen.astype(float) - clean
        self.assertAlmostEqual(noise.std(), 25, delta=1.0)    # frames sit in 30..220, so little clipping
        self.assertAlmostEqual(noise.mean(), 0, delta=0.5)
        np.testing.assert_array_equal(world["pixels"], clean)   # the world's own frames are untouched

    def test_pixel_noise_on_unit_float_frames(self):
        world = info(dtype=np.float32)
        world["pixels"] /= 255.0
        p = wrap("pixels:25")
        p.get_action(world)
        noise = p.policy.seen[0] - world["pixels"]
        self.assertAlmostEqual(noise.std(), 25 / 255, delta=0.005)
        self.assertTrue((p.policy.seen[0] >= 0).all() and (p.policy.seen[0] <= 1).all())

    def test_noise_is_the_same_for_every_controller(self):
        a, b = wrap("pixels:25"), wrap("pixels:25")
        for step in range(3):
            a.get_action(info(step))
            b.get_action(info(step))
        for x, y in zip(a.policy.seen, b.policy.seen):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(a.policy.seen[0] - frames(0).astype(float),
                                        a.policy.seen[1] - frames(1).astype(float)))   # fresh noise per frame
        c = wrap("pixels:25", seed=1)
        c.get_action(info(0))
        self.assertFalse(np.array_equal(a.policy.seen[0], c.policy.seen[0]))   # the seed changes it

    def test_blank(self):
        p = wrap("blank:1")
        p.get_action(info())
        self.assertEqual(int(p.policy.seen[0].max()), 0)
        p = wrap("blank:0")
        p.get_action(info())
        np.testing.assert_array_equal(p.policy.seen[0], frames(0))
        p = wrap("blank:0.5")
        p.get_action(info())
        black = (p.policy.seen[0].reshape(N, -1).max(1) == 0)
        self.assertTrue(10 < black.sum() < 54)
        np.testing.assert_array_equal(p.policy.seen[0][~black], frames(0)[~black])

    def test_lag(self):
        p = wrap("lag:2")
        for step in range(5):
            p.get_action(info(step))
        for step, seen in enumerate(p.policy.seen):   # the first frame until two older ones exist, then t - 2
            np.testing.assert_array_equal(seen, frames(max(step - 2, 0)))
        p = wrap("lag:0")
        for step in range(3):
            p.get_action(info(step))
        for step, seen in enumerate(p.policy.seen):
            np.testing.assert_array_equal(seen, frames(step))


class Delay(unittest.TestCase):
    def test_actions_arrive_late_and_start_still(self):
        p = wrap("delay:2")
        out = [p.get_action(info(step))[0, 0] for step in range(5)]
        self.assertEqual(out, [0.0, 0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(p.policy.seen[0], frames(0))   # the camera is untouched

    def test_zero_delay_is_a_pass_through(self):
        p = wrap("delay:0")
        self.assertEqual([p.get_action(info(s))[0, 0] for s in range(3)], [1.0, 2.0, 3.0])


class Physics(unittest.TestCase):
    def env(self):
        shapes = [SimpleNamespace(friction=0.0) for _ in range(2)]
        return SimpleNamespace(unwrapped=SimpleNamespace(
            block=SimpleNamespace(shapes=shapes[:1]), agent=SimpleNamespace(shapes=shapes[1:]),
            space=SimpleNamespace(damping=0.0)))

    def test_friction_and_damping(self):
        e = self.env()
        p = wrap("friction:4", envs=[e])
        world = info()
        p.get_action(world)
        self.assertEqual([s.friction for s in (*e.unwrapped.block.shapes, *e.unwrapped.agent.shapes)], [2.0, 2.0])
        np.testing.assert_array_equal(p.policy.seen[0], frames(0))   # physics leaves the camera alone
        e = self.env()
        wrap("damping:0.5", envs=[e]).get_action(info())
        self.assertEqual(e.unwrapped.space.damping, 0.5)

    def test_mujoco_physics_and_unsupported_error(self):
        mj = SimpleNamespace(geom_friction=np.ones((4, 3)), dof_damping=np.ones(6), body_mass=np.ones(5))
        dmc_env = SimpleNamespace(unwrapped=SimpleNamespace(physics=SimpleNamespace(model=mj)),
                                  env=SimpleNamespace(physics=SimpleNamespace(model=mj)))
        wrap("friction:2+damping:1.5+mass:1.25", envs=[dmc_env]).get_action(info())
        np.testing.assert_allclose(mj.geom_friction, 2.0)
        np.testing.assert_allclose(mj.dof_damping, 1.5)
        np.testing.assert_allclose(mj.body_mass, 1.25)
        # mass on PushT (no MuJoCo model) must fail loudly rather than silently no-op
        with self.assertRaises(ValueError):
            wrap("mass:1.5", envs=[self.env()]).get_action(info())


class Sim2Real(unittest.TestCase):
    def test_parse_spec_profiles_composition_and_validation(self):
        for name in perturb.PROFILES:
            terms = perturb.parse_spec(name)
            self.assertGreaterEqual(len(terms), 4)
        combo = dict(perturb.parse_spec("sim2real_mild+friction:2"))
        self.assertEqual(combo["light"], 0.25)
        self.assertEqual(combo["gain"], 0.9)
        self.assertEqual(combo["friction"], 2.0)
        for bad in ("sim2real_mild+lag:5", "gain:0", "gain:-1", "mass:0", "light:1.5",
                    "occlude:-0.1", "freeze:1.2", "blur:-0.5", "shift:-1", "deadzone:-0.1"):
            with self.assertRaises(ValueError, msg=bad):
                perturb.parse_spec(bad)

    def test_camera_axes_preserve_shape_dtype_and_determinism(self):
        for spec in ("light:0.3", "color:0.2", "blur:1.2", "shift:2", "occlude:0.2", "freeze:0.5"):
            for dtype, div in ((np.uint8, 1.0), (np.float32, 255.0)):
                w0, w1 = info(0, dtype), info(1, dtype)
                w0["pixels"] = (w0["pixels"] / div).astype(dtype)
                w1["pixels"] = (w1["pixels"] / div).astype(dtype)
                clean0 = w0["pixels"].copy()
                a, b = wrap(spec, seed=7), wrap(spec, seed=7)
                for w in (w0, w1):
                    a.get_action(w)
                    b.get_action(w)
                np.testing.assert_array_equal(w0["pixels"], clean0)
                for x, y in zip(a.policy.seen, b.policy.seen):
                    self.assertEqual(x.dtype, dtype)
                    self.assertEqual(x.shape, clean0.shape)
                    np.testing.assert_array_equal(x, y)
                # Ensure the perturbation actually modified frames (on step 1 for freeze)
                idx = 1 if spec.startswith("freeze") else 0
                ref = w1["pixels"] if idx == 1 else clean0
                self.assertFalse(np.array_equal(a.policy.seen[idx], ref), f"{spec} ({dtype}) was a no-op")

    def test_actuation_axes_and_action_block_bias(self):
        class ConstPolicy:
            def __init__(self, val):
                self.val = val
            def get_action(self, info_dict, **kwargs):
                return self.val.copy()

        act = np.full((N, 5, 2), 0.5, dtype=np.float32)
        p = wrap("gain:0.8", policy=ConstPolicy(act))
        np.testing.assert_allclose(p.get_action(info()), 0.4, atol=1e-6)

        small = np.array([[0.05, -0.2], [-0.04, 0.3]], dtype=np.float32)
        p = wrap("deadzone:0.1", policy=ConstPolicy(small))
        np.testing.assert_allclose(p.get_action(info()), [[0.0, -0.2], [0.0, 0.3]])

        p = wrap("bias:0.2", policy=ConstPolicy(np.zeros((N, 5, 2), dtype=np.float32)))
        b0, b1 = p.get_action(info(0)), p.get_action(info(1))
        np.testing.assert_array_equal(b0, b1)             # constant across steps of an episode
        np.testing.assert_array_equal(b0[:, 0], b0[:, 4]) # constant across horizon sub-steps
        self.assertGreater(float(np.abs(b0).max()), 0.05)

        p = wrap("act_noise:0.1", policy=ConstPolicy(np.zeros((N, 2), dtype=np.float32)))
        n0, n1 = p.get_action(info(0)), p.get_action(info(1))
        self.assertAlmostEqual(float(n0.std()), 0.1, delta=0.03)
        self.assertFalse(np.array_equal(n0, n1))

    def test_composed_profile_and_env_offset_batching(self):
        a = perturb.PerturbedPolicy(Recorder(), [], "sim2real_hard", seed=42, env_offset=0)
        b = perturb.PerturbedPolicy(Recorder(), [], "sim2real_hard", seed=42, env_offset=0)
        c = perturb.PerturbedPolicy(Recorder(), [], "sim2real_hard", seed=42, env_offset=25)
        for step in range(4):
            w = info(step)
            oa, ob, oc = a.get_action(w), b.get_action(w), c.get_action(w)
            np.testing.assert_array_equal(oa, ob)
            np.testing.assert_array_equal(a.policy.seen[step], b.policy.seen[step])
            if step >= 2:
                self.assertFalse(np.array_equal(oa, oc))


if __name__ == "__main__":
    unittest.main()
