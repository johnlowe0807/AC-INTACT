"""Action-causal training on the CPU: starting weights, warmup, and which losses reach which weights.

    python tests/test_action_causal.py

Runs INTACT's own setup and training step (src/train_mixed.py, src/engine.py) on a small synthetic dataset, with FP32
and math attention.
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "model"), str(ROOT)]
import action_causal  # noqa: E402
import train_mixed  # noqa: E402
from engine import MixedModel, backward_step  # noqa: E402
from sampling import GlobalBatches, MixedDataset, collate_mixed, epoch_order  # noqa: E402
from train_action_causal import make_cell  # noqa: E402

BATCH = 8
ENCODER = ("encoder.", "projector.")


def write_data(path, episodes=4, length=60):
    """`episodes` random episodes in the training files' layout, 2 action dimensions."""
    rng = np.random.default_rng(0)
    rows = episodes * length
    with h5py.File(path, "w") as h:
        h["pixels"] = rng.integers(0, 256, (rows, 224, 224, 3), dtype=np.uint8)
        h["action"] = rng.normal(size=(rows, 2)).astype(np.float32)
        h["ep_len"] = np.full(episodes, length, np.int32)
        h["ep_offset"] = np.arange(episodes, dtype=np.int64) * length
        h["episode_idx"] = np.repeat(np.arange(episodes), length)
        h["step_idx"] = np.tile(np.arange(length), episodes)


class Run:
    def __init__(self, data, intact=False, **changes):
        c = make_cell("pusht", dict(mean=[0.0, 0.0], std=[1.0, 1.0]), batch=BATCH, workers=0)
        c.update(execution=None, encoder_sdpa="all_math", predictor_sdpa="math", precision="fp32",
                 holdout_demos=[1], replays=2)
        c["action_causal"].update(changes)
        if intact:
            del c["action_causal"]
        with tempfile.TemporaryDirectory() as out:
            self.cfgs, self.datasets, _, models = train_mixed.configure(c, {"pusht": {"train": str(data)}}, Path(out), 0)
            self.train_windows = np.load(Path(out) / "splits" / "pusht_train.npy")
        self.c, self.model = c, models[0]
        self.mixed = MixedModel(models, self.cfgs, c).train()

    def batch(self):
        order = epoch_order([len(self.datasets[0])], "balanced", self.c["seed"])
        data = MixedDataset(self.datasets)
        return collate_mixed([data[r] for r in next(iter(GlobalBatches(order, 1, 0, BATCH, 1)))])

    def step(self, batch, number=400):
        torch.manual_seed(0)
        for p in self.model.parameters():
            p.grad = None
        log = backward_step(self.mixed, [batch], number)
        return log, {n: p.grad.clone() for n, p in self.model.named_parameters() if p.grad is not None}

    def forward_loss_only(self):
        self.cfgs[0].loss.intent.local_weight = self.cfgs[0].loss.intent.goal_weight = 0.0
        self.mixed.contract["action_causal"]["inv_weight"] = 0.0
        return self


class TrainingStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.data = Path(cls.folder.name) / "data.h5"
        write_data(cls.data)
        cls.run_ = Run(cls.data)
        cls.start = copy.deepcopy(cls.run_.model.state_dict())
        cls.batch = cls.run_.batch()

    def test_starting_weights_are_intacts(self):
        intact = Run(self.data, intact=True).model.state_dict()
        self.assertEqual({k for k in self.start if not k.startswith("inv_head.")}, set(intact))
        for k, v in intact.items():
            self.assertTrue(torch.equal(self.start[k], v), k)

    def test_held_out_demo_never_trains(self):
        clips = self.run_.datasets[0].dataset.index_source.clip_indices
        self.assertEqual({clips[i][0] // 2 for i in self.run_.train_windows}, {0})

    def test_regularizers_add_no_gradient(self):
        self.assertEqual(self.run_.mixed.regularizer.output_weight, 0.0)
        self.assertEqual(self.run_.mixed.regularizer.bridge_weight, 0.0)

    def test_forward_loss_trains_the_predictor_only(self):
        _, grads = Run(self.data, bridge_weight=0.0).forward_loss_only().step(self.batch)
        moved = {k for k, g in grads.items() if g.abs().max() > 0}
        self.assertTrue(any(k.startswith("pred_proj.") for k in moved))
        self.assertFalse([k for k in moved if k.startswith(ENCODER)])

    def test_action_losses_reach_the_encoder(self):
        _, grads = self.run_.step(self.batch)
        for prefix in ENCODER + ("inv_head.",):
            self.assertTrue(any(g.abs().max() > 0 for k, g in grads.items() if k.startswith(prefix)), prefix)

    def test_bridge_reaches_the_trunk_only(self):
        log, bridged = Run(self.data).forward_loss_only().step(self.batch)
        _, plain = Run(self.data, bridge_weight=0.0).forward_loss_only().step(self.batch)
        self.assertGreater(float(log["causal_bridge_loss"]), 0.0)
        zero = lambda k: torch.zeros_like(bridged[k])  # noqa: E731
        moved = {k for k in bridged if not torch.equal(bridged[k], plain.get(k, zero(k)))}
        self.assertTrue(moved)
        self.assertFalse([k for k in moved if not k.startswith("encoder.")])

    def test_planner_pairs_latents_with_actions_as_training_does(self):
        """The Direct planner's rollout must give the training predictor's output for the same latents and actions."""
        model = copy.deepcopy(self.run_.model).eval()
        z, actions, before = torch.randn(2, 1, 192), torch.randn(2, 5, model.max_action_dim), \
            torch.randn(2, 1, model.max_action_dim)
        with torch.no_grad():
            planned, history, expected = z, before, z
            for i in range(5):
                planned, history = model.rollout_one_step(planned, actions[:, i], history, 3)
                window = slice(max(0, i - 2), i + 1)
                step = model.predict(expected[:, window], model.action_encoder(actions[:, window]))[:, -1:]
                expected = torch.cat([expected, step], 1)
        self.assertTrue(torch.allclose(planned, expected, atol=1e-5))
        self.assertTrue(torch.equal(history[:, -1], actions[:, 4]))   # the actor's previous action

    def test_warmup(self):
        for step, live in ((299, 0.0), (300, 1.0)):
            log, _ = self.run_.step(self.batch, step)
            weights = self.run_.mixed.causal_state[0]
            self.assertEqual(float(log["causal_tension_weights_live"]), live)
            self.assertEqual(torch.equal(weights, torch.ones_like(weights)), not live)
            self.assertFalse(weights.requires_grad)
            self.assertAlmostEqual(float(weights.mean()), 1.0, places=5)

    def test_clip_gradients_separates_encoder_and_policy(self):
        for target in (self.run_.model, self.run_.mixed):
            target.zero_grad()
            named = dict(target.named_parameters())
            inverse = next(p for n, p in named.items() if "inv_head." in n)
            actor = next(p for n, p in named.items() if "intent_actor." in n)
            inverse.grad, actor.grad = torch.full_like(inverse, 10.0), torch.full_like(actor, 5e-4)
            before = actor.grad.clone()
            largest, encoder, policy = action_causal.clip_gradients(target, 1.0)
            self.assertGreater(float(encoder), 10.0)
            self.assertLess(float(policy), 1.0)
            self.assertEqual(float(largest), float(encoder))
            self.assertAlmostEqual(float(inverse.grad.norm()), 1.0, places=3)
            torch.testing.assert_close(actor.grad, before)


class Losses(unittest.TestCase):
    def test_weight_formula(self):
        s = action_causal.settings()
        tau = torch.tensor([[0.0, 1.0, 2.0, 40.0]])
        w = action_causal.tension_weights(tau, s)
        raw = (tau / tau.mean()).clamp(0.25, 4.0)
        torch.testing.assert_close(w, raw / raw.mean())
        self.assertTrue(torch.equal(action_causal.tension_weights(torch.zeros(2, 3), s), torch.ones(2, 3)))

    def test_settings_validation(self):
        for bad in (dict(inv_weight=-1), dict(w_min=0), dict(w_max=0.5), dict(inv_hidden=0), dict(bridge_weight=-1)):
            with self.assertRaises(ValueError, msg=bad):
                action_causal.settings(**bad)

    def test_bridge_is_one_sided(self):
        from types import SimpleNamespace
        regularizer = SimpleNamespace(snr=9.0, eps=1e-6, ridge=1e-3)
        torch.manual_seed(0)
        b, t, d, w = 64, 8, 192, torch.ones(64, 7)
        narrow = (torch.randn(b, t, 4) @ torch.randn(4, d)).requires_grad_()
        wide = (torch.randn(b, t - 1, 32) @ torch.randn(32, d)).requires_grad_()
        loss, _ = action_causal.action_bridge(regularizer, narrow, wide, w, 0.01)
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertGreater(float(narrow.grad.abs().max()), 0.0)
        self.assertIsNone(wide.grad)
        full = torch.randn(b, t, d)
        self.assertEqual(float(action_causal.action_bridge(regularizer, full, full[:, :-1], w, 0.01)[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
