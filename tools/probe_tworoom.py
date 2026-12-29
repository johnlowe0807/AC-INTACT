"""Linear probes for where the agent is in TwoRoom, read from a frozen encoder.

    python tools/probe_tworoom.py <tworoom.h5> --model INTACT=<export dir> --model Ours=<export dir> \
        [--fit 200 5000] [--test 1000] [--seed 0] [--out probes.json]

Each frame comes from a different episode, so no episode is in both the fit and the test set. Every model sees the same
frames. Targets: y, x within the room, x overall (ridge regression, R^2 and mean absolute error in pixels) and which room
(logistic regression, accuracy). Regularization is chosen by cross-validation on the fit frames only. The probes read z,
the projected latent the planner uses, in evaluation mode.

The dividing wall is vertical, at x = 112 of 224 pixels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filter)
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "model")]
WALL = 112
MEAN, STD = (.485, .456, .406), (.229, .224, .225)   # ImageNet, as eval/protocol.py img_transform


def sample(data: Path, count: int, seed: int):
    """(frames [N, 224, 224, 3] uint8, agent positions [N, 2]), one random frame from each of N episodes."""
    rng = np.random.default_rng(seed)
    with h5py.File(data) as h:
        offset, length = h["ep_offset"][:], h["ep_len"][:]
        if count > len(offset):
            raise SystemExit(f"{count} frames need {count} episodes; the file has {len(offset)}")
        episodes = rng.permutation(len(offset))[:count]
        rows = offset[episodes] + (rng.random(count) * length[episodes]).astype(int)
        frames = np.stack([h["pixels"][r] for r in rows])
        return frames, h["pos_agent"][:][rows]


def load(folder: Path):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    config = folder / "config.json"
    config = json.loads(config.read_text()) if config.exists() else OmegaConf.load(folder / "config.yaml")
    model = instantiate(OmegaConf.create(config))
    model.load_state_dict(torch.load(folder / "weights_epoch_1.pt", map_location="cpu", weights_only=False), strict=True)
    return model.eval()


@torch.no_grad()
def latents(model, frames, device: str, batch: int = 64):
    model.to(device)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD))
    out = []
    for i in range(0, len(frames), batch):
        pixels = torch.from_numpy(frames[i:i + batch]).permute(0, 3, 1, 2).float() / 255
        h = model.encoder(((pixels - mean) / std).to(device), interpolate_pos_encoding=True).last_hidden_state[:, 0]
        out.append(model.projector(h).float().cpu())
    return torch.cat(out).numpy()


def probe(z, position, fit: int, test: int) -> dict:
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x, y = position[:, 0], position[:, 1]
    room = (x > WALL).astype(int)
    train, held = slice(0, fit), slice(len(z) - test, None)
    result = {}
    for name, target in (("y", y), ("x_in_room", x - WALL * room), ("x", x)):
        guess = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-4, 5, 28))).fit(z[train], target[train]).predict(z[held])
        result[name] = dict(r2=float(r2_score(target[held], guess)), mae=float(np.abs(guess - target[held]).mean()))
    classifier = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, max_iter=3000)).fit(z[train], room[train])
    result["room_accuracy"] = float(classifier.score(z[held], room[held]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--model", action="append", required=True, metavar="NAME=DIR", help="export folder; repeatable")
    p.add_argument("--fit", type=int, nargs="+", default=[200, 5000], help="frames to fit on; one row per value")
    p.add_argument("--test", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0, help="which frames are drawn")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    start = time.time()
    frames, position = sample(a.data, max(a.fit) + a.test, a.seed)
    right = float((position[:, 0] > WALL).mean())
    print(f"{len(frames)} frames, {100 * right:.1f}% in the right room, read in {time.time() - start:.0f} s", flush=True)
    results = dict(fit=a.fit, test=a.test, seed=a.seed, right_room=right, models={})
    print("| model | fit frames | y R2 | x in room R2 | x R2 | room accuracy |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for item in a.model:
        name, folder = item.split("=", 1)
        z = latents(load(Path(folder).expanduser()), frames, a.device)
        results["models"][name] = {}
        for fit in a.fit:
            r = results["models"][name][str(fit)] = probe(z, position, fit, a.test)
            print(f"| {name} | {fit} | {r['y']['r2']:.3f} | {r['x_in_room']['r2']:.3f} | {r['x']['r2']:.3f} | "
                  f"{100 * r['room_accuracy']:.1f}% |", flush=True)
    print(f"done in {time.time() - start:.0f} s")
    if a.out:
        a.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
