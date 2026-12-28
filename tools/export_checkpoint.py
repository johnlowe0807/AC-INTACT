"""Export a run's resumable training state (last.ckpt) as an evaluation folder, without touching the run.

    python tools/export_checkpoint.py <run_dir> <out_dir> [--state last.ckpt]

A run stopped with --stop-after keeps only last.ckpt and exports nothing. This writes what the end of training would:
<out_dir>/exports/<task>/{weights_epoch_1.pt, config.json, config.yaml, action_stats.json} for evaluate.py --checkpoint
<out_dir>/exports/<task>, and <out_dir>/matrix.json. The model config comes from
the run's own cell through src/train_mixed.py configure; out_dir/step.json records the training step.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "model"), str(ROOT), str(ROOT / "tools")]
import train_mixed  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--state", default="last.ckpt")
    a = p.parse_args()
    from omegaconf import OmegaConf
    run, out = a.run.expanduser().resolve(), a.out.expanduser().resolve()
    matrix = json.loads((run / "matrix.json").read_text())
    c = dict(next(iter(matrix.values())))
    paths = json.loads((run / "manifest.json").read_text())
    state = torch.load(run / a.state, map_location="cpu", weights_only=False)
    if state["contract"] != json.loads((run / "contract.json").read_text()):
        raise SystemExit("the saved state's contract differs from the run's contract.json")
    prefix = "models.0."
    weights = {k[len(prefix):]: v for k, v in state["model"].items() if k.startswith(prefix)}
    with tempfile.TemporaryDirectory() as scratch:
        # The fast kernels change how training runs, not what is exported, and import only on CUDA machines.
        cfgs, _, _, models = train_mixed.configure({**c, "execution": None}, paths, Path(scratch), 0)
    models[0].load_state_dict(weights, strict=True)   # the weights fit the model the cell builds
    out.mkdir(parents=True, exist_ok=True)
    for task, cfg in zip(c["tasks"], cfgs):
        target = out / "exports" / task
        target.mkdir(parents=True, exist_ok=True)
        torch.save(weights, target / "weights_epoch_1.pt")
        (target / "config.json").write_text(json.dumps(OmegaConf.to_container(cfg.model, resolve=True)) + "\n")
        OmegaConf.save(cfg.model, target / "config.yaml", resolve=True)
        shutil.copy(run / "action_stats" / f"{task}.json", target / "action_stats.json")
    shutil.copy(run / "matrix.json", out / "matrix.json")
    (out / "step.json").write_text(json.dumps(dict(step=state["next_step"], source=str(run / a.state))) + "\n")
    print(f"exported step {state['next_step']} to {out}")


if __name__ == "__main__":
    main()
