"""Train the action-causal model on one task, on one GPU.

    python train_action_causal.py <data.h5> <run_dir> --task cube
    python train_action_causal.py <pusht_expert_train.h5> <run_dir> --task pusht --action-stats <action_stats.json>

INTACT's single-task cell (src/protocol.py) and training loop (src/train_mixed.py) with the action-causal losses
(src/model/action_causal.py), from random weights.

Cube, Reacher and TwoRoom use INTACT's setup: batch 256, its 90/10 random window split, action statistics from the
data, one pass over the training windows.

PushT's file holds 185 demos, each stored as one clean run followed by 100 noisy replays. A random window split would
put near-copies on both sides, so 15 whole demos are held out with all their replays, and the batch is 128. Its action
statistics are given: use the action_stats.json of a published INTACT PushT checkpoint.

A run folder that holds last.ckpt is resumed. Raising --epochs continues on the longer schedule; to extend a finished
run, delete its COMPLETE.json first.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "model")]
import protocol  # noqa: E402

PUSHT_REPLAYS = 101   # episodes in a row per PushT demo: the clean run and its noisy replays
PUSHT_HOLDOUT = (2, 7, 13, 31, 46, 53, 88, 92, 109, 111, 117, 145, 146, 166, 179)


def make_cell(task: str, stats: dict | None = None, *, batch: int | None = None, seed: int = 3072, epochs: int = 1,
              workers: int = 6, prefetch: int = 2, precision: str = "bf16", checkpoint_encoder: bool = False) -> dict:
    """INTACT's single-task cell with the action-causal losses, for one GPU."""
    from action_causal import settings
    batch = batch or (128 if task == "pusht" else protocol.COMMON["global_batch"])
    cell = dict(protocol.cells((seed,))[f"INTACT_{task.upper()}_S{seed}"])
    cell.update(world_size=1, micro_batch=batch, global_batch=batch, epochs=epochs, workers=workers,
                prefetch_factor=prefetch, precision=precision, checkpoint_encoder=checkpoint_encoder,
                execution="sadl_fast" if precision == "bf16" else None, action_causal=settings())
    if task == "pusht":
        cell.update(train_fraction=1.0, holdout_demos=list(PUSHT_HOLDOUT), replays=PUSHT_REPLAYS)
    if stats is not None:
        cell.update(action_stats=dict(mean=stats["mean"], std=stats["std"]))
    protocol.validate(cell)
    return cell


def check_pusht_layout(path: Path) -> None:
    """Stop unless the file is blocks of PUSHT_REPLAYS episodes that share a start state."""
    import h5py
    import numpy as np
    with h5py.File(path) as h:
        starts = h["state"][:][h["ep_offset"][:]]
    if len(starts) % PUSHT_REPLAYS:
        raise SystemExit(f"{len(starts)} episodes is not a multiple of {PUSHT_REPLAYS}")
    blocks = starts.reshape(-1, PUSHT_REPLAYS, starts.shape[-1])
    if np.abs(blocks - blocks[:, :1]).max() > 0.05:
        raise SystemExit("episodes are not stored in blocks with one start state per demo")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--task", choices=protocol.FOUR, required=True)
    p.add_argument("--action-stats", type=Path, help="required for pusht; other tasks compute them from the data")
    p.add_argument("--batch", type=int, help="default 128 for pusht, INTACT's 256 for the other tasks")
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--epochs", type=int, default=1, help="passes over the training windows")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--prefetch", type=int, default=2, help="batches queued per worker")
    p.add_argument("--stop-after", type=int, help="stop after this many steps, on the full run's schedule; "
                   "tools/export_checkpoint.py turns the saved state into a checkpoint")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--checkpoint-encoder", action="store_true", help="ViT gradient checkpointing, to save memory")
    a = p.parse_args()
    if a.task == "pusht":
        if not a.action_stats:
            p.error("--action-stats is required for pusht")
        check_pusht_layout(a.data)
    if a.epochs < 1:
        p.error("--epochs must be >= 1")
    run = a.run.expanduser().resolve()
    if (run / "COMPLETE.json").exists():
        print(f"already complete: {run}")
        return
    stats = json.loads(a.action_stats.read_text()) if a.action_stats else None
    cell = make_cell(a.task, stats, batch=a.batch, seed=a.seed, epochs=a.epochs, workers=a.workers,
                     prefetch=a.prefetch, precision=a.precision, checkpoint_encoder=a.checkpoint_encoder)
    run.mkdir(parents=True, exist_ok=True)
    (run / "matrix.json").write_text(json.dumps({cell["id"]: cell}, indent=2) + "\n")
    (run / "manifest.json").write_text(json.dumps({a.task: {"train": str(a.data.resolve())}}) + "\n")
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", INTACT_HDF5_STRIDED_READ="1",
               INTACT_SKIP_UNUSED_PATCH_MEAN="1")
    command = [sys.executable, str(ROOT / "src" / "train_mixed.py"), "--matrix", str(run / "matrix.json"),
               "--cell", cell["id"], "--datasets", str(run / "manifest.json"), "--output", str(run)]
    if a.stop_after:
        command += ["--stop-after", str(a.stop_after)]
    if (run / "last.ckpt").exists():
        command.append("--resume")
    elif (run / "contract.json").exists():
        command.append("--restart-unstarted")
    sys.exit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
