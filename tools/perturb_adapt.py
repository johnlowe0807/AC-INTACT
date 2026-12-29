"""Adaptation to a perturbation: how fast a trained model recovers from a perturbation when fine-tuned, whole and
unfrozen, on a few demos collected under it. Everything runs in the simulator; no real robot is involved.

    python tools/perturb_adapt.py manifest <task data.h5> <eval data.h5 | episodes.json> <out manifest.json>
    python tools/perturb_adapt.py collect --teleop <export dir> --task pusht --data-dir <dir> --perturb full_hard \
        --manifest <manifest.json> --out <demos.h5> [--seed 1000] [--attempts 80] [--keep 25]
    python tools/perturb_adapt.py finetune --model NAME=<export dir | run dir with last.ckpt> --task pusht \
        --demos <demos.h5> --out <dir> [--steps 10 25 50 100 200] [--demos-used 10]

manifest: an episode split whose "test" split (the only one collect draws from) is every episode of the task's file
except the evaluation's own episodes, so the demos never share an episode with the scored ones. The evaluation's
episodes come from the eval_subset_episodes attribute that tools/make_eval_file.py writes, or a JSON list.

collect: the perturbed simulator. The teleoperator (a third model, neither of the two compared) sees the clean camera and works
through the shifted controls (eval/perturb.py RecordingPolicy, through evaluate.py --record); the perturbed camera
frames and the commanded actions of the first `keep` successful episodes become the demo file. Demos are longer than
evaluation episodes (goal 50 steps ahead, 100 actions at most) because one training window spans 40 actions.

finetune: each model's own training step (src/engine.py backward_step), every parameter trainable, a fresh AdamW with
linear warmup + cosine decay, optional clean-sim replay mixed into each batch (never the evaluation's episodes),
BatchNorm running statistics frozen by default, separate gradient clipping for the encoder and the policy of
action-causal models by default, the same batch size and data order for every model, and the model's own action
statistics. Exports: step0 (starting weights), then one per step in --steps. setup.json, step.json and metrics.jsonl
record the protocol and the per-step losses, learning rate and gradient norms.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "model"), str(ROOT), str(ROOT / "tools")]
import protocol  # noqa: E402
import train_mixed  # noqa: E402
import action_causal  # noqa: E402
from engine import MixedModel, backward_step, sum_gradients  # noqa: E402
from normalization import STEP_LAYOUT, StepBatchNorm  # noqa: E402
from sampling import GlobalBatches, IndexedSubset, MixedDataset, collate_mixed, epoch_order  # noqa: E402

DATA_FILE = dict(pusht="pusht_expert_train.h5", cube="cube_single_expert.h5", reacher="reacher.h5",
                 tworoom="tworoom.h5")
STEP_OFFSET = 10_000   # backward_step's step number: past the 300-step tension warmup, as at the end of training
DATA_KEYS = ("holdout_demos", "replays", "epoch")


# --- manifest ---

def make_manifest(data: Path, exclude: Path, out: Path) -> dict:
    sys.path.insert(0, str(ROOT / "src" / "model"))
    from utils import _int64_sha256, save_episode_split_manifest
    with h5py.File(data) as h:
        lengths = np.asarray(h["ep_len"][:], dtype=np.int64)
    if exclude.suffix == ".json":
        skip = np.asarray(json.loads(exclude.read_text()), dtype=np.int64)
    else:
        with h5py.File(exclude) as h:
            skip = np.asarray(h.attrs["eval_subset_episodes"], dtype=np.int64)
    episodes = np.arange(len(lengths), dtype=np.int64)
    held = np.isin(episodes, skip)
    # "train" (the evaluation's episodes) only fits the evaluator's state scalers; collect draws from "test"
    splits = {"train": episodes[held], "val": episodes[:0], "test": episodes[~held]}
    m = {"version": 1, "dataset_name": data.stem, "seed": 0, "purpose": "perturb_adapt demos: every episode except "
         "the evaluation's", "excluded_from": str(exclude), "num_episodes": int(len(lengths)),
         "episode_lengths_sha256": _int64_sha256(lengths),
         "splits": {k: [int(v) for v in vals] for k, vals in splits.items()},
         "split_sha256": {k: _int64_sha256(vals) for k, vals in splits.items()}}
    save_episode_split_manifest(m, out)
    return dict(excluded=int(held.sum()), available=int((~held).sum()), episodes=int(len(lengths)))


# --- collect ---

def collect(a) -> None:
    out = a.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "evaluate.py"), "--checkpoint", str(a.teleop), "--task", a.task,
           "--data-dir", str(a.data_dir), "--seeds", str(a.seed), "--episodes", str(a.attempts),
           "--seed-resets", "--action-stats", "checkpoint", "--perturb", a.perturb, "--episode-manifest",
           str(a.manifest), "--goal-offset", str(a.goal_offset), "--eval-budget", str(a.budget),
           "--record", str(out), "--record-keep", str(a.keep), "--record-min-len", str(a.min_len),
           "--record-action", a.action, "--output", str(out.with_suffix(".eval.json"))]
    if a.device:
        cmd += ["--device", a.device]
    if a.env_batch:
        cmd += ["--env-batch", str(a.env_batch)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    summary = json.loads(Path(str(out) + ".json").read_text())
    print(f"{summary['saved']} demos kept ({summary['successes']}/{summary['attempted']} solved, "
          f"{summary['skipped_short']} solved but shorter than {a.min_len}) -> {out}")
    if summary["saved"] < a.keep:
        raise SystemExit(f"only {summary['saved']} demos of {a.keep}: raise --attempts")


# --- finetune ---

def runtime(device: torch.device) -> dict:
    """The same numerics for every model on a device: INTACT's bf16 + Flash path on CUDA, FP32 + math on the CPU."""
    if device.type == "cuda":
        return dict(precision="bf16", execution="sadl_fast", encoder_sdpa="all_flash", predictor_sdpa="flash",
                    checkpoint_encoder=False)
    return dict(precision="fp32", execution=None, encoder_sdpa="all_math", predictor_sdpa="math",
                checkpoint_encoder=False)


def load_model(spec: str, task: str) -> tuple[str, dict, dict, dict]:
    """NAME=PATH -> (name, cell, weights, action stats). A run dir (last.ckpt) is that run's own cell. An
    export dir (weights_epoch_1.pt) is INTACT's cell for the task, action-causal if it has an inverse head."""
    name, _, path = spec.partition("=")
    path = Path(path).expanduser().resolve()
    if (path / "last.ckpt").exists():
        state = torch.load(path / "last.ckpt", map_location="cpu", weights_only=False)
        c = dict(state["contract"])
        prefix = "models.0."
        weights = {k[len(prefix):]: v for k, v in state["model"].items() if k.startswith(prefix)}
        stats = json.loads((path / "action_stats" / f"{task}.json").read_text())
        source = dict(kind="run", path=str(path), trained_step=int(state["next_step"]))
    elif (path / "weights_epoch_1.pt").exists():
        c = dict(protocol.cells((3072,))[f"INTACT_{task.upper()}_S3072"])
        weights = torch.load(path / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
        if any(k.startswith("inv_head.") for k in weights):
            c["action_causal"] = action_causal.settings()
        stats = json.loads((path / "action_stats.json").read_text())
        source = dict(kind="export", path=str(path))
    else:
        raise SystemExit(f"{path}: neither last.ckpt nor weights_epoch_1.pt")
    if c["tasks"] != [task]:
        raise SystemExit(f"{name} is a {c['tasks']} cell, not {task}")
    return name, c, weights, dict(stats=stats, **source)


def windows_in(demos: Path, c: dict) -> int:
    span = c["frames"] * c["frameskip"]
    with h5py.File(demos) as h:
        lengths = h["ep_len"][:]
    return int(np.maximum(lengths - span + 1, 0).sum())


def subset_demos(src: Path, count: int, dst: Path) -> None:
    """The first `count` demos of a demo file (so smaller sets sit inside larger ones)."""
    with h5py.File(src) as h, h5py.File(dst, "w") as o:
        lengths = h["ep_len"][:count]
        if len(lengths) < count:
            raise SystemExit(f"{src} holds {len(h['ep_len'])} demos, fewer than {count}")
        rows = int(lengths.sum())
        for k in h:
            if k in ("ep_len", "ep_offset"):
                continue
            o[k] = h[k][:rows]
        o["ep_len"], o["ep_offset"] = lengths, h["ep_offset"][:count]
        o.attrs.update(dict(h.attrs), demos_used=count, demos_source=str(src))


def export(out: Path, name: str, weights: dict, cfgs, c: dict, run: Path, task: str, info: dict) -> Path:
    from omegaconf import OmegaConf
    root = out / name
    target = root / "exports" / task
    target.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu().clone() for k, v in weights.items()}, target / "weights_epoch_1.pt")
    (target / "config.json").write_text(json.dumps(OmegaConf.to_container(cfgs[0].model, resolve=True)) + "\n")
    OmegaConf.save(cfgs[0].model, target / "config.yaml", resolve=True)
    shutil.copy(run / "action_stats" / f"{task}.json", target / "action_stats.json")
    shutil.copy(run / "matrix.json", root / "matrix.json")
    (root / "step.json").write_text(json.dumps(info) + "\n")
    return target


def lr_for_step(step: int, total_steps: int, base_lr: float, warmup_steps: int, schedule: str) -> float:
    """0-indexed step -> learning rate: linear warmup then cosine decay to 0.1 * base_lr (or constant)."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if schedule == "constant":
        return base_lr
    rem = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(rem)))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def freeze_bn_stats(mixed: MixedModel) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Put every StepBatchNorm in eval mode (affine weights still train; running stats stay fixed)."""
    snap = {}
    for name, m in mixed.named_modules():
        if isinstance(m, StepBatchNorm):
            m.eval()
            snap[name] = (m.running_mean.detach().clone(), m.running_var.detach().clone(),
                          m.num_batches_tracked.detach().clone())
    return snap


def assert_bn_unchanged(mixed: MixedModel, snap: dict) -> None:
    for name, m in mixed.named_modules():
        if isinstance(m, StepBatchNorm):
            rm, rv, nbt = snap[name]
            if not (torch.equal(m.running_mean, rm) and torch.equal(m.running_var, rv)
                    and torch.equal(m.num_batches_tracked, nbt)):
                raise RuntimeError(f"frozen StepBatchNorm {name} changed its running statistics")


def build_replay_dataset(cfg, replay_data: Path, manifest_path: Path, run: Path, task: str) -> MixedDataset:
    """Clean-sim replay dataset using the exact same preprocessing/action stats, restricted to non-eval episodes."""
    from omegaconf import open_dict
    import train
    replay_cfg = copy.deepcopy(cfg)
    with open_dict(replay_cfg):
        replay_cfg.data.dataset.name = str(replay_data.resolve(strict=True))
    ds = train.build_dataset(replay_cfg)
    manifest = json.loads(manifest_path.read_text())
    allowed = np.asarray(manifest["splits"]["test"], dtype=np.int64)
    ep_col = np.asarray(ds.index_source.clip_indices, dtype=np.int64)[:, 0]
    keep_idx = np.nonzero(np.isin(ep_col, allowed))[0].astype(np.int64)
    if len(keep_idx) < 1:
        raise SystemExit(f"replay dataset {replay_data} has 0 windows matching manifest test split")
    idx_file = run / "splits" / f"{task}_replay.npy"
    idx_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(idx_file, keep_idx)
    return MixedDataset([IndexedSubset(ds, idx_file)])


def finetune(a) -> None:
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(a.seed)
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    name, c, weights, source = load_model(a.model, a.task)
    demos = a.demos.expanduser().resolve()
    if a.demos_used:
        part = out / f"demos_{a.demos_used}.h5"
        subset_demos(demos, a.demos_used, part)
        demos = part
    windows = windows_in(demos, c)
    use_replay = a.replay_data is not None and a.replay_ratio > 0.0
    if use_replay and a.replay_manifest is None:
        raise SystemExit("--replay-data requires --replay-manifest (to guarantee zero eval-episode leakage)")
    if not 0.0 <= a.replay_ratio < 1.0:
        raise SystemExit(f"--replay-ratio must be in [0, 1), got {a.replay_ratio}")
    n_sim = max(1, round(a.batch * a.replay_ratio)) if use_replay else 0
    n_real = a.batch - n_sim
    if n_real < 1:
        raise SystemExit(f"batch {a.batch} with replay_ratio {a.replay_ratio} leaves 0 real windows per batch")
    if windows < n_real:
        raise SystemExit(f"{demos}: {windows} training windows, fewer than real batch share {n_real}")
    steps = max(a.steps)
    for k in DATA_KEYS:
        c.pop(k, None)
    c.update(world_size=1, micro_batch=a.batch, global_batch=a.batch, workers=0, train_fraction=1.0,
             epochs=math.ceil(steps * n_real / windows) + 1, seed=a.seed, lr=a.lr,
             action_stats=dict(mean=source["stats"]["mean"], std=source["stats"]["std"]))
    protocol.validate(c)   # INTACT's cell rules; then the device's numerics (the CPU's math attention fails them)
    c.update(runtime(device))
    use_split_clip = bool(a.split_clip and c.get("action_causal"))
    run = out / "run"
    run.mkdir(exist_ok=True)
    (run / "matrix.json").write_text(json.dumps({c["id"]: c}, indent=2) + "\n")
    paths = {a.task: {"train": str(demos)}}
    (run / "manifest.json").write_text(json.dumps(paths) + "\n")
    cfgs, datasets, identities, models = train_mixed.configure(c, paths, run, 0)
    replay_data = (build_replay_dataset(cfgs[0], a.replay_data.expanduser(), a.replay_manifest.expanduser(), run, a.task)
                   if use_replay else None)
    model = models[0]
    model.load_state_dict(weights, strict=True)
    mixed = MixedModel(models, cfgs, c).to(device).train()
    start = copy.deepcopy({k: v.detach().clone() for k, v in model.state_dict().items()})
    info = dict(model=name, source=source, demos=str(demos), demos_count=int(len(h5py.File(demos)["ep_len"])),
                windows=windows, steps_requested=list(a.steps), batch=a.batch, real_per_batch=n_real,
                sim_per_batch=n_sim, replay_ratio=float(a.replay_ratio if use_replay else 0.0),
                replay_data=str(a.replay_data.expanduser().resolve()) if use_replay else None,
                replay_windows=len(replay_data) if replay_data is not None else 0,
                lr=a.lr, warmup_steps=a.warmup_steps, schedule=a.schedule,
                freeze_bn=bool(a.freeze_bn), split_clip=use_split_clip,
                optimizer="AdamW (fresh)", weight_decay=c["weight_decay"], grad_clip=c["grad_clip"],
                device=str(device), precision=c["precision"],
                parameters=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                inv_head_parameters=sum(v.numel() for k, v in weights.items() if k.startswith("inv_head.")))
    (out / "setup.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "source"}), flush=True)

    order = np.concatenate([epoch_order([len(d) for d in datasets], c["sampling"], c["seed"] + e)
                            for e in range(c["epochs"])])
    data = MixedDataset(datasets)
    real_sampler = GlobalBatches(order, 1, 0, n_real, 1)
    replay_rng = np.random.default_rng(a.seed + 7777) if replay_data is not None else None
    to_dev = lambda b: {k: v.to(device, non_blocking=True) for k, v in b.items()}

    export(out, "step0", start, cfgs, c, run, a.task, dict(info, step=0))
    mixed.train()
    bn_snap = freeze_bn_stats(mixed) if a.freeze_bn else None

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=c["weight_decay"], fused=device.type == "cuda")
    log = (out / "metrics.jsonl").open("w")
    t0 = time.perf_counter()
    real_batches = iter(real_sampler)
    for step in range(steps):
        cur_lr = lr_for_step(step, steps, a.lr, a.warmup_steps, a.schedule)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        real_idx = [idx for idx, _ in next(real_batches)]
        if replay_data is not None:
            sim_idx = replay_rng.integers(0, len(replay_data), size=n_sim).tolist()
            # Interleave deterministically so batch order never depends on model
            items = [(True, i) for i in real_idx] + [(False, i) for i in sim_idx]
            perm = replay_rng.permutation(len(items))
            rows_data = [(data if items[p][0] else replay_data)[(items[p][1], pos)] for pos, p in enumerate(perm)]
        else:
            rows_data = [data[(idx, pos)] for pos, idx in enumerate(real_idx)]
        STEP_LAYOUT.update(valid_windows=len(rows_data), rank_windows=[len(rows_data)],
                           group_windows=[len(rows_data)], regularizer_windows=[len(rows_data)])
        batch = to_dev(collate_mixed(rows_data))
        optimizer.zero_grad(set_to_none=True)
        metrics = backward_step(mixed, [batch], STEP_OFFSET + step)
        sum_gradients(mixed.parameters())
        extra_grad = {}
        if use_split_clip:
            grad_norm, enc_gn, pol_gn = action_causal.clip_gradients(mixed, c["grad_clip"])
            extra_grad = dict(enc_grad_norm=float(enc_gn), policy_grad_norm=float(pol_gn))
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(mixed.parameters(), c["grad_clip"])
        bad = bool(STEP_LAYOUT.pop("nonfinite", torch.tensor(False)).item()) or not torch.isfinite(grad_norm).item()
        if bad:
            raise FloatingPointError(f"{name}: non-finite loss or gradient at step {step + 1}")
        optimizer.step()
        if bn_snap is not None:
            assert_bn_unchanged(mixed, bn_snap)
        row = dict(step=step + 1, lr=cur_lr, grad_norm=float(grad_norm), **extra_grad,
                   seconds=time.perf_counter() - t0,
                   **{k: float(v) for k, v in metrics.items() if torch.is_tensor(v) and v.numel() == 1})
        log.write(json.dumps(row) + "\n")
        log.flush()
        if step + 1 in a.steps:
            export(out, f"step{step + 1}", model.state_dict(), cfgs, c, run, a.task,
                   dict(info, step=step + 1, lr_at_export=cur_lr))
            print(json.dumps({k: row[k] for k in ("step", "lr", "loss", "grad_norm", "enc_grad_norm",
                                                  "policy_grad_norm", "seconds") if k in row}), flush=True)
    log.close()
    (out / "DONE.json").write_text(json.dumps(dict(steps=steps, seconds=time.perf_counter() - t0,
                                                   protocol=info), indent=1) + "\n")
    print(f"{name}: {steps} steps in {time.perf_counter() - t0:.1f} s -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("data", type=Path)
    m.add_argument("exclude", type=Path)
    m.add_argument("out", type=Path)
    col = sub.add_parser("collect")
    col.add_argument("--teleop", type=Path, required=True, help="export dir of the teleoperator (a third model)")
    col.add_argument("--task", choices=list(DATA_FILE), default="pusht")
    col.add_argument("--data-dir", type=Path, required=True)
    col.add_argument("--perturb", required=True)
    col.add_argument("--manifest", type=Path, required=True)
    col.add_argument("--out", type=Path, required=True)
    col.add_argument("--seed", type=int, default=1000, help="not an evaluation seed")
    col.add_argument("--attempts", type=int, default=80)
    col.add_argument("--keep", type=int, default=25)
    col.add_argument("--env-batch", type=int, default=0, help="record this many episodes at a time to bound memory "
                     "(cube ~0.25 GB per simulator); the same episodes and starts, but other noise draws")
    col.add_argument("--min-len", type=int, default=40)
    col.add_argument("--goal-offset", type=int, default=50)
    col.add_argument("--budget", type=int, default=100)
    col.add_argument("--action", choices=["commanded", "executed"], default="commanded")
    col.add_argument("--device", choices=["cuda", "cpu"])
    f = sub.add_parser("finetune")
    f.add_argument("--model", required=True, help="NAME=<export dir> or NAME=<run dir with last.ckpt>")
    f.add_argument("--task", choices=list(DATA_FILE), default="pusht")
    f.add_argument("--demos", type=Path, required=True)
    f.add_argument("--demos-used", type=int, help="use only the first N demos of the file")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--steps", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    f.add_argument("--lr", type=float, default=3e-5)
    f.add_argument("--warmup-steps", type=int, default=10)
    f.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    f.add_argument("--batch", type=int, default=64)
    f.add_argument("--replay-data", type=Path, help="clean training .h5 for replay mixing (needs --replay-manifest)")
    f.add_argument("--replay-manifest", type=Path, help="manifest whose test split excludes all eval episodes")
    f.add_argument("--replay-ratio", type=float, default=0.5, help="clean-sim fraction of each batch (default 0.5)")
    f.add_argument("--freeze-bn", action=argparse.BooleanOptionalAction, default=True,
                   help="keep StepBatchNorm running stats fixed during fine-tuning (default: on)")
    f.add_argument("--split-clip", action=argparse.BooleanOptionalAction, default=True,
                   help="clip encoder/inv_head separately from actor/predictor on action-causal models (default: on)")
    f.add_argument("--seed", type=int, default=3072, help="data order and dropout; the same for every model")
    f.add_argument("--device", choices=["cuda", "cpu"])
    a = p.parse_args()
    if a.cmd == "manifest":
        print(json.dumps(make_manifest(a.data, a.exclude, a.out)))
    elif a.cmd == "collect":
        collect(a)
    else:
        finetune(a)


if __name__ == "__main__":
    main()
