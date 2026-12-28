"""LeWM goal-reaching evaluation: stable_worldmodel World.evaluate on dataset starts, goal 25 steps ahead,
budget 50 actions. The model code directory comes from --config-path and PYTHONPATH; the action history follows
the model's history spec (action_history.py); no numeric backend flags are forced. Launched by evaluate.py,
which writes the spec JSON named by $EVAL_SPEC and reads the sidecar <output.filename>.json.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
if "MUJOCO_EGL_DEVICE_ID" not in os.environ:
    visible_device = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[0].strip()
    if visible_device.isdigit():
        os.environ["MUJOCO_EGL_DEVICE_ID"] = visible_device

import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm


def _eval_device() -> str:
    """Evaluation device: $EVAL_DEVICE if set, else cuda, else cpu."""
    requested = os.environ.get("EVAL_DEVICE")
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"  # MPS lacks float64 used by the solver

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))
import action_history as ch  # noqa: E402
import checks as val  # noqa: E402

SPEC = json.loads(Path(os.environ["EVAL_SPEC"]).read_text()) if os.environ.get("EVAL_SPEC") else {}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def img_transform(cfg):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    return swm.data.HDF5Dataset(dataset_name, keys_to_cache=cfg.dataset.keys_to_cache, cache_dir=dataset_path)


def _load_attr(ref):
    """'module:attr' resolved on sys.path (the model code directory)."""
    mod, attr = ref.split(":", 1)
    return getattr(importlib.import_module(mod), attr)


def _action_scaler(col_data):
    ref = SPEC.get("action_scaler")
    if ref:
        return _load_attr(ref).fit(col_data)
    return preprocessing.StandardScaler().fit(col_data[~np.isnan(col_data).any(axis=1)])


def _trace_module():
    path = SPEC.get("trace_hooks")
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("trace_hooks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@hydra.main(version_base=None, config_path=None, config_name="pusht")
def run(cfg: DictConfig):
    assert cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget, \
        "Planning horizon must be smaller than or equal to eval_budget"

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    env_batch = int(SPEC.get("env_batch") or 0)
    batched = 0 < env_batch < int(cfg.eval.num_eval)

    def make_world(num_envs=None, offset=0):
        """One environment per episode. Batched, env j of the batch starting at episode `offset` stands for episode
        offset + j, so its seeded reset gets cfg.seed + offset + j: what env offset + j gets unbatched."""
        world_cfg = dict(cfg.world) if num_envs is None else {**cfg.world, "num_envs": num_envs}
        w = swm.World(**world_cfg, image_shape=(224, 224))
        if SPEC.get("seed_resets"):
            # Dataset evaluation resets to an unseeded random pose before setting the recorded state, and that pose
            # leaks into the contact physics (up to ~1 px on PushT). Seeding it makes episodes repeat exactly.
            unseeded_reset = w.reset
            w.reset = lambda seed=None, options=None: unseeded_reset(
                seed=cfg.seed + offset if seed is None else seed, options=options)
        return w

    if batched:
        # env_batch (evaluate.py --env-batch): run the episodes env_batch at a time instead of all at once, so only
        # env_batch simulators exist together (cube's MuJoCo scenes need ~0.25 GB each). Same episodes, starts and
        # reset seeds; one policy and model serve every batch.
        if _trace_module() is not None:
            raise ValueError("env_batch does not support trace hooks")
        if bool(OmegaConf.select(cfg, "eval.save_video", default=True)):
            raise ValueError("env_batch does not support --save-video")
        world = None
    else:
        world = make_world()
    transform = {"pixels": img_transform(cfg), "goal": img_transform(cfg)}

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    episode_manifest_path = OmegaConf.select(cfg, "eval.episode_manifest", default=None)
    split_manifest = None
    stats_episode_ids = None
    if episode_manifest_path:
        from utils import load_episode_split_manifest  # model code directory
        split_manifest = load_episode_split_manifest(episode_manifest_path, dataset=dataset)
        stats_episode_ids = split_manifest["split_arrays"]["train"]
    stats_dataset = dataset
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        col_data = stats_dataset.get_col_data(col)
        if stats_episode_ids is not None:
            from utils import select_episode_rows
            col_data = select_episode_rows(stats_dataset, col_data, stats_episode_ids)
        if col == "action":
            processor = _action_scaler(col_data)
        else:
            processor = preprocessing.StandardScaler()
            processor.fit(col_data[~np.isnan(col_data).any(axis=1)])
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]

    policy = cfg.get("policy", "random")
    solver = None
    model = None
    counter = None
    trace = _trace_module()
    if policy != "random":
        model = swm.wm.utils.load_pretrained(cfg.policy)
        model = model.to(_eval_device())
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        actor_warmstart = bool(OmegaConf.select(cfg, "eval.actor_warmstart", default=True))
        if hasattr(model, "set_actor_warmstart"):
            model.set_actor_warmstart(actor_warmstart)
        elif hasattr(model, "actor_warmstart"):
            model.actor_warmstart = actor_warmstart
        counter = val.CostCallCounter(model)
        if trace is not None and not trace.install_model(model):
            raise RuntimeError("trace hooks requested but could not be installed on the model")
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process, transform=transform)
    else:
        policy = swm.policy.RandomPolicy()

    results_path = (Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
                    if cfg.policy != "random" else Path(__file__).parent)

    # sample the episodes and the starting indices (as in LeWM eval.py)
    g = np.random.default_rng(cfg.seed)
    requested_split = None
    if split_manifest is not None:
        requested_split = str(OmegaConf.select(cfg, "eval.episode_split", default="test"))
        if requested_split not in split_manifest["split_arrays"]:
            raise ValueError(f"Unknown evaluation episode split: {requested_split}")
        candidate_episodes = split_manifest["split_arrays"][requested_split]
        max_start_idx = np.asarray(dataset.lengths)[candidate_episodes] - cfg.eval.goal_offset_steps - 1
        valid = max_start_idx >= 0
        candidate_episodes = candidate_episodes[valid]
        max_start_idx = max_start_idx[valid]
        if candidate_episodes.size < cfg.eval.num_eval:
            raise ValueError(f"Split {requested_split} has only {candidate_episodes.size} "
                             f"valid episodes for {cfg.eval.num_eval} evaluations")
        selected_positions = g.choice(candidate_episodes.size, size=cfg.eval.num_eval, replace=False)
        eval_episodes = candidate_episodes[selected_positions]
        selected_max_starts = max_start_idx[selected_positions]
        eval_start_idx = np.asarray([g.integers(0, int(value) + 1) for value in selected_max_starts],
                                    dtype=np.int64)
        order = np.argsort(eval_episodes)
        eval_episodes = eval_episodes[order]
        eval_start_idx = eval_start_idx[order]
        print("EPISODE_DISJOINT_EVAL=" + json.dumps(
            {"manifest": split_manifest["path"], "split": requested_split, "episodes": eval_episodes.tolist(),
             "start_steps": eval_start_idx.tolist()}, sort_keys=True))
    else:
        episode_len = get_episodes_length(dataset, ep_indices)
        max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
        max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
        max_start_per_row = np.array([max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)])
        valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
        valid_indices = np.nonzero(valid_mask)[0]
        print(valid_mask.sum(), "valid starting points found for evaluation.")
        random_episode_indices = g.choice(len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False)
        random_episode_indices = np.sort(valid_indices[random_episode_indices])
        print(random_episode_indices)
        eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
        eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    # action history: model-specific spec, shared causal implementation
    hist_spec = ch.HistorySpec.from_dict(SPEC.get("history"), default_block_size=int(cfg.plan_config.action_block))
    if hist_spec.uses_history and hist_spec.block_size != int(cfg.plan_config.action_block):
        raise ValueError(f"history block_size {hist_spec.block_size} != plan action_block "
                         f"{cfg.plan_config.action_block} (exact block width required)")
    history_protocol = ch.protocol_record(hist_spec)
    base_policy = policy
    if cfg.policy != "random" and not batched:
        policy, history_protocol = ch.wrap_policy(
            policy, dataset, eval_episodes.tolist(), eval_start_idx.tolist(), hist_spec,
            placeholder=SPEC.get("no_history_placeholder", "nan"))
        if trace is not None and hist_spec.uses_history:
            trace.install_history(type(policy))
    elif cfg.policy == "random" and hist_spec.uses_history:
        raise ValueError("a model history spec needs a model policy")
    print("EVAL_ACTION_HISTORY=" + json.dumps(history_protocol, sort_keys=True))

    if SPEC.get("record") and not SPEC.get("perturb"):
        raise ValueError("demo recording (tools/sim2real_adapt.py collect) needs --perturb")
    if SPEC.get("perturb") and not batched:
        from perturb import PerturbedPolicy, RecordingPolicy
        if SPEC.get("record"):   # the teleoperator sees the clean camera; the perturbed view is recorded
            policy = RecordingPolicy(policy, world.envs.envs, SPEC["perturb"], cfg.seed, world)
        else:
            policy = PerturbedPolicy(policy, world.envs.envs, SPEC["perturb"], cfg.seed)
    if not batched:
        world.set_policy(policy)
    results_path.mkdir(parents=True, exist_ok=True)

    numerics_start = val.numerics_snapshot()
    start_time = time.time()
    batch_records = None
    if batched:
        successes, batch_records, seeds = [], [], []
        record_policy, record_rec = None, []
        for offset in range(0, len(eval_episodes), env_batch):
            episodes = eval_episodes[offset:offset + env_batch].tolist()
            starts = eval_start_idx[offset:offset + env_batch].tolist()
            batch_world = make_world(len(episodes), offset)
            batch_policy = base_policy
            if cfg.policy != "random":
                batch_policy, _ = ch.wrap_policy(base_policy, dataset, episodes, starts, hist_spec,
                                                 placeholder=SPEC.get("no_history_placeholder", "nan"))
            if SPEC.get("perturb") and SPEC.get("record"):
                # batched demo recording (cube: 500 simulators at once don't fit in memory): each batch's recorder
                # uses the batch's env_offset, so its camera and actuation streams are those of the unbatched run
                from perturb import RecordingPolicy
                batch_policy = RecordingPolicy(batch_policy, batch_world.envs.envs, SPEC["perturb"], cfg.seed,
                                               batch_world, env_offset=offset)
                record_policy = batch_policy
            elif SPEC.get("perturb"):
                from perturb import PerturbedPolicy
                batch_policy = PerturbedPolicy(batch_policy, batch_world.envs.envs, SPEC["perturb"],
                                               cfg.seed, env_offset=offset)
            batch_world.set_policy(batch_policy)
            part = batch_world.evaluate(
                dataset=dataset, start_steps=starts, goal_offset=cfg.eval.goal_offset_steps,
                eval_budget=cfg.eval.eval_budget, episodes_idx=episodes,
                callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True), video=None)
            successes.append(np.asarray(part["episode_successes"], dtype=bool))
            if SPEC.get("record"):   # keep the solved episodes' recordings (the only ones saved), in episode order
                record_rec += [r if ok else dict(pixels=[], commanded=[], executed=[], state=[], proprio=[])
                               for r, ok in zip(record_policy.rec, successes[-1])]
            seeds.append(part.get("seeds"))
            if hasattr(batch_policy, "episode_records"):
                for r in batch_policy.episode_records():
                    batch_records.append({**r, "env": r["env"] + offset})
            print(f"env batch {offset // env_batch + 1}: episodes {offset}-{offset + len(episodes) - 1}, "
                  f"{int(successes[-1].sum())}/{len(episodes)} solved", flush=True)
            batch_world.close() if hasattr(batch_world, "close") else None
            del batch_world
        episode_successes = np.concatenate(successes)
        metrics = {"success_rate": float(episode_successes.sum()) / len(episode_successes) * 100.0,
                   "episode_successes": episode_successes,
                   "seeds": None if all(x is None for x in seeds) else seeds,
                   "env_batch": env_batch}
    else:
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=eval_start_idx.tolist(),
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            episodes_idx=eval_episodes.tolist(),
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
            video=(results_path if bool(OmegaConf.select(cfg, "eval.save_video", default=True)) else None),
        )
    eval_total_time = time.time() - start_time
    if SPEC.get("record"):
        rec = SPEC["record"]
        if batched:
            record_policy.rec = record_rec   # every batch's recordings, indexed by episode as unbatched
            policy = record_policy
        summary = policy.save(rec["path"], metrics["episode_successes"], eval_episodes, eval_start_idx,
                              int(rec["keep"]), int(rec["min_len"]), rec.get("action", "commanded"))
        Path(rec["path"] + ".json").write_text(json.dumps(summary, indent=1) + "\n")
        print("RECORDED " + json.dumps({k: v for k, v in summary.items() if k != "lengths"}), flush=True)
    numerics_end = val.numerics_snapshot()
    timing = solver.timing_summary() if hasattr(solver, "timing_summary") else {}
    if isinstance(metrics, dict) and timing:
        metrics["solver_timing"] = timing
        metrics["eval_total_time"] = eval_total_time
        metrics["cem_time_per_step"] = timing.get("solve_time_mean", 0.0)
        metrics["cem_time_per_episode"] = timing.get("solve_time_sum", 0.0) / max(int(cfg.eval.num_eval), 1)
        metrics["get_cost_calls"] = timing.get("get_cost_calls_sum", 0.0)
        metrics["rollout_candidates"] = timing.get("candidate_action_steps_sum", 0.0)
        metrics["configured_rollout_candidates_per_solve"] = timing.get("configured_rollout_budget_mean", 0.0)
    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = results_path.with_suffix(results_path.suffix + ".json")
    with results_path.open("a") as f:
        f.write("\n==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {eval_total_time} seconds\n")

    successes = [bool(x) for x in np.asarray(metrics.get("episode_successes", []), dtype=bool).tolist()]
    if batch_records is not None:
        records = batch_records
    else:
        records = policy.episode_records() if hasattr(policy, "episode_records") else []
    for r in records:
        r["success"] = successes[r["env"]] if r["env"] < len(successes) else None
    solver_cfg = OmegaConf.to_container(cfg.solver, resolve=True) if "solver" in cfg else {}
    solver_cfg.pop("model", None)
    roots = [HERE] + [p for p in SPEC.get("source_roots", [])]
    payload = {
        "rule": val.RULE,
        "policy": cfg.policy,
        "actor_warmstart": OmegaConf.select(cfg, "eval.actor_warmstart", default=None),
        "actor_warmstart_effective": getattr(model, "actor_warmstart", None) if model is not None else None,
        "num_eval": cfg.eval.num_eval,
        "num_samples": OmegaConf.select(cfg, "solver.num_samples", default=None),
        "n_steps": OmegaConf.select(cfg, "solver.n_steps", default=None),
        "topk": OmegaConf.select(cfg, "solver.topk", default=None),
        "solver_batch_size": OmegaConf.select(cfg, "solver.batch_size", default=None),
        "solver_resolved": solver_cfg,
        "solver_trace": counter.record() if counter is not None else None,
        "inference_mode": getattr(solver, "evaluation_mode", None),
        "horizon": cfg.plan_config.horizon,
        "receding_horizon": cfg.plan_config.receding_horizon,
        "action_block": cfg.plan_config.action_block,
        "goal_offset_steps": cfg.eval.goal_offset_steps,
        "eval_budget": cfg.eval.eval_budget,
        "seed": cfg.seed,
        "metrics": _json_safe(metrics),
        "eval_total_time": eval_total_time,
        "output_file": str(results_path),
        "episode_split_manifest": split_manifest["path"] if split_manifest is not None else None,
        "episode_split": requested_split,
        "eval_episodes": _json_safe(eval_episodes),
        "eval_start_steps": _json_safe(eval_start_idx),
        "episodes": _json_safe(records),
        "action_history_protocol": history_protocol,
        "history_spec": hist_spec.to_dict(),
        "dataset_file": str(getattr(dataset, "h5_path", "")),
        "numerics_start": numerics_start,
        "numerics_end": numerics_end,
        "process": val.process_snapshot(),
        "imported_sources": val.imported_sources(roots),
        "trace_hooks": trace is not None,
        "eval_spec": SPEC,
    }
    with sidecar_path.open("w") as f:
        json.dump(_json_safe(payload), f, indent=2, sort_keys=True)


if __name__ == "__main__":
    run()
