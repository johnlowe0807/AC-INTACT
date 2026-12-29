"""Evaluate an exported checkpoint with the LeWM goal-reaching protocol.

    python evaluate.py --checkpoint <run_dir>/exports/reacher --task reacher \
        --data-dir /path/to/datasets

Protocol: start states and goals from dataset episodes (goal 25 steps ahead), at most 50 environment actions,
plans of 5 blocks of 5 actions, all 25 executed before the next look and replan, solver batch size 1, FP32 model,
PyTorch default numerics.
The Direct planner takes the actor's plan with no candidate search. The model receives the causal history of the
previous 5 primitive actions.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'src' / 'model'
sys.path.insert(0, str(ROOT / 'eval'))

DATASETS = dict(pusht=('pusht_expert_train.h5', 'pusht_expert_train.h5'),
                cube=('cube_single_expert.h5', 'ogbench/cube_single_expert.h5'),
                reacher=('reacher.h5', 'dmc/reacher_random.h5'),
                tworoom=('tworoom.h5', 'tworoom.h5'))
# The solver config only supplies fields that Direct ignores: no candidates are sampled or scored.
DIRECT = ['solver=cem', 'solver._target_=prior_only_solver.PriorOnlySolver', 'solver.batch_size=1',
          '++eval.actor_warmstart=true']


def _default_device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _link(link, source):
    """Symlink. Windows refuses symlinks without Developer Mode, so fall back to a hard link (same drive,
    no copy), then a copy. A link left by an earlier run of the same output folder is replaced."""
    if link.is_symlink() or link.exists():
        link.unlink()
    try:
        link.symlink_to(source)
    except OSError:
        try:
            os.link(source, link)
        except OSError:
            shutil.copy2(source, link)


def run_seed(a, seed, work):
    ckpt = a.checkpoint.resolve()
    cache = work / 'cache'
    policy = cache / 'checkpoints' / 'model'
    policy.mkdir(parents=True, exist_ok=True)
    for f in ckpt.iterdir():
        _link(policy / f.name, f)
    # Published Hugging Face checkpoints ship config.yaml only, but stable_worldmodel's
    # load_pretrained needs config.json. Derive it the way the exporter does (src/train_mixed.py).
    if not (ckpt / 'config.json').exists() and (ckpt / 'config.yaml').exists():
        from omegaconf import OmegaConf
        config = OmegaConf.to_container(OmegaConf.load(ckpt / 'config.yaml'), resolve=True)
        (policy / 'config.json').unlink(missing_ok=True)
        (policy / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    data = cache / 'datasets'
    for task, (file, name) in DATASETS.items():
        link = data / name
        source = a.data_dir.resolve() / file
        if source.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            _link(link, source)
    action_scaler = 'checkpoint_stats:scaler' if a.action_stats == 'checkpoint' else None
    spec = dict(history=dict(n_blocks=1, block_size=5), no_history_placeholder='nan',
                action_scaler=action_scaler, source_roots=[str(MODEL)])
    if a.seed_resets:
        spec.update(seed_resets=True)
    if a.env_batch:
        spec.update(env_batch=a.env_batch)
    if a.perturb:
        spec.update(perturb=a.perturb)
    if a.record:   # tools/perturb_adapt.py collect: demos for adapting to a perturbation
        spec.update(record=dict(path=str(a.record.resolve()) if seed == a.seeds[0] and len(a.seeds) == 1 else
                                str(a.record.resolve().with_name(f'{a.record.stem}_seed{seed}{a.record.suffix}')),
                                keep=a.record_keep, min_len=a.record_min_len, action=a.record_action))
    (work / 'spec.json').write_text(json.dumps(spec))
    env = {k: v for k, v in os.environ.items() if not k.startswith(('INVERSE_', 'INTACT_'))}
    if sys.platform.startswith('linux'):
        # Headless GPU rendering. Elsewhere MuJoCo and pygame use their defaults.
        env.update(CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu), MUJOCO_GL='egl',
                   PYOPENGL_PLATFORM='egl')
    if a.action_stats == 'checkpoint':
        env.update(CHECKPOINT_ACTION_STATS=str(ckpt / 'action_stats.json'))
    env.update(STABLEWM_HOME=str(cache), WANDB_MODE='disabled', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', EVAL_SPEC=str(work / 'spec.json'),
               PYTHONPATH=str(MODEL))
    env.update(INVERSE_QUERY_CONDITION_SOURCE='goal', INVERSE_DIRECT_TARGET_MODE='query')
    device = a.device or os.environ.get('EVAL_DEVICE') or _default_device()
    env.update(EVAL_DEVICE=device)
    command = [sys.executable, str(ROOT / 'eval' / 'protocol.py'), f'--config-path={MODEL / "config" / "eval"}',
               f'--config-name={a.task}', 'policy=model/weights_epoch_1.pt', *DIRECT,
               'plan_config.receding_horizon=5', f'eval.num_eval={a.episodes}', f'seed={seed}',
               f'cache_dir={cache}', f'output.filename={work / "evaluation.txt"}', f'++eval.save_video={str(a.save_video).lower()}',
               f'hydra.run.dir={work / "hydra"}', f'solver.device={device}']
    if a.episode_manifest:
        command.append(f'++eval.episode_manifest={a.episode_manifest.resolve()}')
    if a.goal_offset:
        command.append(f'eval.goal_offset_steps={a.goal_offset}')
    if a.eval_budget:
        command.append(f'eval.eval_budget={a.eval_budget}')
    with open(work / 'evaluation.log', 'w') as log:
        code = subprocess.run(command, cwd=MODEL, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if a.save_video:
        # protocol.py writes env_<i>.mp4 next to its results in cache/model; <i> matches episodes[].env in the sidecar.
        videos = work / 'videos'
        videos.mkdir(exist_ok=True)
        for old in videos.glob('env_*.mp4'):
            old.unlink()
        for f in (cache / 'model').glob('env_*.mp4'):
            f.replace(videos / f.name)
    sidecar = work / 'evaluation.txt.json'
    if code or not sidecar.exists():
        raise SystemExit(f'evaluation failed (seed {seed}); see {work / "evaluation.log"}')
    side = json.loads(sidecar.read_text())
    episodes = side.get('episodes') or []
    successes = sum(bool(e.get('success')) for e in episodes)
    trace = side.get('solver_trace') or {}
    if trace.get('get_cost_calls') or trace.get('candidate_sequences'):
        raise SystemExit('Direct evaluation must not score candidates')
    return dict(seed=seed, successes=successes, episodes=len(episodes),
                success_rate=100.0 * successes / max(len(episodes), 1),
                gpu=(side.get('process') or {}).get('gpu_name'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True, help='exports/<task> directory of a trained cell')
    p.add_argument('--task', choices=list(DATASETS), required=True)
    p.add_argument('--data-dir', type=Path, required=True, help='directory holding the four HDF5 files')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 42])
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--gpu', default='0')
    p.add_argument('--device', choices=['cuda', 'cpu'], help='default: $EVAL_DEVICE, else cuda if available')
    p.add_argument('--action-stats', choices=['dataset', 'checkpoint'], default='dataset',
                   help="action normalizer: refit on the eval dataset, or the checkpoint's action_stats.json")
    p.add_argument('--seed-resets', action='store_true',
                   help='seed simulator resets so an episode repeats exactly (default: random)')
    p.add_argument('--perturb', help='Perturbation test, in simulation: single kind:val, +-composed specs, or named profile '
                   '(cam_mild, cam_hard, ctrl_real, full_mild, full_hard, lab_cam, lab_full); see eval/perturb.py')
    p.add_argument('--env-batch', type=int, default=0,
                   help='run the episodes this many at a time (same episodes, starts and seeds) to bound memory; with '
                        '--perturb the random draws depend on it, so compare only runs with the same value; '
                        'cube needs ~0.25 GB per simulator. 0: all at once')
    p.add_argument('--save-video', action='store_true',
                   help='write one mp4 per episode (agent | dataset | goal) to <output stem>_seed<seed>/videos')
    p.add_argument('--output', type=Path, help='result JSON (default: <checkpoint>/eval_direct.json)')
    p.add_argument('--episode-manifest', type=Path,
                   help='draw episodes from this manifest\'s test split only (tools/perturb_adapt.py manifest)')
    p.add_argument('--goal-offset', type=int, help='goal this many dataset steps ahead (default: the task config\'s)')
    p.add_argument('--eval-budget', type=int, help='at most this many environment actions (default: the task config\'s)')
    p.add_argument('--record', type=Path, help='demo collection (tools/perturb_adapt.py): with --perturb, the policy '
                   'sees clean frames; the perturbed frames and actions of successful episodes go to this HDF5 file')
    p.add_argument('--record-keep', type=int, default=25, help='--record: keep at most this many successful episodes')
    p.add_argument('--record-min-len', type=int, default=40,
                   help='--record: drop episodes shorter than this many actions (a training window spans 40)')
    p.add_argument('--record-action', choices=['commanded', 'executed'], default='commanded',
                   help='--record: the action column training reads (the other is kept beside it)')
    a = p.parse_args()
    out = (a.output or a.checkpoint / 'eval_direct.json').resolve()
    rows = []
    for seed in a.seeds:
        work = out.parent / f'{out.stem}_seed{seed}'
        work.mkdir(parents=True, exist_ok=True)
        rows.append(run_seed(a, seed, work))
        print(json.dumps(rows[-1]), flush=True)
    total = sum(r['successes'] for r in rows)
    episodes = sum(r['episodes'] for r in rows)
    result = dict(checkpoint=str(a.checkpoint.resolve()), task=a.task, planner='direct', seeds=rows,
                  success_rate=100.0 * total / max(episodes, 1))
    if a.seed_resets:
        result.update(seed_resets=True)
    if a.perturb:
        result.update(perturb=a.perturb, env_batch=a.env_batch)
    if a.episode_manifest:
        result.update(episode_manifest=str(a.episode_manifest.resolve()))
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(f'{a.task} direct: {result["success_rate"]:.2f}% over {episodes} episodes')


if __name__ == '__main__':
    main()
