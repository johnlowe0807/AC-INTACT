# Action-Causal JEPA

A search-free visuomotor world model whose visual encoder is shaped only by what its own actions cause. It keeps
INTACT's deployed model and `direct` planner and changes the training losses; see
[`src/model/action_causal.py`](src/model/action_causal.py).

*Draft README: method, results and limitations to follow.*

## Use

```bash
# Train one task on one GPU
python train_action_causal.py <data.h5> <run_dir> --task cube

# Evaluate a checkpoint
python evaluate.py --checkpoint <run_dir>/exports/cube --task cube --data-dir <dir> --planner direct --seed-resets

# Compare two evaluations episode by episode
python tools/compare.py <baseline.json> <run.json>

# Tests (CPU, no downloads)
python tests/test_action_causal.py
python tests/test_perturb.py
```

## Credits

Built on the INTACT and SADL code from [zju3dv/SADL](https://github.com/zju3dv/SADL) (MIT), which also publishes the
datasets and baseline checkpoints. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). Developed with AI assistance.
