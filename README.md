# Action-Causal INTACT

A JEPA model without forward loss encoding or SIGReg, built off of the [INTACT](https://arxiv.org/abs/2607.26056) architecture by Junhan Sun et al. This is an independent hobbyist project, not affiliated with or endorsed by the INTACT authors. All tests are run over simulation environments, with certain sim-to-real conditions being simulated under a perturbation test because I do not have access to a robotics lab. Models are trained on a Google Colab L4, and evaluated on a MacBook Pro M1. Our model shows clear benefits and tradeoffs when compared to attached forward loss encoding in INTACT.

AC-INTACT detaches forward loss from the encoder. Forward loss gradients still shape the predictor and shared core, but the encoder is trained by a new inverse-action head which infers the action taken between two consecutive latents and weighs them by the tension between the predicted latent and real outcome, as well as vanilla INTACT's actor loss. As such, we are able to get rid of SIGReg and the existing SADL loss, removing traces of arbitrary real-world geometry preserved by traditional forward loss. A SADL bridge is preserved between the encoder and inverse head, with demand set by the inverse head's action features rather than z.

On December 24, 2026, [ORIGIN-0](https://arxiv.org/abs/2612.40796), a very similar JEPA model, was published by the ZYT AI Team. It is a more mature model than AC-INTACT, and far more rigorously tested and analyzed, but reaches different conclusions. ORIGIN-0 keeps the forward loss gradient in the encoder, tests removing it as an ablation, and concludes that prediction should stay within the encoder; AC-INTACT results (especially in TwoRoom) show that the model struggles with positioning itself relative to absolute world geometry that it never interacts with. AC-INTACT, comparing directly with base INTACT, gives some indication of specific points of advantage or failure. In general, encoding from actions gives a lot of resilience to changes in world space that are non-geometric, such as shifts in color, light, or pixel noise (mostly on PushT and Reacher), but is weak against geometric changes like shifts in camera positioning. Full results are listed below. Read the ORIGIN-0 paper at the link above.

## Results

Both models use the same `direct` planner on the same 500 episodes per task (evaluation seeds 0, 1, 42, 2 and 3, 100
episodes each). INTACT is the authors' published single-task checkpoint (seed 3072), evaluated with this repository.
"Fixed" episodes are ones INTACT fails and ours solves; "broken" is the reverse. p is the exact two-sided McNemar test.

### Clean

| Task | INTACT | Ours | Fixed / broken | p |
| :--- | ---: | ---: | ---: | ---: |
| PushT | 86.0% | 84.6% | 27 / 34 | 0.44 |
| Cube | 100.0% | 100.0% | 0 / 0 | 1.00 |
| Reacher | 94.4% | 95.4% | 13 / 8 | 0.38 |
| TwoRoom | 100.0% | 94.0% | 0 / 30 | <0.001 |

### Under perturbation

Success (%), INTACT → ours. ▲ ours is better and ▼ ours is worse at p < 0.05, not corrected for the number of
comparisons. The full mixes also perturb the controls.

| Change | `--perturb` | PushT | Cube | Reacher | TwoRoom |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Pixel noise | `pixels:25` | **21.2 → 75.6** ▲ | **51.6 → 56.8** ▲ | **57.8 → 92.4** ▲ | 99.6 → 93.4 ▼ |
| Color | `color:0.2` | **44.6 → 71.0** ▲ | 64.8 → 64.2 | **40.2 → 83.0** ▲ | 89.4 → 77.0 ▼ |
| Light | `light:0.3` | **66.8 → 75.4** ▲ | 64.0 → 57.4 ▼ | **31.8 → 60.4** ▲ | 99.6 → 93.0 ▼ |
| Occlusion | `occlude:0.15` | **3.4 → 14.2** ▲ | 59.2 → 54.4 ▼ | **22.6 → 41.8** ▲ | 71.0 → 56.6 ▼ |
| Camera shift | `shift:5` | 77.2 → 66.4 ▼ | **79.2 → 86.6** ▲ | **25.4 → 38.0** ▲ | 97.2 → 74.0 ▼ |
| Blur | `blur:1.0` | 84.6 → 83.0 | 100.0 → 100.0 | **91.4 → 95.0** ▲ | 99.6 → 94.4 ▼ |
| Black frames | `blank:0.2` | 69.0 → 68.6 | 92.4 → 91.2 | 83.6 → 84.0 | 96.4 → 88.8 ▼ |
| Mild camera mix | `cam_mild` | **44.2 → 65.2** ▲ | 55.0 → 53.0 | **15.2 → 32.2** ▲ | 97.4 → 74.4 ▼ |
| Hard camera mix | `cam_hard` | **4.0 → 7.6** ▲ | 50.6 → 46.2 ▼ | **7.0 → 11.6** ▲ | 56.4 → 47.8 ▼ |
| Mild full mix | `full_mild` | **40.0 → 55.0** ▲ | 53.8 → 52.2 | **16.0 → 28.4** ▲ | 95.8 → 73.8 ▼ |
| Hard full mix | `full_hard` | **4.6 → 9.8** ▲ | 51.4 → 46.2 ▼ | 10.0 → 13.0 | 70.2 → 53.2 ▼ |

[`eval/perturb.py`](eval/perturb.py) defines every perturbation and mix. Control and physics changes mostly make little
difference between the models outside TwoRoom.

<details>
<summary>Control and physics perturbations</summary>

| Task | `--perturb` | INTACT | Ours | Fixed / broken | p |
| :--- | :--- | ---: | ---: | ---: | ---: |
| PushT | `act_noise:0.05` | 77.4 | 78.0 | 44 / 41 | 0.83 |
| PushT | `bias:0.05` | 43.4 | 43.6 | 50 / 49 | 1.00 |
| PushT | `ctrl_real` | 67.2 | 67.2 | 47 / 47 | 1.00 |
| PushT | `damping:0.5` | 45.2 | 49.6 | 44 / 22 | 0.009 |
| PushT | `deadzone:0.05` | 83.8 | 79.2 | 33 / 56 | 0.019 |
| PushT | `delay:3` | 83.4 | 80.8 | 31 / 44 | 0.17 |
| PushT | `friction:3` | 69.4 | 65.2 | 35 / 56 | 0.035 |
| PushT | `gain:0.75` | 53.2 | 53.2 | 48 / 48 | 1.00 |
| PushT | `nudge:40` | 11.0 | 9.4 | 15 / 23 | 0.26 |
| Cube | `act_noise:0.1` | 100.0 | 100.0 | 0 / 0 | 1.00 |
| Cube | `bias:0.1` | 89.4 | 91.0 | 13 / 5 | 0.096 |
| Cube | `damping:5` | 100.0 | 100.0 | 0 / 0 | 1.00 |
| Cube | `deadzone:0.1` | 99.8 | 99.0 | 1 / 5 | 0.22 |
| Cube | `delay:3` | 100.0 | 100.0 | 0 / 0 | 1.00 |
| Cube | `friction:0.25` | 100.0 | 100.0 | 0 / 0 | 1.00 |
| Cube | `gain:0.75` | 91.2 | 94.2 | 17 / 2 | <0.001 |
| Cube | `lag:2+delay:2+gain:0.9+act_noise:0.1` | 98.8 | 99.4 | 4 / 1 | 0.38 |
| Cube | `mass:4` | 80.8 | 80.6 | 15 / 16 | 1.00 |
| Reacher | `act_noise:0.15` | 77.6 | 77.0 | 25 / 28 | 0.78 |
| Reacher | `bias:0.15` | 30.4 | 30.6 | 22 / 21 | 1.00 |
| Reacher | `damping:5` | 3.2 | 3.4 | 2 / 1 | 1.00 |
| Reacher | `deadzone:0.15` | 58.2 | 56.2 | 68 / 78 | 0.46 |
| Reacher | `delay:3` | 91.8 | 94.2 | 20 / 8 | 0.036 |
| Reacher | `gain:0.75` | 68.0 | 69.6 | 63 / 55 | 0.52 |
| Reacher | `lag:2+delay:2+gain:0.9+act_noise:0.15` | 62.6 | 59.6 | 25 / 40 | 0.082 |
| Reacher | `mass:4` | 65.4 | 70.6 | 46 / 20 | 0.002 |
| TwoRoom | `act_noise:0.22` | 98.2 | 93.8 | 7 / 29 | <0.001 |
| TwoRoom | `bias:0.22` | 93.2 | 87.6 | 5 / 33 | <0.001 |
| TwoRoom | `deadzone:0.22` | 99.2 | 92.0 | 4 / 40 | <0.001 |
| TwoRoom | `delay:3` | 99.8 | 93.8 | 1 / 31 | <0.001 |
| TwoRoom | `gain:0.75` | 96.6 | 90.2 | 2 / 34 | <0.001 |
| TwoRoom | `lag:2+delay:2+gain:0.9+act_noise:0.22` | 96.6 | 91.6 | 6 / 31 | <0.001 |

</details>

### Why TwoRoom fails

TwoRoom has two rooms that look alike, with a vertical wall containing a small doorway splitting them. Away from the doorway, an action has the same effect in both. An encoder
trained only by actions can learn its y-positioning through failure or success in passing through the doorway. But, without any commonly occurring way to 'fail' distinguishing the first room from the second, x-position can be learned as mostly relative to the room it is in. [Linear probes](tools/probe_tworoom.py) on 6,000 frames (5,000 to fit, 1,000 to test, averaged over three random draws) agree:

| Probe target | INTACT | Ours |
| :--- | ---: | ---: |
| Vertical position (R²) | 0.98 | 1.00 |
| Horizontal position within the room (R²) | 0.94 | 0.99 |
| Horizontal position overall (R²) | 0.96 | 0.56 |
| Which room (accuracy) | 99.9% | 98.9% |

The same weakness may apply to any task that depends on scenery the actions don't affect.

## Method

What trains the visual encoder:

| Signal | INTACT | Ours |
| :--- | :---: | :---: |
| Forward prediction of the next latent | yes | no, trains the predictor and shared core only |
| SIGReg and SADL regularizers | yes | no, computed for logging only |
| Local and goal action losses (the actor) | yes | yes |
| Inverse dynamics | no | yes |
| Action bridge | no | yes |

- **Inverse head.** Predicts the action from two consecutive latents. It never sees the previous action, which would let
  it guess from momentum instead of looking.
- **Tension weighting.** Measures how much the inverse head's answer changes when the real next latent is replaced by the
  predicted one. After 300 steps, transitions with more disagreement get more weight in the inverse loss, between 0.25
  and 4 times the average before renormalizing.
- **Action bridge.** A one-sided penalty, active only when the encoder's features carry less capacity than the inverse
  head's action features. It reaches the encoder but not the projector or the inverse head.

The inverse head and the bridge exist only during training. The deployed model is INTACT's, at about 9.0M parameters. The
losses are in [`src/model/action_causal.py`](src/model/action_causal.py).

## Setup

Python 3.10. Training needs an NVIDIA GPU with BF16 support (`--precision fp32` avoids BF16). Evaluation also runs on a CPU. On macOS,
run `export MUJOCO_GL=glfw` before evaluating.

```bash
git clone https://github.com/johnlowe0807/AC-INTACT.git
cd AC-INTACT

# NVIDIA GPU only: install the CUDA build of PyTorch first
pip install "torch==2.11.*" torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt

# Tests: CPU, no downloads
python tests/test_action_causal.py
python tests/test_perturb.py
```

The datasets and INTACT checkpoints are on [Hugging Face](https://huggingface.co/DavidSunok/SADL):

| Task | Dataset file | Full size | Evaluation file |
| :--- | :--- | ---: | ---: |
| PushT | `pusht_expert_train.h5` | 46 GB | 2.8 GB |
| Cube | `cube_single_expert.h5` | 102 GB | 8.1 GB |
| Reacher | `reacher.h5` | 99 GB | 4.9 GB |
| TwoRoom | `tworoom.h5` | 13 GB | use the full file |

Training needs the full file. For evaluation alone, `tools/make_eval_file.py` builds the smaller file without downloading
the full one. It holds images only for the episodes that the five evaluation seeds use. Keep the dataset's file name.

## Usage

The final AC-INTACT model for each task is on [Hugging Face](https://huggingface.co/johnlowe0807/AC-INTACT), so you can
evaluate without training:

```bash
hf download johnlowe0807/AC-INTACT --include "models/*" --local-dir ac-intact
```

Then pass, for example, `--checkpoint ac-intact/models/reacher` to `evaluate.py` below.

Example on Reacher. First evaluate INTACT:

```bash
hf download DavidSunok/SADL --include "checkpoints/intact/single_task/seed3072/*" --local-dir hf
mkdir -p data
python tools/make_eval_file.py data/reacher.h5 --task reacher

python evaluate.py --checkpoint hf/checkpoints/intact/single_task/seed3072/reacher --task reacher --data-dir data \
    --seeds 0 1 42 2 3 --seed-resets --action-stats checkpoint --output results/reacher_intact.json
```

Then train, evaluate and compare:

```bash
hf download DavidSunok/SADL datasets/reacher.h5 --local-dir hf
python train_action_causal.py hf/datasets/reacher.h5 runs/reacher --task reacher

python evaluate.py --checkpoint runs/reacher/exports/reacher --task reacher --data-dir data \
    --seeds 0 1 42 2 3 --seed-resets --action-stats checkpoint --output results/reacher_ours.json

python tools/compare.py results/reacher_intact.json results/reacher_ours.json
```

Running the same training command again resumes an interrupted run. For TwoRoom, add `--epochs 3` to match the three passes
our model had; the default is one. PushT also needs action statistics:

```bash
python train_action_causal.py hf/datasets/pusht_expert_train.h5 runs/pusht --task pusht \
    --action-stats hf/checkpoints/intact/single_task/seed3072/pusht/action_stats.json
```

To test a perturbation, add for example `--perturb cam_mild` to both evaluations. If memory is short, `--env-batch 10` runs
10 episodes at a time. It changes the perturbations' random draws, so use the same value for every model you compare. The
results above used 10 for Cube and Reacher, 20 for TwoRoom and the default for PushT.

### Training cost

Measured on one NVIDIA L4 (Google Colab):

| Task | Batch | Passes | Steps | Time | Peak memory allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PushT | 128 | 1 | 11,599 | 3.0 h | 4.5 GiB |
| Cube | 256 | 1 | 5,696 | 8.1 h | 8.8 GiB |
| Reacher | 256 | 1 | 5,696 | 8.9 h | 8.8 GiB |
| TwoRoom | 256 | 3 | 5,600 | 2.8 h | 8.8 GiB |

Cube's time was limited by disk reads.

### Few-shot adaptation

[`tools/perturb_adapt.py`](tools/perturb_adapt.py) records a few simulated demonstrations under a perturbation and
fine-tunes a model on them.

## Evaluation protocol

Each episode starts from a dataset state, with the goal 25 steps ahead and at most 50 actions. The planner looks at the
camera only twice, before actions 0 and 25, and executes 25 actions after each look. There is no candidate search.

`evaluate.py` defaults to INTACT's published settings: seeds 0, 1 and 42, unseeded simulator resets, and action
statistics from the dataset. The results above use five seeds, repeatable resets (`--seed-resets`) and the checkpoint's
own action statistics.

## Limitations

- **One training seed.** The tests above cover variation between episodes, not between training runs.
- **Training is not identical to INTACT's.** Our TwoRoom model had three passes over the data against INTACT's one (one
  pass, then extended). Our PushT model used batch 128 instead of 256 and held out 15 of 185 demonstrations.
- **The released models predate this repository.** They were trained with an earlier version of this code and converted to
  its format. We have not retrained them with `train_action_causal.py`.
- **Evaluation episodes come from the training datasets.** Success does not measure generalization to new scenes.
- **Two looks per episode.** Camera delay and dropped frames test one late image, not continuous visual feedback.
- **No ablation here.** The results don't show how much each training change contributes.

## Repository

| Path | Contents |
| :--- | :--- |
| `train_action_causal.py` | Train one task on one GPU |
| `evaluate.py` | Evaluate a checkpoint, with optional perturbations |
| `src/model/action_causal.py` | The training losses added here |
| `src/` | INTACT's model and training loop |
| `eval/` | Evaluation protocol and perturbations |
| `tools/` | Compare results, export checkpoints, build evaluation files, adapt to a perturbation |
| `tests/` | CPU tests |

## Credits

This is an independent, modified version of the INTACT and SADL code from
[zju3dv/SADL](https://github.com/zju3dv/SADL), which also publishes the datasets and baseline checkpoints. It was not made
or endorsed by the original authors. INTACT builds on [LeWorldModel](https://github.com/lucas-maes/le-wm) and
[stable-worldmodel](https://github.com/galilai-group/stable-worldmodel).

[LICENSE](LICENSE) (MIT) keeps the original copyright line and adds one for the changes; [NOTICE.md](NOTICE.md) lists what
was changed. Developed with AI assistance.

If you use this code, please cite the work it builds on:

```bibtex
@article{sun2026intact,
  title   = {{INTACT}: Isomorphic Intent-to-Action Learning for Search-Free World Models},
  author  = {Sun, Junhan and Geng, Qizhao and Du, Jiawei and Xu, Haoyan and Wang, Yuchen and Liu, Mingzhe and
             Wang, Qiaozhi and Yang, Guangxin and Huang, Zengxiang and Luo, Haoyang and Chen, Jianjie and
             Zhang, Haifeng and Hong, Zhengdong and Wang, Jingjing and Zhu, Yuke and Feng, Yigui and
             Wang, Zhexiong and Dong, Fanrong and Zhao, Hao and Zhang, Guofeng},
  journal = {arXiv preprint arXiv:2607.26056},
  year    = {2026}
}

@article{sun2026sadl,
  title   = {{SADL}: On the Demand-Supply Geometry of Representation Collapse},
  author  = {Sun, Junhan and Feng, Yigui and Liu, Mingzhe and Xu, Haoyan and Ye, Lei and Han, Ziqi and
             Bai, Hanru and Zhang, Yanzhao and Zhao, Hao and Zhang, Guofeng},
  journal = {arXiv preprint arXiv:2611.21596},
  year    = {2026}
}

@article{maes2026leworldmodel,
  title   = {{LeWorldModel}: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author  = {Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint arXiv:2603.19312},
  year    = {2026}
}
```
