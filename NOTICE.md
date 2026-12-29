# Attribution

This repository is a modified version of INTACT / SADL (Junhan Sun, Hao Zhao, Guofeng Zhang;
https://github.com/zju3dv/SADL), used under the MIT License. The first copyright line in `LICENSE` is
theirs, kept as that license requires; the second covers the changes made here. The action-causal training method, the
evaluation changes, the perturbation tests and the tools for adapting to a perturbation were added here. They are not the work of the original authors, who have not reviewed or endorsed this project. The first two commits in
the git history are the original authors' release, so every later change can be seen against it.

INTACT itself builds on the latent world-modeling ecosystem of LeWM / LeWorldModel (Lucas Maes, Quentin Le Lidec, Damien
Scieur, Yann LeCun, Randall Balestriero; https://github.com/lucas-maes/le-wm) and stable-worldmodel
(https://github.com/galilai-group/stable-worldmodel). The LeWM-derived files are `module.py`, `jepa.py`, `train.py`,
`utils.py` and their Hydra configurations under `src/model/`, and `eval/protocol.py` (from LeWM's `eval.py`). The LeWM MIT
notice is kept in `third_party/LeWM-MIT-LICENSE.txt`.

Datasets, simulator assets and checkpoints are not relicensed here.
