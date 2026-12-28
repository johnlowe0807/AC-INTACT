"""Action normalizer built from a checkpoint's own action_stats.json instead of the eval dataset.

By default the evaluator refits a StandardScaler on the dataset it is given. On the full training
dataset that matches the checkpoint's training statistics; on a subset it does not, and every
de-normalized action is biased. evaluate.py --action-stats checkpoint selects this scaler through
the EVAL_SPEC "action_scaler" hook ("checkpoint_stats:scaler").
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn import preprocessing


class _CheckpointStatsScaler:
    def fit(self, col_data=None):
        path = os.environ["CHECKPOINT_ACTION_STATS"]
        stats = json.loads(open(path).read())
        mean = np.asarray(stats["mean"], dtype=np.float64)
        std = np.asarray(stats["std"], dtype=np.float64)
        scaler = preprocessing.StandardScaler()
        scaler.mean_ = mean
        scaler.scale_ = std
        scaler.var_ = std ** 2
        scaler.n_features_in_ = mean.size
        scaler.n_samples_seen_ = np.int64(1)
        if col_data is not None and np.asarray(col_data).shape[-1] != mean.size:
            raise ValueError(f"action width {np.asarray(col_data).shape[-1]} != stats width {mean.size}")
        return scaler


scaler = _CheckpointStatsScaler()
