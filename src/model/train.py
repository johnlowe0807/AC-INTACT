"""Dataset and intent construction shared by training and fine-tuning."""

from __future__ import annotations

import os

# This must be set before CUDA creates a cuBLAS handle.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf, open_dict

from utils import (
    PreviousActionDataset,
    get_column_normalizer,
    get_column_stats,
    get_img_preprocessor,
)


def construct_intents(
    embeddings: torch.Tensor,
    intent_mode: str,
    local_start: int = 0,
    goal_start: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct attached physical intents and deployable terminal-goal intents."""
    max_start = embeddings.size(1) - 2
    if local_start < 0 or local_start > max_start:
        raise ValueError(
            f"local_start must be in [0, T-2], got {local_start} for T={embeddings.size(1)}"
        )
    if goal_start < 0 or goal_start > max_start:
        raise ValueError(
            f"goal_start must be in [0, T-2], got {goal_start} for T={embeddings.size(1)}"
        )
    current = embeddings[:, local_start:-1]
    successor = embeddings[:, local_start + 1 :]
    local = successor - current
    deployment_current = embeddings[:, goal_start:-1]
    goal = embeddings[:, -1:].detach().expand_as(deployment_current)
    displacement = goal - deployment_current
    if intent_mode == "waypoint":
        remaining = torch.arange(
            deployment_current.size(1),
            0,
            -1,
            device=embeddings.device,
            dtype=embeddings.dtype,
        ).view(1, -1, 1)
        deployment = displacement / remaining
    elif intent_mode == "goal_displacement":
        deployment = displacement
    else:
        raise ValueError(f"Unknown intent mode: {intent_mode}")
    return local, deployment


def build_dataset(cfg):
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    is_lance = str(dataset_name).endswith(".lance")
    if is_lance:
        # Lance already batches random row access efficiently. Preloading every
        # numeric column duplicates gigabytes once the training stack is imported.
        dataset_cfg["keys_to_cache"] = []
    cache_dir = os.environ.get("LOCAL_DATASET_DIR")
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )

    action_mean, action_std = get_column_stats(dataset, "action")
    transforms = [
        get_img_preprocessor("pixels", "pixels", img_size=cfg.img_size)
    ]
    # The JEPA consumes pixels and actions only. Proprio/state remain available
    # in the batch for diagnostics but do not need full-column normalization.
    transforms.append(
        get_column_normalizer(
            dataset,
            "action",
            "action",
            stats=(action_mean, action_std),
            raw_nan_value=0.0,
        )
    )

    with open_dict(cfg):
        action_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")
        cfg.model.action_encoder.input_dim = action_dim
        if cfg.model.intent_actor is not None:
            cfg.model.intent_actor.action_dim = action_dim
    dataset.transform = spt.data.transforms.Compose(*transforms)
    if is_lance:
        getattr(dataset, "_cache", {}).pop("action", None)
        update_fetch_columns = getattr(dataset, "_update_fetch_columns", None)
        if update_fetch_columns is not None:
            update_fetch_columns()
    return PreviousActionDataset(dataset, action_mean, action_std)
