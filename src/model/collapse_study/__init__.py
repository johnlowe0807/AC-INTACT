"""Regularizers and attention-backend routing used by shared-BN model."""

from .regularizers import CanonicalCapacityMatching
from .sdpa import LayerwiseSDPARouter, configure_training_sdpa, resolve_layer_backends

__all__ = ["CanonicalCapacityMatching", "LayerwiseSDPARouter", "configure_training_sdpa", "resolve_layer_backends"]
