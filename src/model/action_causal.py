"""Action-causal JEPA: INTACT's shared model with a visual encoder shaped only by what its actions cause.

The deployed model is INTACT's (encoder, projector, predictor, actor); only training differs (src/engine.py):

  forward loss  latent MSE on sg(z), so it trains the predictor and never the encoder. SIGReg and the visual SADL
                bridge contribute no gradient.
  inverse head  [z_t, dz_t, z_t * dz_t] -> hidden -> hidden (= u_t) -> (mean, log std) of a_t. It never sees the
                previous action, which would be a momentum shortcut. Trained with the actor's masked Gaussian NLL.
  tension       tau_t = |mean_inv(z_t, z_{t+1}) - mean_inv(z_t, z^_{t+1})| over the task's action dimensions, where
                z^_{t+1} is the forward predictor's own output. After `warmup_steps`, clip(tau_t / mean tau, w_min,
                w_max), renormalized to mean 1, weights the inverse loss per transition. No gradient.
  action bridge a one-sided capacity demand from sg(u_t) on the encoder trunk h, before the projector.
  actor losses  INTACT's local and goal action NLL, unchanged.

The inverse head and the bridge are used in training only.
"""
from __future__ import annotations

import math

import torch
from shared_model import SharedJEPA
from torch import nn

MIN_LOG_STD, MAX_LOG_STD = -5.0, 2.0   # SharedActor's clamp (shared_model.py)
QUANTILES = (0.1, 0.5, 0.9)
ENCODER_GROUP = ("encoder.", "projector.", "inv_head.")


def settings(inv_weight=1.0, warmup_steps=300, w_min=0.25, w_max=4.0, inv_hidden=192, bridge_weight=0.01) -> dict:
    """The training cell's `action_causal` entry (src/protocol.py describes the rest of the cell)."""
    if inv_weight < 0 or warmup_steps < 0 or not 0 < w_min <= 1 <= w_max or inv_hidden < 1 or bridge_weight < 0:
        raise ValueError("action_causal settings: inv_weight, warmup_steps, bridge_weight >= 0; "
                         "0 < w_min <= 1 <= w_max; inv_hidden >= 1")
    return dict(inv_weight=inv_weight, warmup_steps=warmup_steps, w_min=w_min, w_max=w_max, inv_hidden=inv_hidden,
                bridge_weight=bridge_weight)


class InverseHead(nn.Module):
    """Inverse dynamics with no previous action: (z_t, z_{t+1}) -> (mean, log std) of a_t, and its last hidden u_t."""

    def __init__(self, dim: int, action_dim: int, hidden: int = 192):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3 * dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                  nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.out = nn.Linear(hidden, 2 * action_dim)

    def forward(self, z, successor):
        delta = successor - z
        u = self.body(torch.cat((z, delta, z * delta), -1))
        mean, log_std = self.out(u).chunk(2, -1)
        return mean, log_std.clamp(MIN_LOG_STD, MAX_LOG_STD), u


class ActionCausalJEPA(SharedJEPA):
    """INTACT's shared model plus the inverse head, built last so every shared weight starts as INTACT's."""

    def __init__(self, *, inv_hidden: int = 192, **kwargs):
        super().__init__(**kwargs)
        self.inv_head = InverseHead(self.intent_actor.embed_dim, self.max_action_dim, inv_hidden)


# --- inverse loss ---

def masked_nll(mean, log_std, target, mask, dims):
    """SharedActor's per-step NLL and L1 (src/engine.py task_loss): averaged over the task's action dimensions."""
    nll = .5 * ((target - mean).square() * torch.exp(-2 * log_std) + 2 * log_std)
    return (nll * mask).sum(-1) / dims, ((target - mean).abs() * mask).sum(-1) / dims


@torch.no_grad()
def tension(model, z, prediction, mask):
    """tau [B, T-1]: how far the inverse head's action moves when the real next latent is swapped for the forward
    predictor's."""
    current, successor = z[:, :-1], z[:, 1:]
    real = model.inv_head(current, successor)[0].float()
    predicted = model.inv_head(current, prediction.to(current.dtype))[0].float()
    return ((real - predicted).square() * mask).sum(-1).sqrt()


def tension_weights(tau, s: dict):
    """Clipped, mean-1 transition weights, without gradient."""
    mean = tau.mean()
    w = (tau / (mean + 1e-6)).clamp(s["w_min"], s["w_max"])
    w = w / w.mean()
    return torch.where(mean < 1e-6, torch.ones_like(w), w).detach()


def inverse_loss(model, z, action, prediction, mask, dims, step: int, s: dict):
    """Per-sample weighted inverse NLL [B] (attached to z), the weights [B, T-1], u [B, T-1, Du] and detached logs.

    z [B, T, D] from the visual forward; action [B, T, A] padded; prediction [B, T-1, D] = z^_{t+1}, detached; mask
    [B, 1, A] and dims [B, 1] as task_loss builds them.
    """
    mean, log_std, u = model.inv_head(z[:, :-1], z[:, 1:])
    nll, l1 = masked_nll(mean.float(), log_std.float(), action[:, :-1].float(), mask, dims)
    tau = tension(model, z, prediction, mask)
    formula = tension_weights(tau, s)
    live = step >= s["warmup_steps"]
    w = formula if live else torch.ones_like(tau)
    with torch.no_grad():
        raw = tau / (tau.mean() + 1e-6)
        q = torch.quantile(tau.flatten().float(), torch.tensor(QUANTILES, device=tau.device))
        log = dict(inv_nll=nll.mean(), inv_nll_weighted=(w * nll).mean(), inv_l1=l1.mean(),
                   latent_error=(prediction.float() - z[:, 1:].float()).norm(dim=-1).mean(),
                   tension_weights_live=torch.tensor(float(live), device=z.device),
                   tension_mean=tau.mean(), tension_p10=q[0], tension_median=q[1], tension_p90=q[2],
                   weight_ess=formula.sum().square() / formula.square().sum() / formula.numel(),
                   weight_clip_low=(raw < s["w_min"]).float().mean(),
                   weight_clip_high=(raw > s["w_max"]).float().mean())
    return (w * nll).mean(1), w, u.detach(), log


# --- action bridge ---

def weighted_excitation(x, w, snr, eps):
    """SADL's relative-excitation capacity (collapse_study/regularizers.py) with sample weights.
    x [N, D], w [N] with mean 1."""
    total = w.sum()
    mean = (w[:, None] * x).sum(0) / total
    centered = x - mean
    covariance = (centered * w[:, None]).T @ centered / total
    energy = ((w[:, None] * x.square()).sum() / (total * x.size(1))).clamp_min(eps)
    relative = covariance / energy
    eye = torch.eye(relative.size(0), device=x.device, dtype=x.dtype)
    logdet = torch.linalg.slogdet(eye + snr * relative)[1]
    return (logdet / (relative.size(0) * math.log1p(snr))).clamp(0.0, 1.0)


def weighted_cca(h, u, w, ridge, snr, eps):
    """SADL's canonical capacity (collapse_study/regularizers.py) with the same sample weights on h, u and their
    cross-covariance. h [N, Dh], u [N, Du], w [N] with mean 1."""
    total = w.sum()
    h = h - (w[:, None] * h).sum(0) / total
    u = u - (w[:, None] * u).sum(0) / total
    covariance_h = (h * w[:, None]).T @ h / total
    covariance_u = (u * w[:, None]).T @ u / total
    covariance_hu = (h * w[:, None]).T @ u / total
    scale_h = covariance_h.diagonal().mean().clamp_min(eps)
    scale_u = covariance_u.diagonal().mean().clamp_min(eps)
    chol_h = torch.linalg.cholesky(covariance_h + ridge * scale_h * torch.eye(h.size(1), device=h.device, dtype=h.dtype))
    chol_u = torch.linalg.cholesky(covariance_u + ridge * scale_u * torch.eye(u.size(1), device=u.device, dtype=u.dtype))
    left = torch.linalg.solve_triangular(chol_h, covariance_hu, upper=False)
    canonical = torch.linalg.solve_triangular(chol_u, left.T, upper=False).T
    gram = canonical @ canonical.T if canonical.size(0) <= canonical.size(1) else canonical.T @ canonical
    eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
    logdet = torch.linalg.slogdet(eye + snr * gram)[1]
    return (logdet / (gram.size(0) * math.log1p(snr))).clamp(0.0, 1.0)


def action_bridge(regularizer, h, u, w, weight: float):
    """(loss, logs). The trunk h must carry as much capacity as the inverse head's action features u, and carry u.

    demand = C_exc(sg u; w), supply = min(C_exc(h; w), CCA(h, sg u; w)), loss = weight * relu(log demand - log
    supply)^2. h [B, T, Dh] is aligned with u [B, T-1, Du] and the tension weights w [B, T-1]. Gradient reaches the
    encoder through h only, never the projector or the inverse head.
    """
    r = regularizer
    with torch.autocast(device_type=h.device.type, enabled=False):
        hf = h[:, :-1].float().reshape(-1, h.shape[-1])
        uf = u.detach().float().reshape(-1, u.shape[-1])
        wf = w.detach().float().reshape(-1)
        demand = weighted_excitation(uf, wf, r.snr, r.eps)
        excitation = weighted_excitation(hf, wf, r.snr, r.eps)
        capacity = weighted_cca(hf, uf, wf, r.ridge, r.snr, r.eps)
        supply = torch.minimum(excitation, capacity)
        gap = torch.relu(torch.log(demand + r.eps) - torch.log(supply + r.eps))
        loss = weight * gap.square()
    return loss, dict(bridge_demand=demand.detach(), bridge_supply=supply.detach(),
                      bridge_excitation=excitation.detach(), bridge_cca=capacity.detach(),
                      bridge_gap=gap.detach(), bridge_loss=loss.detach())


# --- fine-tuning ---

def clip_gradients(model, max_norm: float):
    """Clip encoder, projector and inverse head apart from the predictor, actor and action encoder.

    Returns (larger group norm, encoder group norm, policy group norm). Accepts the model or its MixedModel wrapper.
    """
    encoder, policy = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            name = name.split(".", 2)[2] if name.startswith("models.") else name
            (encoder if name.startswith(ENCODER_GROUP) else policy).append(p)
    norm_encoder = torch.nn.utils.clip_grad_norm_(encoder, max_norm)
    norm_policy = torch.nn.utils.clip_grad_norm_(policy, max_norm)
    return torch.maximum(norm_encoder, norm_policy), norm_encoder, norm_policy
