"""Perturbation tests for INTACT's 4-task benchmark (evaluate.py --perturb).

Everything runs in the simulator: these change the simulated camera, controls or physics. No real robot, camera or lab
is involved.

Supports single perturbations (``kind:value``), ``+``-composed specs (e.g. ``light:0.25+shift:4+lag:2+gain:0.9``),
and named profiles (``cam_mild``, ``cam_hard``, ``ctrl_real``, ``full_mild``, ``full_hard``).

Camera / sensor (all tasks; by default only live frames are perturbed — add ``goal:1`` to also shoot the goal photo
with the perturbed camera, as in ``lab_cam`` / ``lab_full``):
    pixels:<sigma>     i.i.d. Gaussian pixel noise, sigma in 0-255 units, fresh every frame
    blank:<p>          whole frame zeroed to black with probability p
    lag:<k>            policy sees the frame from k environment actions ago (constant camera latency)
    light:<delta>      per-episode brightness, contrast and gamma shift (0 <= delta <= 1)
    color:<sigma>      per-episode RGB white-balance / color-temperature channel gain shift (0 <= sigma <= 1)
    blur:<sigma>       Gaussian defocus / motion blur with spatial std sigma pixels
    shift:<px>         per-episode camera mount offset in [-px, +px] + per-frame micro-vibration (edge-padded)
    occlude:<frac>     drifting rectangular patch occlusion covering area fraction frac (0 <= frac <= 1)
    freeze:<p>         camera packet drop: repeat the previous frame with probability p

Deployment modifiers:
    fixed:<id>         fix per-episode hardware params (shift mount, light, color, bias) to deterministic instance <id> >= 1
                       across all envs, episodes and seeds (one fixed simulated camera rig rather than domain randomization)
    goal:<0|1>         when 1, apply the camera's static spatial/photometric/noise transform to info_dict['goal'] too

Control loop / actuation (all tasks):
    delay:<k>          every action reaches the environment k environment actions late (first k hold still)
    gain:<scale>       actuator gain mismatch: scale every executed action by scale > 0
    act_noise:<sigma>  per-step additive Gaussian execution jitter (sigma >= 0)
    bias:<mag>         per-episode constant actuator zero-offset drawn in [-mag, +mag]
    deadzone:<eps>     stiction / backlash: zero action components with |a| < eps

Physics / dynamics (task-specific):
    nudge:<px>         PushT only: move the block <px> at environment action 10
    friction:<val>     PushT: contact friction mu (shape.friction = mu^0.5); MuJoCo: scale geom_friction by val
    damping:<val>      PushT: space.damping = val; MuJoCo: scale dof_damping by val
    mass:<mult>        MuJoCo (cube, reacher): scale body_mass by mult > 0

Random draws depend only on (seed, stream, env_offset, action), never on the controller, so every model meets the
exact same noise on the same episode. env_offset is the batch's first episode, so compare only runs with the same
evaluate.py --env-batch.

The Direct planner looks twice per episode, before actions 0 and 25, and executes 25 actions on each look. Camera
perturbations therefore act on those two frames only: lag and freeze cannot change the first one, so they test one
late frame, not continuous visual feedback. The previous-action input is the action that was executed, after gain,
noise and delay.
"""
from __future__ import annotations

import numpy as np
from action_history import _PolicyWrapper

NUDGE_ACTION = 10
EPISODE_RNG_TAG = 1_000_003
LOW, HIGH = 60.0, 452.0   # keep a nudged block clear of the walls (PushT arena 5..506)

# A kind's position in KINDS seeds its random stream, so the order must not change.
BASE_KINDS = ("nudge", "friction", "damping", "pixels", "blank", "lag", "delay")
NEW_CAMERA = ("light", "color", "blur", "shift", "occlude", "freeze")
NEW_ACTUATION = ("gain", "act_noise", "bias", "deadzone")
NEW_PHYSICS = ("mass",)

PHYSICS = ("nudge", "friction", "damping", "mass")
CAMERA = ("pixels", "blank", "lag") + NEW_CAMERA
ACTUATION = ("delay",) + NEW_ACTUATION
META = ("fixed", "goal")
KINDS = BASE_KINDS + NEW_CAMERA + NEW_ACTUATION + NEW_PHYSICS + META
STREAM = {kind: code for code, kind in enumerate(KINDS)}

PROFILES = {
    "cam_mild": "light:0.25+blur:1.0+shift:4+pixels:10",
    "cam_hard": "light:0.4+color:0.2+blur:1.5+shift:8+occlude:0.15+freeze:0.15",
    "ctrl_real": "lag:2+delay:2+gain:0.9+act_noise:0.05",
    "full_mild": "light:0.25+shift:4+pixels:10+lag:2+gain:0.9",
    "full_hard": "light:0.35+blur:1.0+shift:6+occlude:0.1+freeze:0.1+lag:2+delay:2+gain:0.85+act_noise:0.05",
    # Fixed-rig perturbations: one fixed crooked/dim/tinted camera rig (shooting both live frames and
    # the goal photo), plus realistic per-frame sensor jitter/noise and (in lab_full) control-loop mismatch.
    "lab_cam": "fixed:1+goal:1+light:0.3+color:0.15+blur:1.0+shift:5+pixels:10",
    "lab_full": "fixed:1+goal:1+light:0.3+color:0.15+blur:1.0+shift:5+pixels:10+lag:2+delay:2+gain:0.85+act_noise:0.05",
}


def parse(text: str) -> tuple[str, float]:
    """Parse one atomic ``kind:value`` perturbation."""
    kind, _, value = text.strip().partition(":")
    if kind not in KINDS or not value:
        raise ValueError(f"--perturb needs one of {', '.join(k + ':<value>' for k in KINDS)} "
                         f"or a profile ({', '.join(PROFILES)}), got {text!r}")
    number = float(value)
    if kind in ("blank", "freeze", "light", "color", "occlude") and not 0.0 <= number <= 1.0:
        raise ValueError(f"{kind} must be in [0, 1], got {number}")
    if kind in ("delay", "lag") and (number < 0 or number != int(number)):
        raise ValueError(f"{kind} is a whole number of actions, got {number}")
    if kind == "fixed" and (number < 1 or number != int(number)):
        raise ValueError(f"fixed needs a positive integer id >= 1, got {number}")
    if kind == "goal" and number not in (0.0, 1.0):
        raise ValueError(f"goal must be 0 or 1, got {number}")
    if kind in ("pixels", "blur", "shift", "act_noise", "bias", "deadzone", "nudge", "friction", "damping") and number < 0:
        raise ValueError(f"{kind} needs value >= 0, got {number}")
    if kind in ("gain", "mass") and number <= 0:
        raise ValueError(f"{kind} needs value > 0, got {number}")
    return kind, number


def parse_spec(text: str) -> list[tuple[str, float]]:
    """Parse a single perturbation, a named profile, or a ``+``-composed combination."""
    parts: list[str] = []
    for token in text.split("+"):
        token = token.strip()
        if not token:
            raise ValueError(f"empty perturbation term in {text!r}")
        if token in PROFILES:
            parts.extend(PROFILES[token].split("+"))
        else:
            parts.append(token)
    parsed = [parse(p) for p in parts]
    seen: set[str] = set()
    for kind, _ in parsed:
        if kind in seen:
            raise ValueError(f"duplicate perturbation {kind!r} in {text!r}")
        seen.add(kind)
    return parsed


def nudge(env, pixels: float, rng) -> None:
    angle = rng.uniform(0, 2 * np.pi)
    offset = pixels * np.array([np.cos(angle), np.sin(angle)])
    start = np.array(env.block.position)
    target = start + offset
    if ((target < LOW) | (target > HIGH)).any():
        target = start - offset
    env.block.position = tuple(np.clip(target, np.minimum(LOW, start), np.maximum(HIGH, start)).tolist())
    env.space.reindex_shapes_for_body(env.block)


def _mujoco_model(env):
    """Find a MuJoCo MjModel on gymnasium/ogbench (env.model) or dm_control (env.physics.model)."""
    cur = env
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        model = getattr(cur, "model", None)
        if model is not None and hasattr(model, "geom_friction"):
            return model
        physics = getattr(cur, "physics", None)
        pmodel = getattr(physics, "model", None) if physics is not None else None
        if pmodel is not None and hasattr(pmodel, "geom_friction"):
            return pmodel
        cur = getattr(cur, "env", None)
    return None


def frame_scale(frames: np.ndarray) -> float:
    """Pixel range: 255 for integer frames or float frames in 0-255, 1 for float frames in 0-1."""
    if np.issubdtype(frames.dtype, np.integer):
        return 255.0
    return 255.0 if float(np.nanmax(frames)) > 1.5 else 1.0


def _hwc_view(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return a float32 view with shape (B, H, W, C) and whether input was channels-first."""
    if arr.ndim < 3:
        raise ValueError(f"expected image array with >= 3 dims, got shape {arr.shape}")
    if arr.shape[-1] in (1, 3, 4):
        return arr.reshape(-1, arr.shape[-3], arr.shape[-2], arr.shape[-1]), False
    if arr.shape[-3] in (1, 3, 4):
        moved = np.moveaxis(arr, -3, -1)
        return moved.reshape(-1, moved.shape[-3], moved.shape[-2], moved.shape[-1]), True
    return arr.reshape(-1, arr.shape[-3], arr.shape[-2], arr.shape[-1]), False


def _restore_layout(hwc: np.ndarray, orig_shape: tuple[int, ...], channels_first: bool) -> np.ndarray:
    if not channels_first:
        return hwc.reshape(orig_shape)
    h, w, c = hwc.shape[-3:]
    reshaped = hwc.reshape(*orig_shape[:-3], h, w, c)
    return np.moveaxis(reshaped, -1, -3)


def _gaussian_blur_hwc(imgs: np.ndarray, sigma: float) -> np.ndarray:
    """Vectorized separable Gaussian blur over H, W for (B, H, W, C) float32 images."""
    if sigma <= 0:
        return imgs
    radius = max(1, int(np.ceil(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (xs / sigma) ** 2)
    kernel /= kernel.sum()
    # Horizontal pass
    padded = np.pad(imgs, ((0, 0), (0, 0), (radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(imgs)
    w = imgs.shape[2]
    for k, weight in enumerate(kernel):
        out += weight * padded[:, :, k:k + w, :]
    # Vertical pass
    padded = np.pad(out, ((0, 0), (radius, radius), (0, 0), (0, 0)), mode="edge")
    out2 = np.zeros_like(imgs)
    h = imgs.shape[1]
    for k, weight in enumerate(kernel):
        out2 += weight * padded[:, k:k + h, :, :]
    return out2


def _shift_hwc(imgs: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Per-env integer pixel translation (dx, dy) with edge-replicate padding on (B, H, W, C)."""
    b, h, w, _ = imgs.shape
    out = np.empty_like(imgs)
    ys = np.arange(h)
    xs = np.arange(w)
    for i in range(b):
        sy = np.clip(ys - int(dy[i]), 0, h - 1)
        sx = np.clip(xs - int(dx[i]), 0, w - 1)
        out[i] = imgs[i][sy[:, None], sx[None, :]]
    return out


class PerturbedPolicy(_PolicyWrapper):
    """Changes the simulator, the camera or the actuator around the wrapped policy. The policy is told nothing."""

    def __init__(self, policy, envs, spec: str, seed: int, env_offset: int = 0):
        self.policy = policy
        self.envs = envs
        self.spec = spec
        self.terms = dict(parse_spec(spec))
        if len(self.terms) == 1:
            self.kind, self.value = next(iter(self.terms.items()))
        else:
            self.kind, self.value = "composed", 0.0
        self.rng_seed = int(seed)
        self.env_offset = int(env_offset)
        self.action = 0
        self.past_frames: list[np.ndarray] = []   # lag: latest k + 1 clean frames, oldest first
        self.last_frame: np.ndarray | None = None  # freeze: last delivered frame per env
        self.queue: list[np.ndarray] | None = None  # delay: actions sent but not yet executed
        self._ep_state: dict[str, object] = {}
        self._fixed_id: int | None = int(self.terms["fixed"]) if "fixed" in self.terms else None
        self._perturb_goal: bool = bool(self.terms.get("goal", 0.0))
        self._cached_goal: np.ndarray | None = None

    def rng(self, *extra, kind: str | None = None):
        k = kind or self.kind
        prefix = [self.rng_seed, STREAM[k]]
        if self.env_offset:
            prefix.append(self.env_offset)
        return np.random.default_rng(prefix + list(extra))

    def _fixed_rng(self, kind: str):
        """Hardware-instance RNG independent of episode/seed/env_offset (for fixed:<id>)."""
        return np.random.default_rng([9_001_007, int(self._fixed_id), STREAM[kind]])

    def _ensure_camera_state(self, n: int, h: int, w: int, c: int, scale: float) -> None:
        """Initialize per-episode (or fixed-rig) spatial/photometric parameters once per rollout."""
        if "shift" in self.terms and "shift_base" not in self._ep_state:
            px = self.terms["shift"]
            if self._fixed_id is not None:
                frng = self._fixed_rng("shift")
                angle = float(frng.uniform(0.0, 2.0 * np.pi))
                vec = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64) * (0.85 * px)
                self._ep_state["shift_base"] = np.broadcast_to(vec, (n, 2)).copy()
            else:
                ep_rng = self.rng(EPISODE_RNG_TAG, kind="shift")
                self._ep_state["shift_base"] = ep_rng.uniform(-px, px, size=(n, 2))

        if "occlude" in self.terms and self.terms["occlude"] > 0 and "occlude_box" not in self._ep_state:
            frac = self.terms["occlude"]
            ep_rng = self.rng(EPISODE_RNG_TAG, kind="occlude")
            aspect = ep_rng.uniform(0.6, 1.6, size=n)
            area = frac * h * w
            bh = np.clip(np.rint(np.sqrt(area / aspect)).astype(int), 1, h)
            bw = np.clip(np.rint(np.sqrt(area * aspect)).astype(int), 1, w)
            cy = ep_rng.uniform(0, max(1, h - 1), size=n)
            cx = ep_rng.uniform(0, max(1, w - 1), size=n)
            vy = ep_rng.uniform(-0.02 * h, 0.02 * h, size=n)
            vx = ep_rng.uniform(-0.02 * w, 0.02 * w, size=n)
            fill = ep_rng.uniform(0.25, 0.75, size=(n, c)).astype(np.float32) * scale
            self._ep_state["occlude_box"] = (bh, bw, cy, cx, vy, vx, fill)

        if "light" in self.terms and self.terms["light"] > 0 and "light_params" not in self._ep_state:
            delta = self.terms["light"]
            if self._fixed_id is not None:
                frng = self._fixed_rng("light")
                s1, s2, s3 = frng.choice([-1.0, 1.0], size=3)
                contrast = np.full((n, 1, 1, 1), 1.0 + s1 * 0.75 * delta, dtype=np.float32)
                brightness = np.full((n, 1, 1, 1), s2 * 0.375 * delta, dtype=np.float32)
                gamma = np.full((n, 1, 1, 1), float(np.exp(s3 * 0.75 * delta)), dtype=np.float32)
            else:
                ep_rng = self.rng(EPISODE_RNG_TAG, kind="light")
                contrast = (1.0 + ep_rng.uniform(-delta, delta, size=(n, 1, 1, 1))).astype(np.float32)
                brightness = ep_rng.uniform(-0.5 * delta, 0.5 * delta, size=(n, 1, 1, 1)).astype(np.float32)
                gamma = np.exp(ep_rng.uniform(-delta, delta, size=(n, 1, 1, 1))).astype(np.float32)
            self._ep_state["light_params"] = (contrast, brightness, gamma)

        if "color" in self.terms and self.terms["color"] > 0 and "color_gains" not in self._ep_state:
            sigma = self.terms["color"]
            if self._fixed_id is not None:
                frng = self._fixed_rng("color")
                signs = frng.choice([-1.0, 1.0], size=(1, 1, 1, c))
                if c >= 3 and np.all(signs == signs[..., :1]):   # ensure a true color tint, not neutral brightness
                    signs[..., -1] = -signs[..., -1]
                gains = (1.0 + signs * 0.8 * sigma).astype(np.float32)
                gains = np.broadcast_to(gains, (n, 1, 1, c)).copy()
            else:
                ep_rng = self.rng(EPISODE_RNG_TAG, kind="color")
                gains = (1.0 + ep_rng.uniform(-sigma, sigma, size=(n, 1, 1, c))).astype(np.float32)
            self._ep_state["color_gains"] = gains

    def _apply_spatial_photometric(self, arr: np.ndarray, n: int, scale: float, *,
                                   jitter: bool = True, occlude: bool = True) -> np.ndarray:
        """Apply shift, blur, optional occlude, light, and color transforms to an image batch."""
        orig_shape = arr.shape
        hwc, ch_first = _hwc_view(arr.astype(np.float32))
        b, h, w, c = hwc.shape
        frames_per_env = b // n
        self._ensure_camera_state(n, h, w, c, scale)

        if "shift" in self.terms:
            px = self.terms["shift"]
            base = self._ep_state["shift_base"]
            if jitter:
                jit_scale = 0.1 * px if self._fixed_id is not None else 0.25 * px
                jit = self.rng(self.action, kind="shift").normal(0.0, jit_scale, size=(n, 2))
                delta = np.rint(np.repeat(base + jit, frames_per_env, axis=0)).astype(np.int64)
            else:
                delta = np.rint(np.repeat(base, frames_per_env, axis=0)).astype(np.int64)
            hwc = _shift_hwc(hwc, delta[:, 0], delta[:, 1])

        if "blur" in self.terms:
            hwc = _gaussian_blur_hwc(hwc, self.terms["blur"])

        if occlude and "occlude" in self.terms and self.terms["occlude"] > 0:
            bh, bw, cy, cx, vy, vx, fill = self._ep_state["occlude_box"]
            hwc = hwc.copy()
            for i in range(n):
                y0 = int(np.clip(round(cy[i] + self.action * vy[i] - bh[i] / 2), 0, max(0, h - bh[i])))
                x0 = int(np.clip(round(cx[i] + self.action * vx[i] - bw[i] / 2), 0, max(0, w - bw[i])))
                hwc[i * frames_per_env:(i + 1) * frames_per_env, y0:y0 + bh[i], x0:x0 + bw[i], :] = fill[i]

        if "light" in self.terms and self.terms["light"] > 0:
            contrast, brightness, gamma = self._ep_state["light_params"]
            contrast = np.repeat(contrast, frames_per_env, axis=0)
            brightness = np.repeat(brightness, frames_per_env, axis=0)
            gamma = np.repeat(gamma, frames_per_env, axis=0)
            unit = np.clip(hwc / scale, 0.0, 1.0)
            unit = np.power(np.clip(unit, 1e-6, 1.0), gamma)
            unit = np.clip((unit - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
            hwc = unit * scale

        if "color" in self.terms and self.terms["color"] > 0:
            gains = np.repeat(self._ep_state["color_gains"], frames_per_env, axis=0)
            hwc = np.clip(hwc * gains, 0.0, scale)

        if np.issubdtype(arr.dtype, np.integer):
            hwc = np.rint(hwc)
        return _restore_layout(np.clip(hwc, 0.0, scale).astype(arr.dtype), orig_shape, ch_first)

    def _apply_physics(self) -> None:
        for i, env in enumerate(self.envs):
            raw = env.unwrapped
            if "nudge" in self.terms and self.action == NUDGE_ACTION:
                if not (hasattr(raw, "block") and hasattr(raw, "space")):
                    raise ValueError("nudge perturbation is only supported on PushT (pymunk)")
                nudge(raw, self.terms["nudge"], np.random.default_rng([self.rng_seed, self.env_offset + i]))
            if self.action != 0:
                continue
            if "friction" in self.terms:
                val = self.terms["friction"]
                if hasattr(raw, "block") and hasattr(raw, "agent"):
                    for shape in (*raw.block.shapes, *raw.agent.shapes):
                        shape.friction = val ** 0.5   # pymunk multiplies the two shapes' values
                else:
                    mj = _mujoco_model(env)
                    if mj is None:
                        raise ValueError(f"friction perturbation is not supported on {type(raw).__name__}")
                    mj.geom_friction[:] *= val
            if "damping" in self.terms:
                val = self.terms["damping"]
                if hasattr(raw, "space") and hasattr(raw.space, "damping"):
                    raw.space.damping = val
                else:
                    mj = _mujoco_model(env)
                    if mj is None:
                        raise ValueError(f"damping perturbation is not supported on {type(raw).__name__}")
                    mj.dof_damping[:] *= val
            if "mass" in self.terms:
                val = self.terms["mass"]
                mj = _mujoco_model(env)
                if mj is None:
                    raise ValueError(f"mass perturbation is only supported on MuJoCo envs, got {type(raw).__name__}")
                mj.body_mass[:] *= val

    def _apply_camera(self, info_dict: dict) -> dict:
        frames = np.asarray(info_dict["pixels"])
        out = frames.copy()
        n = frames.shape[0]
        scale = frame_scale(frames)

        # 1. Temporal camera effects: lag, then realistic dropped-frame freeze
        if "lag" in self.terms:
            k = int(self.terms["lag"])
            self.past_frames.append(out.copy())
            del self.past_frames[:-(k + 1)]
            out = self.past_frames[0].copy()

        if "freeze" in self.terms:
            p = self.terms["freeze"]
            if self.last_frame is None:
                self.last_frame = out.copy()
            else:
                draws = self.rng(self.action, kind="freeze")
                frozen = draws.random(n) < p
                out[frozen] = self.last_frame[frozen]
                self.last_frame[~frozen] = out[~frozen]

        # 2. Spatial / optical & photometric transforms (in float32 HWC view)
        need_hwc = any(k in self.terms for k in ("shift", "blur", "occlude", "light", "color"))
        if need_hwc:
            out = self._apply_spatial_photometric(out, n, scale, jitter=True, occlude=True)

        # 3. Sensor noise & hard frame drop
        if "pixels" in self.terms:
            sigma = self.terms["pixels"]
            draws = self.rng(self.action, kind="pixels")
            noisy = out.astype(np.float32) + draws.normal(0.0, sigma * scale / 255.0, out.shape)
            if np.issubdtype(frames.dtype, np.integer):
                noisy = np.rint(noisy)   # truncating would darken every frame by half a level on average
            out = np.clip(noisy, 0.0, scale).astype(frames.dtype)

        if "blank" in self.terms:
            draws = self.rng(self.action, kind="blank")
            out[draws.random(n) < self.terms["blank"]] = 0

        changed = dict(info_dict)   # the world's own infos (video, success check) keep the clean frames
        changed["pixels"] = out

        # 4. Optional goal-image camera transform (goal:1 — the perturbed camera shoots the goal photo too)
        if self._perturb_goal and "goal" in info_dict:
            if self._cached_goal is None:
                g_arr = np.asarray(info_dict["goal"])
                g_out = g_arr.copy()
                g_scale = frame_scale(g_arr)
                if any(k in self.terms for k in ("shift", "blur", "light", "color")):
                    g_out = self._apply_spatial_photometric(g_out, n, g_scale, jitter=False, occlude=False)
                if "pixels" in self.terms:
                    sigma = self.terms["pixels"]
                    g_draws = self.rng(EPISODE_RNG_TAG, kind="pixels")
                    noisy = g_out.astype(np.float32) + g_draws.normal(0.0, sigma * g_scale / 255.0, g_out.shape)
                    if np.issubdtype(g_arr.dtype, np.integer):
                        noisy = np.rint(noisy)
                    g_out = np.clip(noisy, 0.0, g_scale).astype(g_arr.dtype)
                self._cached_goal = g_out
            changed["goal"] = self._cached_goal
        return changed

    def _apply_actuation(self, action):
        if not any(k in self.terms for k in ACTUATION):
            return action
        arr = np.asarray(action)
        dtype = arr.dtype
        out = arr.astype(np.float32, copy=True)

        if "deadzone" in self.terms and self.terms["deadzone"] > 0:
            eps = self.terms["deadzone"]
            out = np.where(np.abs(out) < eps, 0.0, out)

        if "gain" in self.terms:
            out = out * float(self.terms["gain"])

        if "bias" in self.terms and self.terms["bias"] > 0:
            mag = self.terms["bias"]
            if "act_bias" not in self._ep_state:
                if out.ndim >= 2:
                    bshape = (out.shape[0],) + (1,) * (out.ndim - 2) + (out.shape[-1],)
                else:
                    bshape = out.shape
                if self._fixed_id is not None:
                    frng = self._fixed_rng("bias")
                    vec = (frng.choice([-1.0, 1.0], size=out.shape[-1]) * 0.7 * mag).astype(np.float32)
                    self._ep_state["act_bias"] = np.broadcast_to(vec, bshape).copy()
                else:
                    ep_rng = self.rng(EPISODE_RNG_TAG, kind="bias")
                    self._ep_state["act_bias"] = ep_rng.uniform(-mag, mag, size=bshape).astype(np.float32)
            out = out + self._ep_state["act_bias"]

        if "act_noise" in self.terms and self.terms["act_noise"] > 0:
            draws = self.rng(self.action, kind="act_noise")
            out = out + draws.normal(0.0, self.terms["act_noise"], size=out.shape).astype(np.float32)

        out = out.astype(dtype, copy=False)

        if "delay" in self.terms:
            steps = int(self.terms["delay"])
            if steps > 0:
                if self.queue is None:
                    self.queue = [np.zeros_like(out) for _ in range(steps)]
                self.queue.append(out.copy())
                out = self.queue.pop(0)
        return out

    def get_action(self, info_dict, **kwargs):
        if any(k in self.terms for k in PHYSICS):
            self._apply_physics()
        if any(k in self.terms for k in CAMERA):
            info_dict = self._apply_camera(info_dict)
        self.action += 1
        action = self.policy.get_action(info_dict, **kwargs)
        return self._apply_actuation(action)


class RecordingPolicy(PerturbedPolicy):
    """Demo collection under a perturbation (tools/perturb_adapt.py collect): a policy plays the teleoperator.

    The wrapped policy (the teleoperator) sees the clean camera; the perturbed camera view is only recorded, as the perturbed
    camera would log it. Physics and actuation perturbations act on the world exactly as in PerturbedPolicy, so the
    teleoperator works through the shifted controls with clean eyes. Per env and environment action, until the env's
    episode ends, it keeps the perturbed frame, the commanded action (what the operator sent, what gets logged) and the
    executed action (after gain, noise and delay). The camera and actuation random streams are PerturbedPolicy's.
    """

    def __init__(self, policy, envs, spec: str, seed: int, world, env_offset: int = 0):
        super().__init__(policy, envs, spec, seed, env_offset)
        self.world = world
        n = len(envs)
        self.done = np.zeros(n, dtype=bool)
        self.rec = [dict(pixels=[], commanded=[], executed=[], state=[], proprio=[]) for _ in range(n)]

    def get_action(self, info_dict, **kwargs):
        # the world's flags describe the last environment action; an episode, once over, stays over
        for flags in (self.world.terminateds, self.world.truncateds):
            if flags is not None:
                self.done |= np.asarray(flags, dtype=bool)
        if any(k in self.terms for k in PHYSICS):
            self._apply_physics()
        seen = self._apply_camera(info_dict)["pixels"] if any(k in self.terms for k in CAMERA) else info_dict["pixels"]
        self.action += 1
        commanded = self.policy.get_action(info_dict, **kwargs)   # clean eyes
        executed = self._apply_actuation(commanded)
        seen, cmd, exe = np.asarray(seen), np.asarray(commanded), np.asarray(executed)
        for i in np.flatnonzero(~self.done):
            r = self.rec[i]
            r["pixels"].append(seen[i][-1] if seen[i].ndim == 4 else seen[i])
            r["commanded"].append(cmd[i].reshape(-1).astype(np.float32))
            r["executed"].append(exe[i].reshape(-1).astype(np.float32))
            for key in ("state", "proprio"):
                if key in info_dict:
                    v = np.asarray(info_dict[key][i])
                    r[key].append((v[-1] if v.ndim > 1 else v).astype(np.float32))
        return executed

    def save(self, path, successes, episodes, starts, keep: int, min_len: int, action: str = "commanded") -> dict:
        """Write the first `keep` successful episodes at least `min_len` actions long to an HDF5 file in the training
        data's layout (pixels, action, ep_len, ep_offset, episode_idx, step_idx; state and proprio when the world
        gives them). `action` picks the column training reads; the other is kept as action_<other>."""
        import h5py
        other = "executed" if action == "commanded" else "commanded"
        chosen, skipped_short = [], 0
        for i, ok in enumerate(np.asarray(successes, dtype=bool)):
            if not ok:
                continue
            if len(self.rec[i]["pixels"]) < min_len:
                skipped_short += 1
                continue
            chosen.append(i)
            if len(chosen) == keep:
                break
        lengths = np.array([len(self.rec[i]["pixels"]) for i in chosen], dtype=np.int32)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64) if len(chosen) else np.zeros(0, np.int64)
        stack = lambda key: np.concatenate([np.stack(self.rec[i][key]) for i in chosen]) if chosen else None
        with h5py.File(path, "w") as h:
            if chosen:
                h["pixels"] = stack("pixels").astype(np.uint8)
                h["action"] = stack(action)
                h[f"action_{other}"] = stack(other)
                for key in ("state", "proprio"):
                    if all(self.rec[i][key] for i in chosen):
                        h[key] = stack(key)
                h["episode_idx"] = np.concatenate([np.full(n, k, np.int64) for k, n in enumerate(lengths)])
                h["step_idx"] = np.concatenate([np.arange(n, dtype=np.int64) for n in lengths])
            h["ep_len"], h["ep_offset"] = lengths, offsets
            h.attrs.update(spec=self.spec, seed=self.rng_seed, action_column=action,
                           source_episodes=np.asarray(episodes)[chosen].astype(np.int64),
                           source_starts=np.asarray(starts)[chosen].astype(np.int64))
        n_ok = int(np.asarray(successes, dtype=bool).sum())
        return dict(saved=len(chosen), successes=n_ok, attempted=len(successes), skipped_short=skipped_short,
                    lengths=lengths.tolist(), source_episodes=np.asarray(episodes)[chosen].tolist())
