"""
Flow Matching ODE samplers (Euler and Heun) with unified per-sample dynamic subset-batching
for caching policies. Keeps ODE integration state in float32 while running the DiT backbone
in native bfloat16/float16 for speed and accuracy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .policies import CachingPolicy


@dataclass
class SampleResult:
    latents: torch.Tensor            # (B, 4, 32, 32) float32 on CPU
    nfe_per_sample: torch.Tensor     # (B,) int64 on CPU (2 per CFG forward, 1 if cfg==1)
    evals_per_sample: torch.Tensor   # (B,) int64 on CPU (number of velocity evaluations)
    skip_map: torch.Tensor           # (B, total_evals) bool on CPU (True = refreshed, False = cached)
    elapsed_sec: float               # CUDA-synchronized ODE sampling wall-clock seconds


def build_time_grid(num_steps: int, schedule: str = "uniform", shift: float = 1.0) -> torch.Tensor:
    """
    Build monotonically increasing continuous time grid t_0=0 < t_1 < ... < t_N=1.
    Supports:
      - 'uniform': evenly spaced grid (standard SiT)
      - 'shifted': SD3/Flow-style shifted grid t' = t / (shift - (shift - 1)*t)
                   (shift > 1 concentrates more steps near noise t=0; shift < 1 near data t=1)
      - 'cosine': cosine-spaced grid concentrating steps at both boundaries
    """
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    if schedule == "uniform" or (schedule == "shifted" and abs(shift - 1.0) < 1e-6):
        return u
    if schedule == "shifted":
        return u / (shift - (shift - 1.0) * u)
    if schedule == "cosine":
        return 0.5 * (1.0 - torch.cos(torch.pi * u))
    raise ValueError(f"Unknown schedule: {schedule}")


@torch.no_grad()
def _eval_velocity_with_policy(
    model,
    policy: CachingPolicy,
    eval_idx: int,
    x: torch.Tensor,
    t: float,
    dt_step: float,
    y: torch.Tensor,
    cfg_scale: float,
    model_dtype: torch.dtype,
    nfe_per_sample: torch.Tensor,
    evals_per_sample: torch.Tensor,
    skip_map: torch.Tensor,
) -> torch.Tensor:
    """Evaluate velocity field using subset-batching for per-sample dynamic caching."""
    refresh_mask, error_ratio = policy.decide_refresh(eval_idx, x, t, dt_step)
    skip_map[:, eval_idx] = refresh_mask

    v = torch.empty_like(x, dtype=torch.float32)

    if refresh_mask.any():
        x_act = x[refresh_mask].to(dtype=model_dtype)
        y_act = y[refresh_mask]
        t_act = torch.full((x_act.shape[0],), float(t), device=x.device, dtype=model_dtype)
        v_act = model.velocity_cfg(x_act, t_act, y_act, cfg_scale=cfg_scale).float()
        v[refresh_mask] = v_act
        policy.update_cache(refresh_mask, x[refresh_mask], v_act, t)

        nfe_cost = 2 if cfg_scale != 1.0 else 1
        nfe_per_sample[refresh_mask] += nfe_cost
        evals_per_sample[refresh_mask] += 1
    else:
        policy.update_cache(refresh_mask, x[:0], x[:0], t)

    skip_mask = ~refresh_mask
    if skip_mask.any():
        v[skip_mask] = policy.predict_cached(skip_mask, t, error_ratio=error_ratio)

    return v


@torch.no_grad()
def sample_ode(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    policy: CachingPolicy,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    solver: str = "euler",
    schedule: str = "uniform",
    shift: float = 1.0,
    device: str | torch.device = "cuda",
) -> SampleResult:
    """
    Run Flow Matching ODE sampling from t=0 (noise z) to t=1 (data latent x_1).

    Args:
        model: SiT model with `.velocity_cfg(x, t, y, cfg_scale)`.
        z: initial Gaussian latent tensor of shape (B, 4, 32, 32).
        y: ImageNet class label tensor of shape (B,).
        policy: CachingPolicy instance.
        num_steps: number of ODE integration steps.
        cfg_scale: Classifier-Free Guidance scale (e.g., 4.0 or 1.5).
        solver: 'euler' (1 eval/step) or 'heun' (2 evals/step except final step).
        schedule: 'uniform', 'shifted', or 'cosine'.
        shift: shift parameter when schedule == 'shifted'.
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    bsz = z.shape[0]

    t_nodes = build_time_grid(num_steps, schedule=schedule, shift=shift)
    solver = solver.lower()
    if solver == "euler":
        total_evals = num_steps
    elif solver == "heun":
        total_evals = 2 * num_steps - 1
    else:
        raise ValueError(f"Unsupported ODE solver: {solver}")

    x = z.to(device=device, dtype=torch.float32).clone()
    y = y.to(device=device, dtype=torch.long)

    policy.reset(batch_size=bsz, total_evals=total_evals, device=device)
    nfe_per_sample = torch.zeros(bsz, dtype=torch.long, device=device)
    evals_per_sample = torch.zeros(bsz, dtype=torch.long, device=device)
    skip_map = torch.zeros((bsz, total_evals), dtype=torch.bool, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    eval_idx = 0
    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        t_next = float(t_nodes[k + 1].item())
        h = t_next - t_cur

        v1 = _eval_velocity_with_policy(
            model=model,
            policy=policy,
            eval_idx=eval_idx,
            x=x,
            t=t_cur,
            dt_step=h,
            y=y,
            cfg_scale=cfg_scale,
            model_dtype=model_dtype,
            nfe_per_sample=nfe_per_sample,
            evals_per_sample=evals_per_sample,
            skip_map=skip_map,
        )
        eval_idx += 1

        if solver == "euler" or k == num_steps - 1:
            x = x + h * v1
        else:
            # 2nd-order Heun predictor-corrector step
            x_pred = x + h * v1
            v2 = _eval_velocity_with_policy(
                model=model,
                policy=policy,
                eval_idx=eval_idx,
                x=x_pred,
                t=t_next,
                dt_step=0.5 * h,
                y=y,
                cfg_scale=cfg_scale,
                model_dtype=model_dtype,
                nfe_per_sample=nfe_per_sample,
                evals_per_sample=evals_per_sample,
                skip_map=skip_map,
            )
            eval_idx += 1
            x = x + 0.5 * h * (v1 + v2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t_start

    return SampleResult(
        latents=x.cpu(),
        nfe_per_sample=nfe_per_sample.cpu(),
        evals_per_sample=evals_per_sample.cpu(),
        skip_map=skip_map.cpu(),
        elapsed_sec=elapsed,
    )
