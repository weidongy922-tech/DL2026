"""
Faithful implementations of 6 top-venue (2025-2026) training-free Flow/DiT caching
baselines on SiT-XL/2, verified line-by-line against official author repositories:
  1. TeaCache (CVPR 2025 Highlight; ali-vilab/TeaCache):
       - Block-0 adaLN modulated-input relative L1 proxy + degree-4 polynomial rescaling
         fitted against transformer-trunk residual relative L1 (cond & uncond streams).
  2. MagCache (NeurIPS 2025; Zehong-Ma/MagCache/MagCache4Wan2.1):
       - Transformer-trunk residual caching, 1-sample offline magnitude-ratio calibration
         (separate cond & uncond ratios) with nearest-neighbor interpolation for transfer.
  3. TaylorSeer (ICCV 2025; Shenyi-Z/Cache4Diffusion):
       - 28-layer block-level attn/mlp integer-step finite-difference Taylor forecasting.
  4. DiCache (ICLR 2026; Bujiazi/DiCache/WAN2.1 & FLUX):
       - Zero offline calibration; Block-0 Online Probe Profiling (resume-from-probe on
         refresh, +1/28 NFE on skip) + Dynamic Cache Trajectory Alignment (DCTA).
  5. HiCache (ICLR 2026; fenglang918/HiCache):
       - 28-layer block-level scaled-Hermite polynomial forecasting upgrade over TaylorSeer.
  6. Official SenCache (CVPR 2026 Oral; vita-epfl/SenCache/Wan2.1):
       - Transformer-trunk residual caching, offline finite-difference Jacobian sensitivity
         calibration (solver-step dx and dt), unnormalized sensitivity score + max skip cap K.

All methods share a unified fair protocol (20% warmup W=10 on 50-step trajectories,
final-step cooldown C=1, identical float32 ODE integration and bfloat16 backbone).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .samplers import build_time_grid


@dataclass
class SotaSampleResult:
    latents: torch.Tensor             # (B, 4, 32, 32) float32 on CPU
    nfe_per_sample: torch.Tensor      # (B,) float32 full-pass NFE (2 per CFG step)
    eff_nfe_per_sample: torch.Tensor  # (B,) float32 FLOPs-adjusted NFE (+1/28 per skipped Block-0 probe stream)
    evals_per_sample: torch.Tensor    # (B,) int64 full velocity evaluations
    checks_per_sample: torch.Tensor   # (B,) int64 Block-0 online probe passes (DiCache only)
    skip_map: torch.Tensor            # (B, total_evals) bool on CPU (True = full refresh)
    elapsed_sec: float                # CUDA-synchronized ODE wall-clock seconds
    cache_bytes_per_sample: int       # Exact extra GPU cache tensor bytes per sample


# =============================================================================
# 1. Official Calibration Helpers (MagCache 1-sample, SenCache 16-sample)
# =============================================================================

def nearest_interp(src_array: np.ndarray, target_length: int) -> np.ndarray:
    """Exact nearest-neighbor interpolation from Zehong-Ma/MagCache."""
    src_array = np.asarray(src_array, dtype=np.float64)
    src_length = len(src_array)
    if target_length == 1:
        return np.array([src_array[-1]], dtype=np.float64)
    scale = (src_length - 1) / (target_length - 1)
    mapped_indices = np.round(np.arange(target_length) * scale).astype(int)
    return src_array[mapped_indices]


@torch.no_grad()
def calibrate_teacache(
    model,
    num_samples: int = 16,
    batch_size: int = 8,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    poly_deg: int = 4,
    seed: int = 12345,
    device: str | torch.device = "cuda",
) -> dict:
    """
    Exact TeaCache polynomial calibration (CVPR 2025 Highlight; ali-vilab/TeaCache,
    confirmed by first author LiewFeng in Issue #18/#20):
      - Collects pairs (x_k, y_k) across clean Euler-50 trajectories:
          x_k = rel_L1(modulated_inp_k, modulated_inp_{k-1})
          y_k = rel_L1(trunk_residual_k, trunk_residual_{k-1})
      - Fits degree-4 polynomials via np.polyfit(x, y, deg=4) separately for conditional
        and unconditional CFG streams (matching TeaCache4Wan2.1 / TeaCache4FLUX).
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    gen = torch.Generator(device="cpu").manual_seed(seed)
    all_classes = torch.linspace(0, 999, steps=num_samples).long()
    all_z = torch.randn((num_samples, 4, 32, 32), generator=gen, dtype=torch.float32)

    t_nodes = build_time_grid(num_steps, schedule="uniform")
    num_patches = model.x_embedder.num_patches
    hidden_dim = model.pos_embed.shape[-1]

    xs_c, ys_c, xs_u, ys_u = [], [], [], []
    use_cfg = (cfg_scale != 1.0)

    for s in range(0, num_samples, batch_size):
        e = min(s + batch_size, num_samples)
        bsz = e - s
        x = all_z[s:e].to(device=device, dtype=torch.float32)
        y = all_classes[s:e].to(device=device)

        cached_c = torch.zeros((bsz, num_patches, hidden_dim), device=device, dtype=model_dtype)
        cached_u = torch.zeros_like(cached_c) if use_cfg else None
        refresh_all = torch.ones(bsz, dtype=torch.bool, device=device)

        prev_mod_c, prev_mod_u = None, None
        prev_res_c, prev_res_u = None, None

        for k in range(num_steps):
            t_cur = float(t_nodes[k].item())
            h = float((t_nodes[k + 1] - t_nodes[k]).item())
            t_vec = torch.full((bsz,), t_cur, device=device, dtype=model_dtype)

            mod_c, mod_u = model.compute_block0_modulated_input(
                x.to(model_dtype), t_vec, y, cfg_scale
            )
            v, cur_res_c, cur_res_u = model.velocity_cfg_trunk_cache(
                x.to(model_dtype), t_vec, y, cfg_scale, refresh_all, cached_c, cached_u
            )

            mc = mod_c.float().clone()
            rc = cur_res_c.float().clone()
            if prev_mod_c is not None:
                dx_c = (mc - prev_mod_c).abs().flatten(1).mean(dim=1) / prev_mod_c.abs().flatten(1).mean(dim=1).clamp_min(1e-8)
                dy_c = (rc - prev_res_c).abs().flatten(1).mean(dim=1) / prev_res_c.abs().flatten(1).mean(dim=1).clamp_min(1e-8)
                xs_c.extend(dx_c.cpu().tolist())
                ys_c.extend(dy_c.cpu().tolist())
            prev_mod_c, prev_res_c = mc, rc

            if use_cfg and mod_u is not None and cur_res_u is not None:
                mu = mod_u.float().clone()
                ru = cur_res_u.float().clone()
                if prev_mod_u is not None:
                    dx_u = (mu - prev_mod_u).abs().flatten(1).mean(dim=1) / prev_mod_u.abs().flatten(1).mean(dim=1).clamp_min(1e-8)
                    dy_u = (ru - prev_res_u).abs().flatten(1).mean(dim=1) / prev_res_u.abs().flatten(1).mean(dim=1).clamp_min(1e-8)
                    xs_u.extend(dx_u.cpu().tolist())
                    ys_u.extend(dy_u.cpu().tolist())
                prev_mod_u, prev_res_u = mu, ru

            x = x + h * v.float()

    xc_arr = np.asarray(xs_c, dtype=np.float64)
    yc_arr = np.asarray(ys_c, dtype=np.float64)
    coeffs_c = np.polyfit(xc_arr, yc_arr, poly_deg)
    pred_c = np.polyval(coeffs_c, xc_arr)
    r2_c = float(1.0 - np.sum((yc_arr - pred_c) ** 2) / max(np.sum((yc_arr - yc_arr.mean()) ** 2), 1e-12))

    if use_cfg and len(xs_u) > 0:
        xu_arr = np.asarray(xs_u, dtype=np.float64)
        yu_arr = np.asarray(ys_u, dtype=np.float64)
        coeffs_u = np.polyfit(xu_arr, yu_arr, poly_deg)
        pred_u = np.polyval(coeffs_u, xu_arr)
        r2_u = float(1.0 - np.sum((yu_arr - pred_u) ** 2) / max(np.sum((yu_arr - yu_arr.mean()) ** 2), 1e-12))
    else:
        coeffs_u = coeffs_c.copy()
        r2_u = r2_c

    cal_nfe = num_samples * num_steps * (2 if use_cfg else 1)
    print(f"[TeaCache Calib] N={num_samples} ({cal_nfe} NFE) | R^2_cond={r2_c:.4f}, R^2_uncond={r2_u:.4f}")
    return {
        "coeffs_cond": coeffs_c,
        "coeffs_uncond": coeffs_u,
        "r2_cond": r2_c,
        "r2_uncond": r2_u,
        "num_samples": num_samples,
        "num_steps": num_steps,
        "cfg_scale": cfg_scale,
        "poly_deg": poly_deg,
        "cal_nfe": cal_nfe,
    }


@torch.no_grad()
def calibrate_magcache(
    model,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    seed: int = 12345,
    class_id: int = 207,
    device: str | torch.device = "cuda",
) -> dict:
    """
    Exact 1-sample MagCache magnitude-ratio calibration (NeurIPS 2025;
    Zehong-Ma/MagCache/MagCache4Wan2.1/magcache_generate.py).
    Records gamma[k] = mean_tokens(||res_k||_2 / ||res_{k-1}||_2) separately for both
    conditional and unconditional transformer-trunk residuals along 1 full Euler-50
    trajectory (100 NFE total).
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((1, 4, 32, 32), generator=gen, dtype=torch.float32).to(device)
    y = torch.tensor([class_id], dtype=torch.long, device=device)

    t_nodes = build_time_grid(num_steps, schedule="uniform")
    num_patches = model.x_embedder.num_patches
    hidden_dim = model.pos_embed.shape[-1]
    use_cfg = (cfg_scale != 1.0)

    cached_c = torch.zeros((1, num_patches, hidden_dim), device=device, dtype=model_dtype)
    cached_u = torch.zeros_like(cached_c) if use_cfg else None
    refresh_all = torch.ones(1, dtype=torch.bool, device=device)

    mag_ratios_c = [1.0]
    mag_ratios_u = [1.0]
    prev_res_c = None
    prev_res_u = None

    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        h = float((t_nodes[k + 1] - t_nodes[k]).item())
        t_vec = torch.full((1,), t_cur, device=device, dtype=model_dtype)

        v, cur_res_c, cur_res_u = model.velocity_cfg_trunk_cache(
            x.to(model_dtype), t_vec, y, cfg_scale, refresh_all, cached_c, cached_u
        )
        rc_f = cur_res_c.float().clone()
        if prev_res_c is not None:
            ratio_c = (rc_f.norm(dim=-1) / prev_res_c.norm(dim=-1).clamp_min(1e-8)).mean().item()
            mag_ratios_c.append(float(ratio_c))
        prev_res_c = rc_f

        if use_cfg and cur_res_u is not None:
            ru_f = cur_res_u.float().clone()
            if prev_res_u is not None:
                ratio_u = (ru_f.norm(dim=-1) / prev_res_u.norm(dim=-1).clamp_min(1e-8)).mean().item()
                mag_ratios_u.append(float(ratio_u))
            prev_res_u = ru_f

        x = x + h * v.float()

    arr_c = np.asarray(mag_ratios_c, dtype=np.float64)
    arr_u = np.asarray(mag_ratios_u, dtype=np.float64) if use_cfg else arr_c.copy()
    return {
        "mag_ratios": arr_c,
        "mag_ratios_cond": arr_c,
        "mag_ratios_uncond": arr_u,
        "num_steps": num_steps,
        "cfg_scale": cfg_scale,
        "cal_nfe": num_steps * (2 if use_cfg else 1),
    }


@torch.no_grad()
def calibrate_sencache_official(
    model,
    num_samples: int = 16,
    batch_size: int = 8,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    seed: int = 12345,
    device: str | torch.device = "cuda",
) -> dict:
    """
    Exact official SenCache Jacobian sensitivity calibration matching
    vita-epfl/SenCache/Wan2.1/sencache_cal.py:
      - J_x_norm(t_k) = E[ ||f_cond(x_{k+1}, t_k) - f_cond(x_k, t_k)||_2 / ||x_{k+1} - x_k||_2 ]
      - J_t_norm(t_k) = E[ ||f_cond(x_k, t_{k+1}) - f_cond(x_k, t_k)||_2 / |t_{k+1} - t_k| ]
    Evaluated along clean CFG Euler trajectories (using conditional pass for sensitivity
    exactly as in sencache_cal.py).
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    gen = torch.Generator(device="cpu").manual_seed(seed)
    all_classes = torch.linspace(0, 999, steps=num_samples).long()
    all_z = torch.randn((num_samples, 4, 32, 32), generator=gen, dtype=torch.float32)

    t_nodes = build_time_grid(num_steps, schedule="uniform")
    t_grid = t_nodes[:-1].numpy()

    sum_jx = np.zeros(num_steps, dtype=np.float64)
    sum_jt = np.zeros(num_steps, dtype=np.float64)

    for s in range(0, num_samples, batch_size):
        e = min(s + batch_size, num_samples)
        bsz = e - s
        x = all_z[s:e].to(device=device, dtype=torch.float32)
        y = all_classes[s:e].to(device=device)

        for k in range(num_steps):
            t_cur = float(t_nodes[k].item())
            t_next = float(t_nodes[k + 1].item())
            h = t_next - t_cur

            t_vec = torch.full((bsz,), t_cur, device=device, dtype=model_dtype)
            # Get CFG velocity to advance trajectory + conditional velocity for Jacobian calibration
            y_null = torch.full_like(y, model.num_classes)
            out_both = model.forward(
                torch.cat([x, x], dim=0).to(model_dtype),
                torch.cat([t_vec, t_vec], dim=0),
                torch.cat([y, y_null], dim=0),
            ).float()
            v_cond, v_uncond = out_both.chunk(2, dim=0)
            v_cfg = model._apply_cfg(v_cond, v_uncond, cfg_scale)

            # Next solver state x_{k+1}
            x_next = x + h * v_cfg
            dx_norm = (x_next - x).flatten(1).norm(dim=1).clamp_min(1e-8)

            # Solver-step state sensitivity J_x (holding t fixed at t_cur)
            v_cond_px = model.forward(x_next.to(model_dtype), t_vec, y).float()
            jx_b = (v_cond_px - v_cond).flatten(1).norm(dim=1) / dx_norm

            # Time sensitivity J_t (holding x fixed at x_cur, moving t to t_next)
            t_shift = t_next if t_next <= 1.0 else (t_cur - h)
            t_next_vec = torch.full((bsz,), t_shift, device=device, dtype=model_dtype)
            v_cond_pt = model.forward(x.to(model_dtype), t_next_vec, y).float()
            jt_b = (v_cond_pt - v_cond).flatten(1).norm(dim=1) / max(abs(t_shift - t_cur), 1e-8)

            sum_jx[k] += float(jx_b.sum().item())
            sum_jt[k] += float(jt_b.sum().item())

            x = x_next

    # Calibration NFE: 1 CFG trajectory (2 NFE) + 2 conditional perturbations (2 NFE) per step
    cal_nfe = num_samples * num_steps * 4
    return {
        "t_grid": t_grid,
        "J_x_norm": sum_jx / num_samples,
        "J_t_norm": sum_jt / num_samples,
        "num_samples": num_samples,
        "num_steps": num_steps,
        "cfg_scale": cfg_scale,
        "cal_nfe": cal_nfe,
    }


# =============================================================================
# 2. TeaCache (CVPR 2025 Highlight, Block-0 Modulated Input + Poly Rescaling)
# =============================================================================

@torch.no_grad()
def sample_teacache(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    tea_cal: dict,
    thresh: float = 0.25,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    solver: str = "euler",
    warmup_steps: int = 10,
    cooldown_steps: int = 1,
    device: str | torch.device = "cuda",
) -> SotaSampleResult:
    """
    Exact per-sample, per-stream TeaCache (CVPR 2025 Highlight; ali-vilab/TeaCache):
      - Computes Block-0 adaLN modulated input `mod_inp`.
      - Tracks cond & uncond streams separately via fitted degree-4 polynomial rescaling.
      - Reuses transformer-trunk residual `h_out - h_in` on skipped streams.
      - Transfers zero-recalibration to Heun-25 using the Euler-50 fitted polynomial.
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    B = z.shape[0]
    t_nodes = build_time_grid(num_steps, schedule="uniform")
    solver = solver.lower()
    total_evals = num_steps if solver == "euler" else (2 * num_steps - 1)

    x = z.to(device=device, dtype=torch.float32).clone()
    y = y.to(device=device, dtype=torch.long)

    state: dict = {}
    nfe_per = torch.zeros(B, dtype=torch.float32, device=device)
    evals_per = torch.zeros(B, dtype=torch.long, device=device)
    checks_per = torch.zeros(B, dtype=torch.long, device=device)
    skip_map = torch.zeros((B, total_evals), dtype=torch.bool, device=device)

    coeffs_c = np.asarray(tea_cal["coeffs_cond"], dtype=np.float64)
    coeffs_u = np.asarray(tea_cal["coeffs_uncond"], dtype=np.float64)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    def _eval_step(eval_idx: int, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        in_skip = (warmup_steps <= eval_idx < (total_evals - cooldown_steps))
        t_vec = torch.full((B,), t_val, device=device, dtype=model_dtype)
        v_cfg, step_nfe = model.velocity_cfg_teacache(
            x_cur.to(model_dtype),
            t_vec,
            y,
            cfg_scale=cfg_scale,
            in_skip_zone=in_skip,
            rel_l1_thresh=float(thresh),
            coeffs_cond=coeffs_c,
            coeffs_uncond=coeffs_u,
            state=state,
        )
        nfe_per.add_(step_nfe)
        evals_per.add_((step_nfe > 0.5).long())
        skip_map[:, eval_idx] = (step_nfe > 0.5)
        return v_cfg

    eval_idx = 0
    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        t_next = float(t_nodes[k + 1].item())
        h = t_next - t_cur
        v1 = _eval_step(eval_idx, x, t_cur)
        eval_idx += 1
        if solver == "euler" or k == num_steps - 1:
            x = x + h * v1
        else:
            x_pred = x + h * v1
            v2 = _eval_step(eval_idx, x_pred, t_next)
            eval_idx += 1
            x = x + 0.5 * h * (v1 + v2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    cache_bytes_per_sample = (
        state["prev_mod"].element_size() * state["prev_mod"].numel()
        + state["prev_res"].element_size() * state["prev_res"].numel()
    ) // B

    return SotaSampleResult(
        latents=x.cpu(),
        nfe_per_sample=nfe_per.cpu(),
        eff_nfe_per_sample=nfe_per.cpu(),
        evals_per_sample=evals_per.cpu(),
        checks_per_sample=checks_per.cpu(),
        skip_map=skip_map.cpu(),
        elapsed_sec=elapsed,
        cache_bytes_per_sample=cache_bytes_per_sample,
    )


# =============================================================================
# 3. DiCache (ICLR 2026, Block-0 Online Probe + Dynamic Cache Trajectory Alignment)
# =============================================================================

@torch.no_grad()
def sample_dicache(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    thresh: float = 0.20,
    probe_depth: int = 1,
    gamma_max: float = 1.5,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    solver: str = "euler",
    warmup_steps: int = 10,
    cooldown_steps: int = 1,
    device: str | torch.device = "cuda",
) -> SotaSampleResult:
    """
    Exact per-sample, per-stream DiCache (ICLR 2026; Bujiazi/DiCache/WAN2.1 & FLUX):
      - Zero offline calibration.
      - Runs blocks[0:probe_depth] (default probe_depth=1) as Online Probe in skip zone.
      - Accumulates delta_y = rel_L1(probe_h, prev_probe_h) per stream.
      - Resumes from probe state through blocks[probe_depth:] on refresh (zero wasted compute).
      - Uses Dynamic Cache Trajectory Alignment (DCTA) with gamma in [1.0, gamma_max] on skip.
      - Tracks both full-pass NFE and FLOPs-adjusted effective NFE (+probe_depth/28 per skipped stream).
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    B = z.shape[0]
    t_nodes = build_time_grid(num_steps, schedule="uniform")
    solver = solver.lower()
    total_evals = num_steps if solver == "euler" else (2 * num_steps - 1)

    x = z.to(device=device, dtype=torch.float32).clone()
    y = y.to(device=device, dtype=torch.long)

    state: dict = {}
    nfe_per = torch.zeros(B, dtype=torch.float32, device=device)
    eff_nfe_per = torch.zeros(B, dtype=torch.float32, device=device)
    evals_per = torch.zeros(B, dtype=torch.long, device=device)
    checks_per = torch.zeros(B, dtype=torch.long, device=device)
    skip_map = torch.zeros((B, total_evals), dtype=torch.bool, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    def _eval_step(eval_idx: int, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        in_skip = (warmup_steps <= eval_idx < (total_evals - cooldown_steps))
        t_vec = torch.full((B,), t_val, device=device, dtype=model_dtype)
        v_cfg, full_nfe_b, eff_nfe_b = model.velocity_cfg_dicache(
            x_cur.to(model_dtype),
            t_vec,
            y,
            cfg_scale=cfg_scale,
            in_skip_zone=in_skip,
            rel_l1_thresh=float(thresh),
            probe_depth=probe_depth,
            gamma_max=gamma_max,
            state=state,
        )
        nfe_per.add_(full_nfe_b)
        eff_nfe_per.add_(eff_nfe_b)
        evals_per.add_((full_nfe_b > 0.5).long())
        if in_skip:
            # Count how many streams used probe-only skip (eff_nfe > full_nfe)
            checks_per.add_(((eff_nfe_b - full_nfe_b) > 1e-4).long())
        skip_map[:, eval_idx] = (full_nfe_b > 0.5)
        return v_cfg

    eval_idx = 0
    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        t_next = float(t_nodes[k + 1].item())
        h = t_next - t_cur
        v1 = _eval_step(eval_idx, x, t_cur)
        eval_idx += 1
        if solver == "euler" or k == num_steps - 1:
            x = x + h * v1
        else:
            x_pred = x + h * v1
            v2 = _eval_step(eval_idx, x_pred, t_next)
            eval_idx += 1
            x = x + 0.5 * h * (v1 + v2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    cache_bytes_per_sample = sum(
        state[k].element_size() * state[k].numel()
        for k in ("prev_probe", "res_prev", "res_cur", "probe_res_prev", "probe_res_cur")
    ) // B

    return SotaSampleResult(
        latents=x.cpu(),
        nfe_per_sample=nfe_per.cpu(),
        eff_nfe_per_sample=eff_nfe_per.cpu(),
        evals_per_sample=evals_per.cpu(),
        checks_per_sample=checks_per.cpu(),
        skip_map=skip_map.cpu(),
        elapsed_sec=elapsed,
        cache_bytes_per_sample=cache_bytes_per_sample,
    )


# =============================================================================
# 4. MagCache (NeurIPS 2025, Two-Stream Trunk Residual, 1-Sample Calibration)
# =============================================================================

@torch.no_grad()
def sample_magcache(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    mag_ratios: np.ndarray,
    thresh: float = 0.12,
    max_skips_K: int = 8,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    solver: str = "euler",
    warmup_steps: int = 10,
    cooldown_steps: int = 1,
    device: str | torch.device = "cuda",
    mag_ratios_uncond: Optional[np.ndarray] = None,
) -> SotaSampleResult:
    """
    Exact MagCache (NeurIPS 2025; Zehong-Ma/MagCache/MagCache4Wan2.1) with separate
    cond & uncond magnitude-ratio tracking, transformer-trunk residual caching, and
    nearest_interp zero-recalibration transfer across solvers.
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    B = z.shape[0]
    t_nodes = build_time_grid(num_steps, schedule="uniform")
    solver = solver.lower()
    total_evals = num_steps if solver == "euler" else (2 * num_steps - 1)
    use_cfg = (cfg_scale != 1.0)

    ratios_c = (
        nearest_interp(mag_ratios, total_evals)
        if len(mag_ratios) != total_evals
        else np.asarray(mag_ratios, dtype=np.float64)
    )
    src_u = mag_ratios if mag_ratios_uncond is None else mag_ratios_uncond
    ratios_u = (
        nearest_interp(src_u, total_evals)
        if len(src_u) != total_evals
        else np.asarray(src_u, dtype=np.float64)
    )

    x = z.to(device=device, dtype=torch.float32).clone()
    y = y.to(device=device, dtype=torch.long)

    num_patches = model.x_embedder.num_patches
    hidden_dim = model.pos_embed.shape[-1]
    cached_c = torch.zeros((B, num_patches, hidden_dim), device=device, dtype=model_dtype)
    cached_u = torch.zeros_like(cached_c) if use_cfg else None

    cache_bytes_per_sample = cached_c.element_size() * cached_c[0].numel() * (2 if use_cfg else 1)

    nfe_per = torch.zeros(B, dtype=torch.float32, device=device)
    evals_per = torch.zeros(B, dtype=torch.long, device=device)
    checks_per = torch.zeros(B, dtype=torch.long, device=device)
    skip_map = torch.zeros((B, total_evals), dtype=torch.bool, device=device)

    acc_ratio = [1.0, 1.0]
    acc_steps = [0, 0]
    acc_err = [0.0, 0.0]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    def _decide_stream(stream_idx: int, ratio_val: float, in_skip: bool) -> bool:
        if in_skip:
            acc_ratio[stream_idx] = acc_ratio[stream_idx] * ratio_val
            acc_steps[stream_idx] += 1
            acc_err[stream_idx] += abs(1.0 - acc_ratio[stream_idx])
            if acc_err[stream_idx] <= thresh and acc_steps[stream_idx] <= max_skips_K:
                return False  # skip
        acc_ratio[stream_idx] = 1.0
        acc_steps[stream_idx] = 0
        acc_err[stream_idx] = 0.0
        return True  # refresh

    def _eval_step(eval_idx: int, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        in_skip = (warmup_steps <= eval_idx < (total_evals - cooldown_steps))
        ref_c_flag = _decide_stream(0, float(ratios_c[eval_idx]), in_skip)
        ref_u_flag = _decide_stream(1, float(ratios_u[eval_idx]), in_skip) if use_cfg else False

        ref_c = torch.full((B,), ref_c_flag, dtype=torch.bool, device=device)
        ref_u = torch.full((B,), ref_u_flag, dtype=torch.bool, device=device) if use_cfg else None
        skip_map[:, eval_idx] = ref_c | (ref_u if ref_u is not None else ref_c)

        t_vec = torch.full((B,), t_val, device=device, dtype=model_dtype)
        v_cfg, _, _ = model.velocity_cfg_trunk_cache(
            x_cur.to(model_dtype), t_vec, y, cfg_scale, ref_c, cached_c, cached_u,
            refresh_mask_uncond=ref_u,
        )
        step_nfe = float(ref_c_flag) + (float(ref_u_flag) if use_cfg else 0.0)
        if step_nfe > 0.0:
            nfe_per.add_(step_nfe)
            evals_per.add_(1)
        return v_cfg.float()

    eval_idx = 0
    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        t_next = float(t_nodes[k + 1].item())
        h = t_next - t_cur
        v1 = _eval_step(eval_idx, x, t_cur)
        eval_idx += 1
        if solver == "euler" or k == num_steps - 1:
            x = x + h * v1
        else:
            x_pred = x + h * v1
            v2 = _eval_step(eval_idx, x_pred, t_next)
            eval_idx += 1
            x = x + 0.5 * h * (v1 + v2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    return SotaSampleResult(
        latents=x.cpu(),
        nfe_per_sample=nfe_per.cpu(),
        eff_nfe_per_sample=nfe_per.cpu(),
        evals_per_sample=evals_per.cpu(),
        checks_per_sample=checks_per.cpu(),
        skip_map=skip_map.cpu(),
        elapsed_sec=elapsed,
        cache_bytes_per_sample=cache_bytes_per_sample,
    )


# =============================================================================
# 5. Official SenCache (CVPR 2026 Oral, Trunk Residual, Offline Jacobian Calibration)
# =============================================================================

@torch.no_grad()
def sample_sencache_official(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    sen_cal: dict,
    thresh: float = 20.0,
    max_skips_K: int = 10,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    solver: str = "euler",
    warmup_steps: int = 10,
    cooldown_steps: int = 1,
    device: str | torch.device = "cuda",
) -> SotaSampleResult:
    """
    Exact official SenCache (CVPR 2026 Oral; vita-epfl/SenCache/Wan2.1/sencache.py):
      - Transformer-trunk residual caching (separate cond/uncond).
      - Unnormalized Jacobian sensitivity score:
          S = J_x(t_c) * ||x_t - x_c||_2 + J_t(t_c) * |t - t_c|
      - Skip iff S < thresh and accumulated_skips < K (within skip zone [W, N-C)).
      - Nearest-neighbor t lookup for J_x, J_t on refresh (zero-recalibration solver transfer).
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    B = z.shape[0]
    t_nodes = build_time_grid(num_steps, schedule="uniform")
    solver = solver.lower()
    total_evals = num_steps if solver == "euler" else (2 * num_steps - 1)
    nfe_cost = 2.0 if cfg_scale != 1.0 else 1.0

    t_grid_cal = np.asarray(sen_cal["t_grid"], dtype=np.float64)
    jx_cal = np.asarray(sen_cal["J_x_norm"], dtype=np.float64)
    jt_cal = np.asarray(sen_cal["J_t_norm"], dtype=np.float64)

    x = z.to(device=device, dtype=torch.float32).clone()
    y = y.to(device=device, dtype=torch.long)

    num_patches = model.x_embedder.num_patches
    hidden_dim = model.pos_embed.shape[-1]
    cached_c = torch.zeros((B, num_patches, hidden_dim), device=device, dtype=model_dtype)
    cached_u = torch.zeros_like(cached_c) if cfg_scale != 1.0 else None
    cached_z = torch.zeros_like(x)
    cached_t = torch.zeros(B, dtype=torch.float32, device=device)
    cached_jx = torch.zeros(B, dtype=torch.float32, device=device)
    cached_jt = torch.zeros(B, dtype=torch.float32, device=device)
    has_cache = torch.zeros(B, dtype=torch.bool, device=device)
    acc_skips = torch.zeros(B, dtype=torch.long, device=device)

    cache_bytes_per_sample = (
        cached_c.element_size() * cached_c[0].numel() * (2 if cfg_scale != 1.0 else 1)
        + cached_z.element_size() * cached_z[0].numel()
    )

    nfe_per = torch.zeros(B, dtype=torch.float32, device=device)
    evals_per = torch.zeros(B, dtype=torch.long, device=device)
    checks_per = torch.zeros(B, dtype=torch.long, device=device)
    skip_map = torch.zeros((B, total_evals), dtype=torch.bool, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    def _eval_step(eval_idx: int, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        if eval_idx < warmup_steps or eval_idx >= total_evals - cooldown_steps:
            refresh_mask = torch.ones(B, dtype=torch.bool, device=device)
        else:
            dz_norm = (x_cur - cached_z).flatten(1).norm(dim=1)
            dt_abs = (float(t_val) - cached_t).abs()
            sen_err = cached_jx * dz_norm + cached_jt * dt_abs
            can_skip = has_cache & (sen_err < thresh) & (acc_skips < max_skips_K)
            refresh_mask = ~can_skip

        skip_map[:, eval_idx] = refresh_mask
        t_vec = torch.full((B,), t_val, device=device, dtype=model_dtype)
        v_cfg, _, _ = model.velocity_cfg_trunk_cache(
            x_cur.to(model_dtype), t_vec, y, cfg_scale, refresh_mask, cached_c, cached_u
        )

        if refresh_mask.any():
            nearest_idx = int(np.argmin(np.abs(t_grid_cal - t_val)))
            cached_z[refresh_mask] = x_cur[refresh_mask]
            cached_t[refresh_mask] = float(t_val)
            cached_jx[refresh_mask] = float(jx_cal[nearest_idx])
            cached_jt[refresh_mask] = float(jt_cal[nearest_idx])
            has_cache[refresh_mask] = True
            acc_skips[refresh_mask] = 0
            nfe_per[refresh_mask] += nfe_cost
            evals_per[refresh_mask] += 1

        skip_mask = ~refresh_mask
        if skip_mask.any():
            acc_skips[skip_mask] += 1

        return v_cfg.float()

    eval_idx = 0
    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        t_next = float(t_nodes[k + 1].item())
        h = t_next - t_cur
        v1 = _eval_step(eval_idx, x, t_cur)
        eval_idx += 1
        if solver == "euler" or k == num_steps - 1:
            x = x + h * v1
        else:
            x_pred = x + h * v1
            v2 = _eval_step(eval_idx, x_pred, t_next)
            eval_idx += 1
            x = x + 0.5 * h * (v1 + v2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    return SotaSampleResult(
        latents=x.cpu(),
        nfe_per_sample=nfe_per.cpu(),
        eff_nfe_per_sample=nfe_per.cpu(),
        evals_per_sample=evals_per.cpu(),
        checks_per_sample=checks_per.cpu(),
        skip_map=skip_map.cpu(),
        elapsed_sec=elapsed,
        cache_bytes_per_sample=cache_bytes_per_sample,
    )


# =============================================================================
# 6. Block-Level TaylorSeer (ICCV 2025, 28-Layer Internal Cache, Fixed Stride)
# =============================================================================

@torch.no_grad()
def sample_taylorseer_block(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    interval: int = 3,
    max_order: int = 1,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    solver: str = "euler",
    warmup_steps: int = 10,
    cooldown_steps: int = 1,
    device: str | torch.device = "cuda",
) -> SotaSampleResult:
    """
    Exact 28-layer block-level TaylorSeer (ICCV 2025; Cache4Diffusion/dit).
    Unified W=warmup_steps, C=cooldown_steps; refreshes every `interval` steps in skip zone.
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    B = z.shape[0]
    t_nodes = build_time_grid(num_steps, schedule="uniform")
    solver = solver.lower()
    total_evals = num_steps if solver == "euler" else (2 * num_steps - 1)
    nfe_cost = 2.0 if cfg_scale != 1.0 else 1.0

    x = z.to(device=device, dtype=torch.float32).clone()
    y = y.to(device=device, dtype=torch.long)

    cache_state: dict = {}
    nfe_per = torch.zeros(B, dtype=torch.float32, device=device)
    evals_per = torch.zeros(B, dtype=torch.long, device=device)
    checks_per = torch.zeros(B, dtype=torch.long, device=device)
    skip_map = torch.zeros((B, total_evals), dtype=torch.bool, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    def _eval_step(eval_idx: int, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        # Match official TaylorSeer-DiT cal_type.py: after warmup step (warmup_steps - 1),
        # skip `interval - 1` steps before next full refresh (avoids redundant refresh at eval_idx == warmup_steps).
        anchor_start = max(warmup_steps - 1, 0)
        is_full = (
            eval_idx < warmup_steps
            or eval_idx >= total_evals - cooldown_steps
            or ((eval_idx - anchor_start) % interval == 0)
        )
        refresh_mask = torch.full((B,), is_full, dtype=torch.bool, device=device)
        skip_map[:, eval_idx] = refresh_mask
        # On Euler, coord == eval_idx (exact integer spacing); on Heun, step-normalized
        # continuous time avoids zero-dt derivative corruption across predictor/corrector pairs.
        coord_val = float(eval_idx) if solver == "euler" else float(t_val * (total_evals - 1))
        v_cfg = model.velocity_cfg_block_taylor(
            x=x_cur.to(model_dtype),
            t_scalar=t_val,
            y=y,
            cfg_scale=cfg_scale,
            refresh_mask=refresh_mask,
            cache_state=cache_state,
            max_order=max_order,
            eval_idx=eval_idx,
            coord=coord_val,
            prediction_mode="taylor",
            warmup_steps=warmup_steps,
        )
        if is_full:
            nfe_per.add_(nfe_cost)
            evals_per.add_(1)
        return v_cfg

    eval_idx = 0
    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        t_next = float(t_nodes[k + 1].item())
        h = t_next - t_cur
        v1 = _eval_step(eval_idx, x, t_cur)
        eval_idx += 1
        if solver == "euler" or k == num_steps - 1:
            x = x + h * v1
        else:
            x_pred = x + h * v1
            v2 = _eval_step(eval_idx, x_pred, t_next)
            eval_idx += 1
            x = x + 0.5 * h * (v1 + v2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    # Measure exact allocated block Taylor cache bytes per sample
    total_cache_bytes = 0
    for layer_list in cache_state["attn_d"] + cache_state["mlp_d"]:
        for tensor in layer_list:
            total_cache_bytes += tensor.element_size() * tensor.numel()
    cache_bytes_per_sample = total_cache_bytes // B

    return SotaSampleResult(
        latents=x.cpu(),
        nfe_per_sample=nfe_per.cpu(),
        eff_nfe_per_sample=nfe_per.cpu(),
        evals_per_sample=evals_per.cpu(),
        checks_per_sample=checks_per.cpu(),
        skip_map=skip_map.cpu(),
        elapsed_sec=elapsed,
        cache_bytes_per_sample=cache_bytes_per_sample,
    )


# =============================================================================
# 7. Block-Level HiCache (ICLR 2026; fenglang918/HiCache, Scaled-Hermite Forecast)
# =============================================================================

@torch.no_grad()
def sample_hicache_block(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    interval: int = 3,
    max_order: int = 2,
    hicache_scale: float = 0.5,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    solver: str = "euler",
    warmup_steps: int = 10,
    cooldown_steps: int = 1,
    device: str | torch.device = "cuda",
) -> SotaSampleResult:
    """
    Exact 28-layer block-level HiCache (ICLR 2026; fenglang918/HiCache):
      - Plug-in scaled-Hermite polynomial upgrade over TaylorSeer:
          F_pred = F_0 + sum_{k=1..O} (H_k(sigma * x) / k!) * (sigma^k) * Delta^k F
        with official default dual-scaling factor sigma=0.5 (cache_init.py).
    """
    device = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    B = z.shape[0]
    t_nodes = build_time_grid(num_steps, schedule="uniform")
    solver = solver.lower()
    total_evals = num_steps if solver == "euler" else (2 * num_steps - 1)
    nfe_cost = 2.0 if cfg_scale != 1.0 else 1.0

    x = z.to(device=device, dtype=torch.float32).clone()
    y = y.to(device=device, dtype=torch.long)

    cache_state: dict = {}
    nfe_per = torch.zeros(B, dtype=torch.float32, device=device)
    evals_per = torch.zeros(B, dtype=torch.long, device=device)
    checks_per = torch.zeros(B, dtype=torch.long, device=device)
    skip_map = torch.zeros((B, total_evals), dtype=torch.bool, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    def _eval_step(eval_idx: int, x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        anchor_start = max(warmup_steps - 1, 0)
        is_full = (
            eval_idx < warmup_steps
            or eval_idx >= total_evals - cooldown_steps
            or ((eval_idx - anchor_start) % interval == 0)
        )
        refresh_mask = torch.full((B,), is_full, dtype=torch.bool, device=device)
        skip_map[:, eval_idx] = refresh_mask
        coord_val = float(eval_idx) if solver == "euler" else float(t_val * (total_evals - 1))
        v_cfg = model.velocity_cfg_block_taylor(
            x=x_cur.to(model_dtype),
            t_scalar=t_val,
            y=y,
            cfg_scale=cfg_scale,
            refresh_mask=refresh_mask,
            cache_state=cache_state,
            max_order=max_order,
            eval_idx=eval_idx,
            coord=coord_val,
            prediction_mode="hicache",
            hicache_scale=hicache_scale,
            warmup_steps=warmup_steps,
        )
        if is_full:
            nfe_per.add_(nfe_cost)
            evals_per.add_(1)
        return v_cfg

    eval_idx = 0
    for k in range(num_steps):
        t_cur = float(t_nodes[k].item())
        t_next = float(t_nodes[k + 1].item())
        h = t_next - t_cur
        v1 = _eval_step(eval_idx, x, t_cur)
        eval_idx += 1
        if solver == "euler" or k == num_steps - 1:
            x = x + h * v1
        else:
            x_pred = x + h * v1
            v2 = _eval_step(eval_idx, x_pred, t_next)
            eval_idx += 1
            x = x + 0.5 * h * (v1 + v2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    total_cache_bytes = 0
    for layer_list in cache_state["attn_d"] + cache_state["mlp_d"]:
        for tensor in layer_list:
            total_cache_bytes += tensor.element_size() * tensor.numel()
    cache_bytes_per_sample = total_cache_bytes // B

    return SotaSampleResult(
        latents=x.cpu(),
        nfe_per_sample=nfe_per.cpu(),
        eff_nfe_per_sample=nfe_per.cpu(),
        evals_per_sample=evals_per.cpu(),
        checks_per_sample=checks_per.cpu(),
        skip_map=skip_map.cpu(),
        elapsed_sec=elapsed,
        cache_bytes_per_sample=cache_bytes_per_sample,
    )
