"""
Reproducible ablation & diagnostic suite for DemoCache on SiT-XL/2 (ImageNet 256x256, CFG=4.0):
  1. Motivation diagnostic (fig1): offline 1-step 2nd-difference curve vs. online
     multi-step residual curvature traces across 16 ImageNet samples.
  2. Component ablation on Euler-50 (Table 2 & fig3, N=64, seed=2026):
       - Static Periodic (W=10), Fixed Linear Extrap. (W=10)
       - Offline 2nd-Diff (W=3) and Offline 2nd-Diff (W=10)
       - Online Residual Raw (W=3, beta=0.0)
       - DemoCache (W=3, beta=0.5)
       - DemoCache (W=10, beta=0.5)
  3. Early warmup sensitivity sweep W in {3, 6, 10, 14} at matched ~2.5x speedup (Table 3 & fig3b).
  4. Per-sample adaptive refresh schedule heatmap across 8 ImageNet classes (fig4).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from caching.policies import DemoCachePolicy, FullPolicy, build_policy
from caching.samplers import sample_ode
from eval.metrics import LPIPSMetric, compute_latent_errors, compute_psnr, compute_ssim
from eval.plots import (
    plot_motivation_figure,
    plot_pareto_curves,
    plot_skip_heatmap,
    plot_warmup_ablation,
)
from models import SDVAEWrapper, load_sit_xl_2

SHOWCASE_CLASSES = [207, 360, 387, 974, 88, 979, 417, 279]
SHOWCASE_NAMES = [
    "Golden Retriever (207)",
    "Otter (360)",
    "Red Panda (387)",
    "Geyser (974)",
    "Macaw (88)",
    "Valley (979)",
    "Balloon (417)",
    "Arctic Fox (279)",
]


def make_eval_dataset(num_samples: int, seed: int = 2026) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((num_samples, 4, 32, 32), generator=gen, dtype=torch.float32)
    perm = torch.randperm(1000, generator=gen)
    reps = (num_samples + 999) // 1000
    y = perm.repeat(reps)[:num_samples].long()
    return z, y


@torch.no_grad()
def calibrate_offline_d2(
    model,
    num_samples: int = 16,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offline 1-step 2nd-difference curve averaged over 16 ordinary Euler-50 trajectories."""
    model_dtype = next(model.parameters()).dtype
    gen = torch.Generator(device="cpu").manual_seed(12345)
    x_all = torch.randn((num_samples, 4, 32, 32), generator=gen, dtype=torch.float32)
    y_all = torch.linspace(0, 999, steps=num_samples).long()
    ts = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    h = 1.0 / num_steps

    sum_d2 = np.zeros(num_steps, dtype=np.float64)
    sum_vn = np.zeros(num_steps, dtype=np.float64)

    for s in range(0, num_samples, 8):
        x = x_all[s : s + 8].to(device)
        y = y_all[s : s + 8].to(device)
        bsz = x.shape[0]
        vs = []
        for k in range(num_steps):
            tv = torch.full((bsz,), float(ts[k].item()), device=device, dtype=model_dtype)
            v = model.velocity_cfg(x.to(model_dtype), tv, y, cfg_scale=cfg_scale).float()
            vs.append(v)
            sum_vn[k] += float(v.flatten(1).norm(dim=1).sum().item())
            x = x + h * v
        for k in range(1, num_steps - 1):
            d2 = (vs[k + 1] - 2.0 * vs[k] + vs[k - 1]).flatten(1).norm(dim=1) / (h * h)
            sum_d2[k] += float(d2.sum().item())

    alpha2 = sum_d2 / num_samples
    alpha2[0] = alpha2[1]
    alpha2[-1] = alpha2[-2]
    vnorm = sum_vn / num_samples
    return ts[:-1].numpy(), alpha2, vnorm


@torch.no_grad()
def run_policy_batched(
    model,
    z_all: torch.Tensor,
    y_all: torch.Tensor,
    policy_factory,
    num_steps: int = 50,
    cfg_scale: float = 4.0,
    batch_size: int = 8,
    device: str = "cuda",
) -> Dict:
    n = z_all.shape[0]
    lats, nfes, evals, skips = [], [], [], []
    elapsed = 0.0
    for i in range(0, n, batch_size):
        res = sample_ode(
            model=model,
            z=z_all[i : i + batch_size],
            y=y_all[i : i + batch_size],
            policy=policy_factory(),
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            solver="euler",
            device=device,
        )
        lats.append(res.latents)
        nfes.append(res.nfe_per_sample)
        evals.append(res.evals_per_sample)
        skips.append(res.skip_map)
        elapsed += res.elapsed_sec
    return {
        "latents": torch.cat(lats, dim=0),
        "nfe_per_sample": torch.cat(nfes, dim=0),
        "evals_per_sample": torch.cat(evals, dim=0),
        "skip_map": torch.cat(skips, dim=0),
        "elapsed_sec": elapsed,
    }


@torch.no_grad()
def bisect_tau(
    model,
    probe_z: torch.Tensor,
    probe_y: torch.Tensor,
    make_policy,
    target_evals: float,
    lo: float = 0.05,
    hi: float = 1.6,
    device: str = "cuda",
) -> float:
    for _ in range(6):
        out = run_policy_batched(model, probe_z, probe_y, lambda t=hi: make_policy(t), device=device)
        if out["evals_per_sample"].float().mean().item() <= target_evals:
            break
        lo = hi
        hi *= 2.0

    for _ in range(4):
        out = run_policy_batched(model, probe_z, probe_y, lambda t=lo: make_policy(t), device=device)
        if out["evals_per_sample"].float().mean().item() >= target_evals:
            break
        hi = lo
        lo *= 0.25

    best_tau, best_diff = hi, 1e9
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        out = run_policy_batched(model, probe_z, probe_y, lambda t=mid: make_policy(t), device=device)
        ev = out["evals_per_sample"].float().mean().item()
        if abs(ev - target_evals) < best_diff:
            best_diff = abs(ev - target_evals)
            best_tau = mid
        if ev > target_evals:
            lo = mid
        else:
            hi = mid
        if best_diff < 0.15:
            break
    return float(best_tau)


@torch.no_grad()
def trace_online_curvature(
    model, z16: torch.Tensor, y16: torch.Tensor, tau: float = 0.50, warmup: int = 10, device: str = "cuda"
) -> np.ndarray:
    """Record per-step normalized online curvature c_hat * h^2 / ||v|| across 16 samples."""
    model_dtype = next(model.parameters()).dtype
    ts = torch.linspace(0.0, 1.0, 51, dtype=torch.float64)
    h = 0.02
    traces = []

    for s in range(0, z16.shape[0], 8):
        x = z16[s : s + 8].to(device, dtype=torch.float32).clone()
        y = y16[s : s + 8].to(device)
        pol = DemoCachePolicy(tau=tau, online=True, ema_beta=0.5, warmup_steps=warmup, cooldown_steps=1)
        pol.reset(x.shape[0], 50, torch.device(device))
        batch_trace = np.zeros((x.shape[0], 50), dtype=np.float64)
        for k in range(50):
            tk = float(ts[k].item())
            rmask, _ = pol.decide_refresh(k, x, tk, h)
            v = torch.empty_like(x)
            if rmask.any():
                tv = torch.full((int(rmask.sum()),), tk, device=device, dtype=model_dtype)
                va = model.velocity_cfg(x[rmask].to(model_dtype), tv, y[rmask], cfg_scale=4.0).float()
                v[rmask] = va
                pol.update_cache(rmask, x[rmask], va, tk)
            else:
                pol.update_cache(rmask, x[:0], x[:0], tk)
            sm = ~rmask
            if sm.any():
                v[sm] = pol.predict_cached(sm, tk)
            batch_trace[:, k] = (pol.c_est * (h * h) / pol.anchor_v_norm).cpu().numpy()
            x = x + h * v
        batch_trace[:, 0] = batch_trace[:, 2]
        batch_trace[:, 1] = batch_trace[:, 2]
        traces.append(batch_trace)

    return np.concatenate(traces, axis=0)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_dir = ROOT / "outputs" / "results"
    fig_dir = ROOT / "outputs" / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    model = load_sit_xl_2(ROOT / "models" / "SiT-XL-2-256.pt", device=device, dtype=torch.bfloat16)
    vae = SDVAEWrapper("stabilityai/sd-vae-ft-ema", device=device, dtype=torch.float16)
    lpips_fn = LPIPSMetric(net="alex", device=device)

    # 1. Motivation Diagnostic (Figure 1)
    t_grid, alpha2, vnorm = calibrate_offline_d2(model, num_samples=16, num_steps=50, cfg_scale=4.0, device=device)
    gen16 = torch.Generator(device="cpu").manual_seed(12345)
    z16 = torch.randn((16, 4, 32, 32), generator=gen16, dtype=torch.float32)
    y16 = torch.linspace(0, 999, steps=16).long()
    online_traces = trace_online_curvature(model, z16, y16, tau=0.50, warmup=10, device=device)
    offline_rel = alpha2 * (0.02 ** 2) / np.maximum(vnorm, 1e-6)
    plot_motivation_figure(
        t_grid=t_grid,
        offline_d2_rel=offline_rel,
        online_c_traces=online_traces,
        sample_labels=[f"Class {int(c)}" for c in y16.tolist()],
        save_path=fig_dir / "fig1_motivation_democache.png",
    )

    # 2. Component Ablation (Table 2 & Figure 4)
    z64, y64 = make_eval_dataset(64, seed=2026)
    probe_z, probe_y = make_eval_dataset(8, seed=9999)
    ref_out = run_policy_batched(model, z64, y64, lambda: FullPolicy(), device=device)
    ref_lat = ref_out["latents"]
    ref_img = vae.decode(ref_lat, batch_size=8)

    records: List[Dict] = []

    def _score(method: str, setting: str, out: Dict) -> Dict:
        imgs = vae.decode(out["latents"], batch_size=8)
        psnr_t = compute_psnr(imgs, ref_img)
        ssim_t = compute_ssim(imgs, ref_img, device=device)
        lp_t = lpips_fn.compute(imgs, ref_img)
        mean_nfe = float(out["nfe_per_sample"].float().mean().item())
        rec = {
            "method": method,
            "setting": setting,
            "mean_nfe": round(mean_nfe, 2),
            "std_nfe": round(float(out["nfe_per_sample"].float().std().item()), 2),
            "nfe_speedup": round(100.0 / max(mean_nfe, 1e-6), 3),
            "psnr": round(float(psnr_t.mean().item()), 3),
            "psnr_std": round(float(psnr_t.std().item()), 3),
            "ssim": round(float(ssim_t.mean().item()), 4),
            "ssim_std": round(float(ssim_t.std().item()), 4),
            "lpips": round(float(lp_t.mean().item()), 4),
            "lpips_std": round(float(lp_t.std().item()), 4),
            "latent_rmse": round(compute_latent_errors(out["latents"], ref_lat)["latent_rmse"], 4),
        }
        records.append(rec)
        print(f"  {method:16s} ({setting:12s}): NFE={rec['mean_nfe']:5.1f} ({rec['nfe_speedup']:.2f}x) | LPIPS={rec['lpips']:.4f} PSNR={rec['psnr']:.2f} SSIM={rec['ssim']:.4f}")
        return rec

    # Official cal_type strides matching exact 48 / 40 / 32 NFE (2.08x / 2.50x / 3.12x)
    for iv in (3, 4, 7):
        for m in ("static", "fixed_taylor"):
            out = run_policy_batched(model, z64, y64, lambda mm=m, n=iv: build_policy(mm, interval=n, warmup_steps=10), device=device)
            _score(m, f"N={iv},W=10", out)

    ablation_specs = [
        ("offline_d2", lambda t: build_policy("offline_d2", eps=t, warmup_steps=3, offline_t_grid=t_grid, offline_alpha2=alpha2)),
        ("offline_d2_w10", lambda t: build_policy("offline_d2", eps=t, warmup_steps=10, offline_t_grid=t_grid, offline_alpha2=alpha2)),
        ("democache_raw", lambda t: build_policy("democache_raw", eps=t, warmup_steps=3)),
        ("democache_w3", lambda t: build_policy("democache_w3", eps=t, warmup_steps=3, ema_beta=0.5)),
        ("democache", lambda t: build_policy("democache", eps=t, warmup_steps=10, ema_beta=0.5)),
    ]
    matched_demo_25_tau = 0.50
    for m_name, mk in ablation_specs:
        cur_lo = 0.05
        for target_ev in (24.0, 20.0, 16.0):
            tau = bisect_tau(model, probe_z, probe_y, mk, target_evals=target_ev, lo=cur_lo, hi=max(1.5, cur_lo * 2.5), device=device)
            cur_lo = tau
            if m_name == "democache" and abs(target_ev - 20.0) < 0.1:
                matched_demo_25_tau = tau
            out = run_policy_batched(model, z64, y64, lambda t=tau, fn=mk: fn(t), device=device)
            _score(m_name, f"tau={tau:.3f}", out)

    plot_pareto_curves(
        results=records,
        methods=["static", "fixed_taylor", "offline_d2", "offline_d2_w10", "democache_raw", "democache_w3", "democache"],
        save_path=fig_dir / "fig3_pareto_ablation_democache_euler50.png",
        solver_name="Euler-50 Ablation",
    )

    # 3. Warmup Sensitivity Sweep (Table 3 & Figure 5) at matched ~2.50x (20 evals = 40 NFE)
    warmup_rows: List[Dict] = []
    for w in (3, 6, 10, 14):
        mk = lambda t, ww=w: DemoCachePolicy(tau=t, online=True, ema_beta=0.5, warmup_steps=ww, cooldown_steps=1)
        tau = bisect_tau(model, probe_z, probe_y, mk, target_evals=20.0, lo=0.05, hi=2.5, device=device)
        out = run_policy_batched(model, z64, y64, lambda t=tau, fn=mk: fn(t), device=device)
        rec = _score(f"warmup_{w}", f"W={w},tau={tau:.3f}", out)
        rec["warmup"] = w
        rec["tau"] = round(tau, 4)
        warmup_rows.append(rec)

    plot_warmup_ablation(warmup_rows, fig_dir / "fig3b_warmup_ablation_euler50.png")

    # 4. Per-Sample Skip Heatmap (Figure 6) using exact matched ~2.50x tau
    gen_vis = torch.Generator(device="cpu").manual_seed(0)
    z_vis = torch.randn((len(SHOWCASE_CLASSES), 4, 32, 32), generator=gen_vis, dtype=torch.float32)
    y_vis = torch.tensor(SHOWCASE_CLASSES, dtype=torch.long)
    vis_res = sample_ode(
        model, z_vis, y_vis,
        DemoCachePolicy(tau=matched_demo_25_tau, online=True, ema_beta=0.5, warmup_steps=10, cooldown_steps=1),
        num_steps=50, cfg_scale=4.0, solver="euler", device=device,
    )
    vis_sp = 100.0 / max(float(vis_res.nfe_per_sample.float().mean().item()), 1e-6)
    plot_skip_heatmap(
        skip_map=vis_res.skip_map.numpy(),
        class_labels=SHOWCASE_NAMES,
        title=f"DemoCache (W=10, {vis_sp:.2f}×) — Per-Sample Adaptive Refresh Schedule (Euler-50)",
        save_path=fig_dir / "fig4_skip_heatmap_democache_euler50.png",
    )

    with open(res_dir / "ablation_euler50_cfg4.0.json", "w", encoding="utf-8") as f:
        json.dump({"records": records, "warmup_rows": warmup_rows, "matched_demo_25_tau": matched_demo_25_tau}, f, indent=2)
    with open(res_dir / "ablation_euler50_cfg4.0.csv", "w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(
            f,
            fieldnames=["method", "setting", "mean_nfe", "std_nfe", "nfe_speedup", "lpips", "lpips_std", "psnr", "psnr_std", "ssim", "ssim_std", "latent_rmse"],
            extrasaction="ignore",
        )
        w_csv.writeheader()
        w_csv.writerows(records)
    print("Ablation & diagnostic suite finished cleanly!")


if __name__ == "__main__":
    main()
