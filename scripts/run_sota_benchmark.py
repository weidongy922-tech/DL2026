"""
Comprehensive, unified-protocol benchmark comparing DemoCache against 6 faithful
top-venue (2025-2026) training-free Flow/DiT caching baselines on SiT-XL/2
(ImageNet 256x256, CFG=4.0), verified line-by-line against official GitHub repos:

  Reference baselines (all sharing unified fair 20% warmup W=10, final-step cooldown C=1):
    - Full ODE (Euler-50 = 100 NFE; Heun-25 = 98 NFE)
    - Reduced Steps
    - Static Periodic (W=10, output 0-order)
    - Fixed Taylor-1 (W=10, output 1st-order)

  6 Top-Venue Feature Caching Baselines (100% CVPR / ICCV / ICLR / NeurIPS):
    1. TeaCache (CVPR 2025 Highlight; ali-vilab/TeaCache, Block-0 mod_inp + deg-4 poly)
    2. TaylorSeer (ICCV 2025; Shenyi-Z/TaylorSeer, 28-layer block-level O=1 & O=2 verification)
    3. MagCache (NeurIPS 2025; Zehong-Ma/MagCache, 2-stream trunk-residual, 1-sample cal)
    4. DiCache (ICLR 2026; Bujiazi/DiCache, zero-cal Block-0 probe d=1 + DCTA)
    5. HiCache (ICLR 2026; fenglang918/HiCache, 28-layer scaled-Hermite O=2, official sigma=0.5)
    6. SenCache (CVPR 2026 Oral; vita-epfl/SenCache, trunk-residual, 16-sample Jacobian cal)

  Proposed Method:
    - DemoCache (Ours, output-level, zero-cal, W=10) + DemoCache (W=3)

Evaluates across 6 axes:
  1. Euler-50 (N=64, seed=2026, CFG=4.0) at matched ~2.1x, ~2.5x, ~3.1x (48/40/32 NFE).
  2. Heun-25 zero-recalibration solver transfer (N=64, seed=2026) at ~2.1x, ~2.7x (46/36 NFE).
  3. Euler-50 standard FID-protocol CFG=1.5 validation (N=64, seed=2026) at ~2.5x (40 NFE).
  4. Exact cache memory (MiB/sample) & measured peak GPU VRAM (batch_size=1 and batch_size=8).
  5. Offline calibration cost (NFEs).
  6. Thermal-balanced interleaved GPU wall-clock latency (batch_size=1 and batch_size=8) at ~2.5x.

Saves all structured artifacts to outputs/results/sota_*.json, sota_*.csv, and sota_tables.md.
"""

from __future__ import annotations

import csv
import gc
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from caching.policies import (
    FixedTaylorPolicy,
    FullPolicy,
    DemoCachePolicy,
    StaticPeriodicPolicy,
)
from caching.samplers import sample_ode
from caching.sota_baselines import (
    SotaSampleResult,
    calibrate_magcache,
    calibrate_sencache_official,
    calibrate_teacache,
    sample_dicache,
    sample_hicache_block,
    sample_magcache,
    sample_sencache_official,
    sample_taylorseer_block,
    sample_teacache,
)
from eval.metrics import (
    LPIPSMetric,
    compute_latent_errors,
    compute_psnr,
    compute_ssim,
)
from models import SDVAEWrapper, load_sit_xl_2

SHOWCASE_CLASSES = [207, 360, 387, 974, 88, 979, 417, 279]


def make_eval_dataset(num_samples: int, seed: int = 2026) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((num_samples, 4, 32, 32), generator=gen, dtype=torch.float32)
    perm = torch.randperm(1000, generator=gen)
    reps = (num_samples + 999) // 1000
    y = perm.repeat(reps)[:num_samples].long()
    return z, y


def _wrap_policy_run(
    model,
    z: torch.Tensor,
    y: torch.Tensor,
    policy_fn: Callable,
    num_steps: int,
    cfg_scale: float,
    solver: str,
    device: str,
    cache_bytes_per_sample: int,
) -> SotaSampleResult:
    res = sample_ode(
        model=model,
        z=z,
        y=y,
        policy=policy_fn(),
        num_steps=num_steps,
        cfg_scale=cfg_scale,
        solver=solver,
        device=device,
    )
    nfe_f = res.nfe_per_sample.float()
    return SotaSampleResult(
        latents=res.latents,
        nfe_per_sample=nfe_f,
        eff_nfe_per_sample=nfe_f,
        evals_per_sample=res.evals_per_sample,
        checks_per_sample=torch.zeros_like(res.evals_per_sample),
        skip_map=res.skip_map,
        elapsed_sec=res.elapsed_sec,
        cache_bytes_per_sample=cache_bytes_per_sample,
    )


@torch.no_grad()
def run_batched(
    z_all: torch.Tensor,
    y_all: torch.Tensor,
    run_fn: Callable[[torch.Tensor, torch.Tensor], SotaSampleResult],
    batch_size: int = 8,
) -> Dict:
    n = z_all.shape[0]
    lats, nfes, eff_nfes, evals, checks, skips = [], [], [], [], [], []
    elapsed = 0.0
    cache_bytes = 0
    for i in range(0, n, batch_size):
        res = run_fn(z_all[i : i + batch_size], y_all[i : i + batch_size])
        lats.append(res.latents)
        nfes.append(res.nfe_per_sample)
        eff_nfes.append(res.eff_nfe_per_sample)
        evals.append(res.evals_per_sample)
        checks.append(res.checks_per_sample)
        skips.append(res.skip_map)
        elapsed += res.elapsed_sec
        cache_bytes = res.cache_bytes_per_sample
    return {
        "latents": torch.cat(lats, dim=0),
        "nfe_per_sample": torch.cat(nfes, dim=0),
        "eff_nfe_per_sample": torch.cat(eff_nfes, dim=0),
        "evals_per_sample": torch.cat(evals, dim=0),
        "checks_per_sample": torch.cat(checks, dim=0),
        "skip_map": torch.cat(skips, dim=0),
        "elapsed_sec": elapsed,
        "cache_bytes_per_sample": cache_bytes,
    }


@torch.no_grad()
def bisect_threshold(
    probe_z: torch.Tensor,
    probe_y: torch.Tensor,
    make_runner: Callable[[float], Callable[[torch.Tensor, torch.Tensor], SotaSampleResult]],
    target_eff_nfe: float,
    lo: float,
    hi: float,
    max_expand: int = 6,
    max_iters: int = 8,
) -> float:
    """Bisect threshold on independent 8-sample probe set to match target effective NFE."""
    for _ in range(max_expand):
        out = run_batched(probe_z, probe_y, make_runner(hi), batch_size=8)
        eff = float(out["eff_nfe_per_sample"].float().mean().item())
        if eff <= target_eff_nfe:
            break
        lo = hi
        hi *= 2.0

    for _ in range(4):
        out = run_batched(probe_z, probe_y, make_runner(lo), batch_size=8)
        eff = float(out["eff_nfe_per_sample"].float().mean().item())
        if eff >= target_eff_nfe:
            break
        hi = lo
        lo *= 0.25

    best_thr = hi
    best_diff = 1e9
    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        out = run_batched(probe_z, probe_y, make_runner(mid), batch_size=8)
        eff = float(out["eff_nfe_per_sample"].float().mean().item())
        diff = abs(eff - target_eff_nfe)
        if diff < best_diff:
            best_diff = diff
            best_thr = mid
        if eff > target_eff_nfe:
            lo = mid
        else:
            hi = mid
        if best_diff < 0.35:
            break
    return float(best_thr)


def score_run(
    out: Dict,
    ref_lat: torch.Tensor,
    ref_img: torch.Tensor,
    ref_nfe: float,
    ref_elapsed: float,
    vae: SDVAEWrapper,
    lpips_fn: LPIPSMetric,
    device: str = "cuda",
) -> Dict:
    imgs = vae.decode(out["latents"], batch_size=8)
    psnr_t = compute_psnr(imgs, ref_img)
    ssim_t = compute_ssim(imgs, ref_img, device=device)
    lp_t = lpips_fn.compute(imgs, ref_img)
    lerr = compute_latent_errors(out["latents"], ref_lat)
    mean_nfe = float(out["nfe_per_sample"].float().mean().item())
    std_nfe = float(out["nfe_per_sample"].float().std().item())
    mean_eff_nfe = float(out["eff_nfe_per_sample"].float().mean().item())
    mean_checks = float(out["checks_per_sample"].float().mean().item())
    cb = int(out["cache_bytes_per_sample"])
    return {
        "mean_nfe": round(mean_nfe, 2),
        "std_nfe": round(std_nfe, 2),
        "mean_eff_nfe": round(mean_eff_nfe, 2),
        "mean_checks": round(mean_checks, 2),
        "nfe_speedup": round(ref_nfe / max(mean_nfe, 1e-6), 3),
        "eff_speedup": round(ref_nfe / max(mean_eff_nfe, 1e-6), 3),
        "wall_sec": round(float(out["elapsed_sec"]), 3),
        "sec_per_img": round(float(out["elapsed_sec"]) / ref_img.shape[0], 4),
        "wall_speedup": round(ref_elapsed / max(float(out["elapsed_sec"]), 1e-6), 3),
        "cache_mib": round(cb / (1024.0 * 1024.0), 4),
        "psnr": round(float(psnr_t.mean().item()), 3),
        "psnr_std": round(float(psnr_t.std().item()), 3),
        "ssim": round(float(ssim_t.mean().item()), 4),
        "ssim_std": round(float(ssim_t.std().item()), 4),
        "lpips": round(float(lp_t.mean().item()), 4),
        "lpips_std": round(float(lp_t.std().item()), 4),
        "latent_rmse": round(lerr["latent_rmse"], 4),
        "latent_rel_l2": round(lerr["latent_rel_l2"], 4),
    }


@torch.no_grad()
def run_latency_and_vram_bench(
    model,
    configs: List[Tuple[str, str, Callable[[torch.Tensor, torch.Tensor], SotaSampleResult]]],
    device: str = "cuda",
) -> List[Dict]:
    """
    Interleaved steady-state GPU latency & peak VRAM profiling on the SAME 8 showcase samples:
      - batch_size=1: runs each of the 8 samples sequentially (strictly batch_size=1) and averages
                      NFE and latency across all 8 classes, avoiding single-sample adaptive variance.
      - batch_size=8: runs all 8 samples together in one batch.
    """
    gen = torch.Generator(device="cpu").manual_seed(101)
    z8 = torch.randn((8, 4, 32, 32), generator=gen, dtype=torch.float32)
    y8 = torch.tensor(SHOWCASE_CLASSES[:8], dtype=torch.long)
    rows: List[Dict] = []

    for bsz, repeats in [(1, 2), (8, 3)]:
        # Warmup GPU
        _ = sample_ode(model, z8[:bsz], y8[:bsz], FullPolicy(), num_steps=10, cfg_scale=4.0, device=device)

        times = {(m, s): [] for m, s, _ in configs}
        peak_vram_mb = {}
        meta = {}

        # Measure peak GPU memory and exact NFE across the full 8-sample set
        for m, s, fn in configs:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            nfes, eff_nfes = [], []
            cache_mib = 0.0
            if bsz == 1:
                for idx in range(8):
                    res = fn(z8[idx : idx + 1], y8[idx : idx + 1])
                    nfes.append(float(res.nfe_per_sample.float().mean().item()))
                    eff_nfes.append(float(res.eff_nfe_per_sample.float().mean().item()))
                    cache_mib = res.cache_bytes_per_sample / (1024.0 * 1024.0)
                    del res
            else:
                res = fn(z8, y8)
                nfes.append(float(res.nfe_per_sample.float().mean().item()))
                eff_nfes.append(float(res.eff_nfe_per_sample.float().mean().item()))
                cache_mib = res.cache_bytes_per_sample / (1024.0 * 1024.0)
                del res
            torch.cuda.synchronize(device)
            peak_vram_mb[(m, s)] = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            meta[(m, s)] = {
                "mean_nfe": sum(nfes) / len(nfes),
                "mean_eff_nfe": sum(eff_nfes) / len(eff_nfes),
                "cache_mib": cache_mib,
            }
            torch.cuda.empty_cache()

        # Interleaved timing rounds to eliminate thermal drift
        for _ in range(repeats):
            for m, s, fn in configs:
                if bsz == 1:
                    t_sum = 0.0
                    for idx in range(8):
                        res = fn(z8[idx : idx + 1], y8[idx : idx + 1])
                        t_sum += res.elapsed_sec
                        del res
                    times[(m, s)].append(t_sum)
                else:
                    res = fn(z8, y8)
                    times[(m, s)].append(res.elapsed_sec)
                    del res

        full_t = sum(times[("full", "steps=50")]) / repeats
        print(f"\n=== Interleaved Latency & VRAM (batch_size={bsz}, 8 showcase samples, repeats={repeats}) ===")
        for m, s, _ in configs:
            avg_t = sum(times[(m, s)]) / repeats
            mt = meta[(m, s)]
            row = {
                "batch_size": bsz,
                "method": m,
                "setting": s,
                "mean_nfe": round(mt["mean_nfe"], 1),
                "mean_eff_nfe": round(mt["mean_eff_nfe"], 1),
                "eff_speedup": round(100.0 / max(mt["mean_eff_nfe"], 1e-6), 2),
                "sec_per_img": round(avg_t / 8.0, 3),
                "wall_speedup": round(full_t / avg_t, 2),
                "cache_mib_per_sample": round(mt["cache_mib"], 4),
                "peak_vram_gib": round(peak_vram_mb[(m, s)] / 1024.0, 3),
            }
            rows.append(row)
            print(
                f"  {m:18s} ({s:12s}): EffNFE={row['mean_eff_nfe']:5.1f} ({row['eff_speedup']:.2f}x) | "
                f"{row['sec_per_img']:.3f} s/img | Wall={row['wall_speedup']:.2f}x | "
                f"Cache={row['cache_mib_per_sample']:7.3f} MiB/img | PeakVRAM={row['peak_vram_gib']:.3f} GiB"
            )
    return rows


def export_sota_markdown(
    euler_records: List[Dict],
    heun_records: List[Dict],
    cfg15_records: List[Dict],
    latency_rows: List[Dict],
    cal_info: Dict,
    out_path: Path,
) -> None:
    pretty = {
        "full": "Full ODE",
        "reduced": "Reduced Steps",
        "static_w10": "Static Periodic (W=10)",
        "fixed_taylor_w10": "Fixed Linear Extrap. (W=10)",
        "teacache": "TeaCache (CVPR'25, trunk)",
        "taylorseer_o1": "TaylorSeer (ICCV'25, 28-blk O=1)",
        "taylorseer_o2": "TaylorSeer (ICCV'25, 28-blk O=2)",
        "magcache": "MagCache (NeurIPS'25, 2-stream)",
        "dicache": "DiCache (ICLR'26, probe d=1)",
        "hicache_o2": "HiCache (ICLR'26, 28-blk O=2, σ=0.5)",
        "sencache_official": "SenCache (CVPR'26, trunk)",
        "democache_w3": "DemoCache (Ours, W=3)",
        "democache": "DemoCache (Ours, W=10)",
    }
    order = [
        "full", "reduced", "static_w10", "fixed_taylor_w10",
        "teacache", "taylorseer_o1", "taylorseer_o2", "magcache", "dicache",
        "hicache_o2", "sencache_official", "democache_w3", "democache",
    ]

    def closest(recs, method, sp):
        cands = [r for r in recs if r["method"] == method]
        return min(cands, key=lambda r: abs(r["eff_speedup"] - sp)) if cands else None

    def make_tbl(rows, title):
        lines = [f"### {title}", ""]
        lines.append(
            "| Method | Calib. NFE | Cache (MiB/img) | Full / Eff NFE | Eff. Speedup | LPIPS ↓ | PSNR (dB) ↑ | SSIM ↑ | Lat. RMSE ↓ |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            nm = pretty.get(r["method"], r["method"])
            b = "**" if r["method"] == "democache" else ""
            cnfe = cal_info.get(r["method"], 0)
            nfe_str = (
                f"{r['mean_nfe']:.1f} / {r['mean_eff_nfe']:.1f}"
                if abs(r["mean_nfe"] - r["mean_eff_nfe"]) > 0.05
                else f"{r['mean_nfe']:.1f}"
            )
            cm = r.get("cache_mib", 0.0)
            cm_str = f"{cm:.3f}" if cm < 1.0 else f"{cm:.2f}"
            lines.append(
                f"| {b}{nm}{b} | {cnfe} | {cm_str} | {nfe_str} | {r['eff_speedup']:.2f}× | "
                f"{b}{r['lpips']:.4f}{b} | {b}{r['psnr']:.2f}{b} | {b}{r['ssim']:.4f}{b} | {b}{r['latent_rmse']:.4f}{b} |"
            )
        lines.append("")
        return "\n".join(lines)

    md = ["# Unified Fair Top-Venue SOTA Benchmark on `SiT-XL/2` (ImageNet 256×256, N=64, Unified W=10)\n"]

    for sp, lbl in [(2.08, "~2.1× (48 NFE)"), (2.50, "~2.5× (40 NFE)"), (3.12, "~3.1× (32 NFE)")]:
        rows = []
        for m in order:
            if m == "democache_w3" and abs(sp - 2.50) > 0.1:
                continue
            r = closest(euler_records, m, 1.0 if m == "full" else sp)
            if r is not None:
                rows.append(r)
        md.append(make_tbl(rows, f"Euler-50 (CFG=4.0) Main Comparison at {lbl}"))

    for sp, lbl in [(2.13, "~2.1× (46 NFE)"), (2.72, "~2.7× (36 NFE)")]:
        rows = []
        for m in order:
            if m in ("democache_w3", "taylorseer_o2"):
                continue
            r = closest(heun_records, m, 1.0 if m == "full" else sp)
            if r is not None:
                rows.append(r)
        md.append(make_tbl(rows, f"Heun-25 (CFG=4.0) Zero-Recalibration Transfer at {lbl}"))

    if cfg15_records:
        rows = []
        for m in order:
            if m in ("democache_w3", "taylorseer_o2"):
                continue
            r = closest(cfg15_records, m, 1.0 if m == "full" else 2.50)
            if r is not None:
                rows.append(r)
        md.append(make_tbl(rows, "Euler-50 Standard FID-Protocol CFG=1.5 Validation at ~2.5× (40 NFE)"))

    md.append("### Interleaved Steady-State GPU Wall-Clock Latency & Peak VRAM (RTX 5060 8GB, ~2.5× / 40 NFE)\n")
    md.append("| Batch | Method | Eff. NFE | Eff. Speedup | Latency (s/img) | Wall Speedup | Cache (MiB/img) | Peak VRAM (GiB) |")
    md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in latency_rows:
        nm = pretty.get(r["method"], r["method"])
        b = "**" if r["method"] == "democache" else ""
        cm = r["cache_mib_per_sample"]
        cm_str = f"{cm:.3f}" if cm < 1.0 else f"{cm:.2f}"
        md.append(
            f"| {r['batch_size']} | {b}{nm}{b} | {r['mean_eff_nfe']:.1f} | {r['eff_speedup']:.2f}× | "
            f"{b}{r['sec_per_img']:.3f}{b} | {b}{r['wall_speedup']:.2f}×{b} | {cm_str} | {r['peak_vram_gib']:.3f} |"
        )
    md.append("")
    out_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Exported unified SOTA tables to {out_path}")


def main() -> None:
    latency_only = "--latency-only" in sys.argv
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_dir = ROOT / "outputs" / "results"
    cal_dir = ROOT / "outputs" / "calibration"
    res_dir.mkdir(parents=True, exist_ok=True)
    cal_dir.mkdir(parents=True, exist_ok=True)

    model = load_sit_xl_2(ROOT / "models" / "SiT-XL-2-256.pt", device=device, dtype=torch.bfloat16)
    vae = None if latency_only else SDVAEWrapper("stabilityai/sd-vae-ft-ema", device=device, dtype=torch.float16)
    lpips_fn = None if latency_only else LPIPSMetric(net="alex", device=device)

    # 1. Load or compute official calibrations (TeaCache 16-sample, MagCache 1-sample 2-stream, SenCache 16-sample)
    tea_cal_path = cal_dir / "teacache_sit_xl2_cfg4.0_steps50.pt"
    mag_cal_path = cal_dir / "magcache_2stream_sit_xl2_cfg4.0_steps50.pt"
    sen_cal_path = cal_dir / "sencache_official_sit_xl2_cfg4.0_steps50.pt"

    if tea_cal_path.exists():
        tea_cal = torch.load(tea_cal_path, map_location="cpu", weights_only=False)
    else:
        tea_cal = calibrate_teacache(
            model, num_samples=16, batch_size=8, num_steps=50, cfg_scale=4.0, seed=12345, device=device
        )
        torch.save(tea_cal, tea_cal_path)

    if mag_cal_path.exists():
        mag_cal = torch.load(mag_cal_path, map_location="cpu", weights_only=False)
    else:
        mag_cal = calibrate_magcache(model, num_steps=50, cfg_scale=4.0, seed=12345, device=device)
        torch.save(mag_cal, mag_cal_path)

    if sen_cal_path.exists():
        sen_cal = torch.load(sen_cal_path, map_location="cpu", weights_only=False)
    else:
        sen_cal = calibrate_sencache_official(
            model, num_samples=16, batch_size=8, num_steps=50, cfg_scale=4.0, seed=12345, device=device
        )
        torch.save(sen_cal, sen_cal_path)

    cal_info = {
        "full": 0, "reduced": 0, "static_w10": 0, "fixed_taylor_w10": 0,
        "taylorseer_o1": 0, "taylorseer_o2": 0, "dicache": 0, "hicache_o2": 0,
        "democache": 0, "democache_w3": 0,
        "teacache": int(tea_cal["cal_nfe"]),
        "magcache": int(mag_cal["cal_nfe"]),
        "sencache_official": int(sen_cal["cal_nfe"]),
    }

    if latency_only:
        with open(res_dir / "sota_euler50_cfg4.0.json", "r", encoding="utf-8") as f:
            euler_loaded = json.load(f)
        with open(res_dir / "sota_heun25_cfg4.0.json", "r", encoding="utf-8") as f:
            heun_loaded = json.load(f)
        cfg15_path = res_dir / "sota_euler50_cfg1.5.json"
        cfg15_records = json.load(open(cfg15_path, "r", encoding="utf-8"))["records"] if cfg15_path.exists() else []
        matched_euler_params = euler_loaded["matched_params"]
        euler_records = euler_loaded["records"]
        heun_records = heun_loaded["records"]
        _run_part_c_and_export(
            model, tea_cal, mag_cal, sen_cal, matched_euler_params,
            euler_records, heun_records, cfg15_records, cal_info, res_dir, device,
        )
        return

    z64, y64 = make_eval_dataset(64, seed=2026)
    probe_z, probe_y = make_eval_dataset(8, seed=9999)

    # =========================================================================
    # PART A: Euler-50 Benchmark (N=64, seed=2026, CFG=4.0, Official cal_type W=10)
    # Exact NFE regimes: 48.0 NFE (2.08x), 40.0 NFE (2.50x), 32.0 NFE (3.12x)
    # =========================================================================
    print("\n================ PART A: Euler-50 (N=64, W=10 Unified, 6 Top-Venue Baselines) ================")
    ref_out = run_batched(
        z64, y64,
        lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), 50, 4.0, "euler", device, 0),
        batch_size=8,
    )
    ref_lat = ref_out["latents"]
    ref_img = vae.decode(ref_lat, batch_size=8)
    ref_nfe = 100.0
    ref_elapsed = float(ref_out["elapsed_sec"])

    euler_records: List[Dict] = []
    matched_euler_params: Dict[str, Dict[str, float]] = {}

    def _record_euler(method: str, setting: str, sp_target: float, out: Dict) -> Dict:
        rec = score_run(out, ref_lat, ref_img, ref_nfe, ref_elapsed, vae, lpips_fn, device=device)
        rec.update({"method": method, "setting": setting, "target_speedup": sp_target})
        euler_records.append(rec)
        print(
            f"  {method:18s} ({setting:12s}): FullNFE={rec['mean_nfe']:5.1f} EffNFE={rec['mean_eff_nfe']:5.1f} "
            f"({rec['eff_speedup']:.2f}x) | LPIPS={rec['lpips']:.4f} PSNR={rec['psnr']:.2f} "
            f"SSIM={rec['ssim']:.4f} LatRMSE={rec['latent_rmse']:.4f} | Cache={rec['cache_mib']:.3f}MiB"
        )
        return rec

    _record_euler("full", "steps=50", 1.0, ref_out)

    # Fixed-schedule baselines aligned to exact 48.0 / 40.0 / 32.0 NFE under official cal_type stride
    for n_st, sp_t in [(24, 2.08), (20, 2.50), (16, 3.12)]:
        out = run_batched(
            z64, y64,
            lambda zb, yb, ns=n_st: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), ns, 4.0, "euler", device, 0),
        )
        _record_euler("reduced", f"steps={n_st}", sp_t, out)

    for inter, sp_t in [(3, 2.08), (4, 2.50), (7, 3.12)]:
        out_st = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: _wrap_policy_run(
                model, zb, yb, lambda: StaticPeriodicPolicy(interval=iv, warmup_steps=10, cooldown_steps=1),
                50, 4.0, "euler", device, 16384,
            ),
        )
        _record_euler("static_w10", f"N={inter},W=10", sp_t, out_st)

        out_ft = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: _wrap_policy_run(
                model, zb, yb, lambda: FixedTaylorPolicy(interval=iv, warmup_steps=10, cooldown_steps=1),
                50, 4.0, "euler", device, 32768,
            ),
        )
        _record_euler("fixed_taylor_w10", f"N={inter},W=10", sp_t, out_ft)

        out_ts1 = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: sample_taylorseer_block(
                model, zb, yb, interval=iv, max_order=1, num_steps=50, cfg_scale=4.0,
                solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            ),
        )
        _record_euler("taylorseer_o1", f"N={inter},O=1", sp_t, out_ts1)

        out_ts2 = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: sample_taylorseer_block(
                model, zb, yb, interval=iv, max_order=2, num_steps=50, cfg_scale=4.0,
                solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            ),
        )
        _record_euler("taylorseer_o2", f"N={inter},O=2", sp_t, out_ts2)

        # Official HiCache default hicache_scale = 0.5 (fenglang918/HiCache cache_init.py)
        out_hc = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: sample_hicache_block(
                model, zb, yb, interval=iv, max_order=2, hicache_scale=0.5,
                num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10,
                cooldown_steps=1, device=device,
            ),
        )
        _record_euler("hicache_o2", f"N={inter},O=2,s=.5", sp_t, out_hc)

    # Adaptive top-venue baselines + DemoCache (bisected cleanly on probe_z/probe_y to exact 48 / 40 / 32 Eff. NFE)
    adaptive_euler_specs = [
        (
            "teacache", [(2.08, 48.0), (2.50, 40.0), (3.12, 32.0)], 0.08, 0.80,
            lambda thr, sp_t: (lambda zb, yb, t=thr: sample_teacache(
                model, zb, yb, tea_cal=tea_cal, thresh=t, num_steps=50, cfg_scale=4.0,
                solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "magcache", [(2.08, 48.0), (2.50, 40.0), (3.12, 32.0)], 0.05, 1.00,
            # Official MagCache K in [2..6] for 2.1x/2.5x; K=8 needed only at 3.12x (32 NFE under W=10)
            lambda thr, sp_t: (lambda zb, yb, t=thr, kmax=(6 if sp_t < 2.8 else 8): sample_magcache(
                model, zb, yb, mag_ratios=mag_cal["mag_ratios_cond"],
                mag_ratios_uncond=mag_cal["mag_ratios_uncond"],
                thresh=t, max_skips_K=kmax, num_steps=50, cfg_scale=4.0,
                solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "dicache", [(2.08, 48.0), (2.50, 40.0), (3.12, 32.0)], 0.04, 0.50,
            lambda thr, sp_t: (lambda zb, yb, t=thr: sample_dicache(
                model, zb, yb, thresh=t, probe_depth=1, gamma_max=1.5,
                num_steps=50, cfg_scale=4.0, solver="euler",
                warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "sencache_official", [(2.08, 48.0), (2.50, 40.0), (3.12, 32.0)], 5.0, 60.0,
            lambda thr, sp_t: (lambda zb, yb, t=thr: sample_sencache_official(
                model, zb, yb, sen_cal=sen_cal, thresh=t, max_skips_K=10,
                num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "democache_w3", [(2.50, 40.0)], 0.05, 1.20,
            lambda thr, sp_t: (lambda zb, yb, t=thr: _wrap_policy_run(
                model, zb, yb, lambda: DemoCachePolicy(tau=t, online=True, ema_beta=0.5, warmup_steps=3, cooldown_steps=1),
                50, 4.0, "euler", device, 32768,
            )),
        ),
        (
            "democache", [(2.08, 48.0), (2.50, 40.0), (3.12, 32.0)], 0.05, 1.50,
            lambda thr, sp_t: (lambda zb, yb, t=thr: _wrap_policy_run(
                model, zb, yb, lambda: DemoCachePolicy(tau=t, online=True, ema_beta=0.5, warmup_steps=10, cooldown_steps=1),
                50, 4.0, "euler", device, 32768,
            )),
        ),
    ]

    for m_name, sp_pairs, lo_init, hi_init, make_r in adaptive_euler_specs:
        print(f"\n--- Euler-50 Adaptive: {m_name} ---")
        matched_euler_params[m_name] = {}
        cur_lo = lo_init
        for sp, target_nfe in sp_pairs:
            thr = bisect_threshold(
                probe_z, probe_y, lambda t, s=sp: make_r(t, s), target_nfe,
                lo=cur_lo, hi=max(hi_init, cur_lo * 2.5), max_iters=10,
            )
            cur_lo = thr
            matched_euler_params[m_name][f"{sp:.2f}"] = thr
            out = run_batched(z64, y64, make_r(thr, sp), batch_size=8)
            _record_euler(m_name, f"thr={thr:.4f}", sp, out)

    with open(res_dir / "sota_euler50_cfg4.0.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "matched_params": matched_euler_params,
                "cal_info": cal_info,
                "teacache_r2": {"cond": tea_cal["r2_cond"], "uncond": tea_cal["r2_uncond"]},
                "records": euler_records,
            },
            f,
            indent=2,
        )

    # =========================================================================
    # PART B: Heun-25 Zero-Recalibration Solver Transfer (N=64, seed=2026)
    # Exact NFE regimes: 46.0 NFE (2.13x), 36.0 NFE (2.72x)
    # =========================================================================
    print("\n================ PART B: Heun-25 Transfer (N=64, 98 NFE) ================")
    heun_ref = run_batched(
        z64, y64,
        lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), 25, 4.0, "heun", device, 0),
        batch_size=8,
    )
    h_ref_lat = heun_ref["latents"]
    h_ref_img = vae.decode(h_ref_lat, batch_size=8)
    h_ref_nfe = 98.0
    h_ref_elapsed = float(heun_ref["elapsed_sec"])

    heun_records: List[Dict] = []
    matched_heun_params: Dict[str, Dict[str, float]] = {}

    def _record_heun(method: str, setting: str, sp_target: float, out: Dict) -> Dict:
        rec = score_run(out, h_ref_lat, h_ref_img, h_ref_nfe, h_ref_elapsed, vae, lpips_fn, device=device)
        rec.update({"method": method, "setting": setting, "target_speedup": sp_target})
        heun_records.append(rec)
        print(
            f"  [Heun] {method:18s} ({setting:12s}): FullNFE={rec['mean_nfe']:5.1f} EffNFE={rec['mean_eff_nfe']:5.1f} "
            f"({rec['eff_speedup']:.2f}x) | LPIPS={rec['lpips']:.4f} PSNR={rec['psnr']:.2f} "
            f"SSIM={rec['ssim']:.4f} LatRMSE={rec['latent_rmse']:.4f}"
        )
        return rec

    _record_heun("full", "steps=25", 1.0, heun_ref)

    for n_st, sp_t in [(12, 2.13), (9, 2.72)]:
        out = run_batched(
            z64, y64,
            lambda zb, yb, ns=n_st: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), ns, 4.0, "heun", device, 0),
        )
        _record_heun("reduced", f"steps={n_st}", sp_t, out)

    for inter, sp_t in [(3, 2.13), (5, 2.72)]:
        out_st = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: _wrap_policy_run(
                model, zb, yb, lambda: StaticPeriodicPolicy(interval=iv, warmup_steps=10, cooldown_steps=1),
                25, 4.0, "heun", device, 16384,
            ),
        )
        _record_heun("static_w10", f"N={inter},W=10", sp_t, out_st)

        out_ft = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: _wrap_policy_run(
                model, zb, yb, lambda: FixedTaylorPolicy(interval=iv, warmup_steps=10, cooldown_steps=1),
                25, 4.0, "heun", device, 32768,
            ),
        )
        _record_heun("fixed_taylor_w10", f"N={inter},W=10", sp_t, out_ft)

        out_ts = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: sample_taylorseer_block(
                model, zb, yb, interval=iv, max_order=1, num_steps=25, cfg_scale=4.0,
                solver="heun", warmup_steps=10, cooldown_steps=1, device=device,
            ),
        )
        _record_heun("taylorseer_o1", f"N={inter},O=1", sp_t, out_ts)

        out_hc = run_batched(
            z64, y64,
            lambda zb, yb, iv=inter: sample_hicache_block(
                model, zb, yb, interval=iv, max_order=2, hicache_scale=0.5,
                num_steps=25, cfg_scale=4.0, solver="heun", warmup_steps=10,
                cooldown_steps=1, device=device,
            ),
        )
        _record_heun("hicache_o2", f"N={inter},O=2,s=.5", sp_t, out_hc)

    adaptive_heun_specs = [
        (
            "teacache", [(2.13, 46.0), (2.72, 36.0)], 0.08, 0.80,
            lambda thr: (lambda zb, yb, t=thr: sample_teacache(
                model, zb, yb, tea_cal=tea_cal, thresh=t, num_steps=25, cfg_scale=4.0,
                solver="heun", warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "magcache", [(2.13, 46.0), (2.72, 36.0)], 0.05, 1.00,
            lambda thr: (lambda zb, yb, t=thr: sample_magcache(
                model, zb, yb, mag_ratios=mag_cal["mag_ratios_cond"],
                mag_ratios_uncond=mag_cal["mag_ratios_uncond"],
                thresh=t, max_skips_K=6, num_steps=25, cfg_scale=4.0,
                solver="heun", warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "dicache", [(2.13, 46.0), (2.72, 36.0)], 0.04, 0.50,
            lambda thr: (lambda zb, yb, t=thr: sample_dicache(
                model, zb, yb, thresh=t, probe_depth=1, gamma_max=1.5,
                num_steps=25, cfg_scale=4.0, solver="heun",
                warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "sencache_official", [(2.13, 46.0), (2.72, 36.0)], 5.0, 60.0,
            lambda thr: (lambda zb, yb, t=thr: sample_sencache_official(
                model, zb, yb, sen_cal=sen_cal, thresh=t, max_skips_K=10,
                num_steps=25, cfg_scale=4.0, solver="heun", warmup_steps=10, cooldown_steps=1, device=device,
            )),
        ),
        (
            "democache", [(2.13, 46.0), (2.72, 36.0)], 0.05, 1.50,
            lambda thr: (lambda zb, yb, t=thr: _wrap_policy_run(
                model, zb, yb, lambda: DemoCachePolicy(tau=t, online=True, ema_beta=0.5, warmup_steps=10, cooldown_steps=1),
                25, 4.0, "heun", device, 32768,
            )),
        ),
    ]

    for m_name, sp_pairs, lo_init, hi_init, make_r in adaptive_heun_specs:
        print(f"\n--- Heun-25 Adaptive: {m_name} ---")
        matched_heun_params[m_name] = {}
        cur_lo = lo_init
        for sp, target_nfe in sp_pairs:
            thr = bisect_threshold(
                probe_z, probe_y, make_r, target_nfe,
                lo=cur_lo, hi=max(hi_init, cur_lo * 2.5), max_iters=10,
            )
            cur_lo = thr
            matched_heun_params[m_name][f"{sp:.2f}"] = thr
            out = run_batched(z64, y64, make_r(thr), batch_size=8)
            _record_heun(m_name, f"thr={thr:.4f}", sp, out)

    with open(res_dir / "sota_heun25_cfg4.0.json", "w", encoding="utf-8") as f:
        json.dump({"matched_params": matched_heun_params, "cal_info": cal_info, "records": heun_records}, f, indent=2)

    # =========================================================================
    # PART D: Standard FID-Protocol CFG=1.5 Validation (Euler-50, N=64, ~2.50x / 40 NFE)
    # =========================================================================
    print("\n================ PART D: Euler-50 CFG=1.5 Validation (N=64, ~2.50x / 40 NFE) ================")
    tea_cal_15_path = cal_dir / "teacache_sit_xl2_cfg1.5_steps50.pt"
    mag_cal_15_path = cal_dir / "magcache_2stream_sit_xl2_cfg1.5_steps50.pt"
    sen_cal_15_path = cal_dir / "sencache_official_sit_xl2_cfg1.5_steps50.pt"

    tea_cal_15 = (
        torch.load(tea_cal_15_path, map_location="cpu", weights_only=False)
        if tea_cal_15_path.exists()
        else calibrate_teacache(model, num_samples=16, batch_size=8, num_steps=50, cfg_scale=1.5, seed=12345, device=device)
    )
    torch.save(tea_cal_15, tea_cal_15_path)

    mag_cal_15 = (
        torch.load(mag_cal_15_path, map_location="cpu", weights_only=False)
        if mag_cal_15_path.exists()
        else calibrate_magcache(model, num_steps=50, cfg_scale=1.5, seed=12345, device=device)
    )
    torch.save(mag_cal_15, mag_cal_15_path)

    sen_cal_15 = (
        torch.load(sen_cal_15_path, map_location="cpu", weights_only=False)
        if sen_cal_15_path.exists()
        else calibrate_sencache_official(model, num_samples=16, batch_size=8, num_steps=50, cfg_scale=1.5, seed=12345, device=device)
    )
    torch.save(sen_cal_15, sen_cal_15_path)

    c15_ref = run_batched(
        z64, y64,
        lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), 50, 1.5, "euler", device, 0),
        batch_size=8,
    )
    c15_ref_lat = c15_ref["latents"]
    c15_ref_img = vae.decode(c15_ref_lat, batch_size=8)
    c15_ref_elapsed = float(c15_ref["elapsed_sec"])

    cfg15_records: List[Dict] = []
    matched_cfg15_params: Dict[str, Dict[str, float]] = {}

    def _record_c15(method: str, setting: str, sp_target: float, out: Dict) -> Dict:
        rec = score_run(out, c15_ref_lat, c15_ref_img, 100.0, c15_ref_elapsed, vae, lpips_fn, device=device)
        rec.update({"method": method, "setting": setting, "target_speedup": sp_target})
        cfg15_records.append(rec)
        print(
            f"  [CFG=1.5] {method:18s} ({setting:12s}): EffNFE={rec['mean_eff_nfe']:5.1f} "
            f"({rec['eff_speedup']:.2f}x) | LPIPS={rec['lpips']:.4f} PSNR={rec['psnr']:.2f} "
            f"SSIM={rec['ssim']:.4f} LatRMSE={rec['latent_rmse']:.4f}"
        )
        return rec

    _record_c15("full", "steps=50", 1.0, c15_ref)
    _record_c15(
        "reduced", "steps=20", 2.50,
        run_batched(z64, y64, lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), 20, 1.5, "euler", device, 0)),
    )
    _record_c15(
        "static_w10", "N=4,W=10", 2.50,
        run_batched(z64, y64, lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: StaticPeriodicPolicy(4, 10, 1), 50, 1.5, "euler", device, 16384)),
    )
    _record_c15(
        "fixed_taylor_w10", "N=4,W=10", 2.50,
        run_batched(z64, y64, lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: FixedTaylorPolicy(4, 10, 1), 50, 1.5, "euler", device, 32768)),
    )
    _record_c15(
        "taylorseer_o1", "N=4,O=1", 2.50,
        run_batched(z64, y64, lambda zb, yb: sample_taylorseer_block(model, zb, yb, 4, 1, 50, 1.5, "euler", 10, 1, device=device)),
    )
    _record_c15(
        "hicache_o2", "N=4,O=2,s=.5", 2.50,
        run_batched(z64, y64, lambda zb, yb: sample_hicache_block(model, zb, yb, 4, 2, 0.5, 50, 1.5, "euler", 10, 1, device=device)),
    )

    adaptive_c15_specs = [
        ("teacache", 0.08, 0.80, lambda thr: (lambda zb, yb, t=thr: sample_teacache(model, zb, yb, tea_cal=tea_cal_15, thresh=t, num_steps=50, cfg_scale=1.5, solver="euler", warmup_steps=10, cooldown_steps=1, device=device))),
        ("magcache", 0.05, 1.00, lambda thr: (lambda zb, yb, t=thr: sample_magcache(model, zb, yb, mag_ratios=mag_cal_15["mag_ratios_cond"], mag_ratios_uncond=mag_cal_15["mag_ratios_uncond"], thresh=t, max_skips_K=6, num_steps=50, cfg_scale=1.5, solver="euler", warmup_steps=10, cooldown_steps=1, device=device))),
        ("dicache", 0.04, 0.50, lambda thr: (lambda zb, yb, t=thr: sample_dicache(model, zb, yb, thresh=t, probe_depth=1, gamma_max=1.5, num_steps=50, cfg_scale=1.5, solver="euler", warmup_steps=10, cooldown_steps=1, device=device))),
        ("sencache_official", 5.0, 60.0, lambda thr: (lambda zb, yb, t=thr: sample_sencache_official(model, zb, yb, sen_cal=sen_cal_15, thresh=t, max_skips_K=10, num_steps=50, cfg_scale=1.5, solver="euler", warmup_steps=10, cooldown_steps=1, device=device))),
        ("democache", 0.05, 1.50, lambda thr: (lambda zb, yb, t=thr: _wrap_policy_run(model, zb, yb, lambda: DemoCachePolicy(tau=t, online=True, ema_beta=0.5, warmup_steps=10, cooldown_steps=1), 50, 1.5, "euler", device, 32768))),
    ]
    for m_name, lo_init, hi_init, make_r in adaptive_c15_specs:
        thr = bisect_threshold(probe_z, probe_y, make_r, 40.0, lo=lo_init, hi=hi_init, max_iters=10)
        matched_cfg15_params[m_name] = {"2.50": thr}
        out = run_batched(z64, y64, make_r(thr), batch_size=8)
        _record_c15(m_name, f"thr={thr:.4f}", 2.50, out)

    with open(res_dir / "sota_euler50_cfg1.5.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "matched_params": matched_cfg15_params,
                "cal_info": cal_info,
                "teacache_r2": {"cond": tea_cal_15["r2_cond"], "uncond": tea_cal_15["r2_uncond"]},
                "records": cfg15_records,
            },
            f,
            indent=2,
        )

    del vae, lpips_fn, ref_img, h_ref_img, c15_ref_img
    _run_part_c_and_export(
        model, tea_cal, mag_cal, sen_cal, matched_euler_params,
        euler_records, heun_records, cfg15_records, cal_info, res_dir, device,
    )


def _run_part_c_and_export(
    model,
    tea_cal,
    mag_cal,
    sen_cal,
    matched_euler_params: Dict,
    euler_records: List[Dict],
    heun_records: List[Dict],
    cfg15_records: List[Dict],
    cal_info: Dict,
    res_dir: Path,
    device: str,
) -> None:
    # =========================================================================
    # PART C: Interleaved GPU Wall-Clock Latency & Peak VRAM at ~2.50x (40 NFE)
    # =========================================================================
    print("\n================ PART C: Interleaved Latency & VRAM (~2.50x / 40 NFE) ================")
    gc.collect()
    torch.cuda.empty_cache()

    lat_configs = [
        ("full", "steps=50", lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), 50, 4.0, "euler", device, 0)),
        ("reduced", "steps=20", lambda zb, yb: _wrap_policy_run(model, zb, yb, lambda: FullPolicy(), 20, 4.0, "euler", device, 0)),
        ("fixed_taylor_w10", "N=4,W=10", lambda zb, yb: _wrap_policy_run(
            model, zb, yb, lambda: FixedTaylorPolicy(interval=4, warmup_steps=10, cooldown_steps=1), 50, 4.0, "euler", device, 32768
        )),
        ("teacache", "~2.5x", lambda zb, yb: sample_teacache(
            model, zb, yb, tea_cal=tea_cal, thresh=matched_euler_params["teacache"]["2.50"],
            num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device
        )),
        ("taylorseer_o1", "N=4,O=1", lambda zb, yb: sample_taylorseer_block(
            model, zb, yb, interval=4, max_order=1, num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device
        )),
        ("magcache", "~2.5x", lambda zb, yb: sample_magcache(
            model, zb, yb, mag_ratios=mag_cal["mag_ratios_cond"],
            mag_ratios_uncond=mag_cal["mag_ratios_uncond"],
            thresh=matched_euler_params["magcache"]["2.50"],
            max_skips_K=6, num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device
        )),
        ("dicache", "~2.5x,d=1", lambda zb, yb: sample_dicache(
            model, zb, yb, thresh=matched_euler_params["dicache"]["2.50"],
            probe_depth=1, gamma_max=1.5, num_steps=50, cfg_scale=4.0, solver="euler",
            warmup_steps=10, cooldown_steps=1, device=device
        )),
        ("hicache_o2", "N=4,O=2,s=.5", lambda zb, yb: sample_hicache_block(
            model, zb, yb, interval=4, max_order=2, hicache_scale=0.5,
            num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device
        )),
        ("sencache_official", "~2.5x", lambda zb, yb: sample_sencache_official(
            model, zb, yb, sen_cal=sen_cal, thresh=matched_euler_params["sencache_official"]["2.50"],
            max_skips_K=10, num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device
        )),
        ("democache", "~2.5x,W=10", lambda zb, yb: _wrap_policy_run(
            model, zb, yb, lambda: DemoCachePolicy(tau=matched_euler_params["democache"]["2.50"], online=True, ema_beta=0.5, warmup_steps=10, cooldown_steps=1),
            50, 4.0, "euler", device, 32768
        )),
    ]

    latency_rows = run_latency_and_vram_bench(model, lat_configs, device=device)

    with open(res_dir / "sota_latency_mem.json", "w", encoding="utf-8") as f:
        json.dump(latency_rows, f, indent=2)

    # Export CSVs + Clean Markdown Tables
    csv_fields = [
        "method", "setting", "target_speedup", "mean_nfe", "std_nfe", "mean_eff_nfe",
        "mean_checks", "eff_speedup", "cache_mib", "psnr", "psnr_std", "ssim", "ssim_std",
        "lpips", "lpips_std", "latent_rmse", "latent_rel_l2",
    ]
    for fname, recs in [
        ("sota_euler50_cfg4.0.csv", euler_records),
        ("sota_heun25_cfg4.0.csv", heun_records),
        ("sota_euler50_cfg1.5.csv", cfg15_records),
    ]:
        if recs:
            with open(res_dir / fname, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(recs)

    export_sota_markdown(
        euler_records=euler_records,
        heun_records=heun_records,
        cfg15_records=cfg15_records,
        latency_rows=latency_rows,
        cal_info=cal_info,
        out_path=res_dir / "sota_tables.md",
    )
    print("\nALL unified top-venue SOTA benchmark experiments completed cleanly!")


if __name__ == "__main__":
    main()
