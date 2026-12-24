"""
Generate all publication-quality multi-baseline figures for the DemoCache paper
comparing 6 top-venue (2025-2026) caching baselines on SiT-XL/2:
  - fig2_pareto_democache_euler50.png      : Euler-50 (N=64, W=10) 9-method Pareto curves
  - fig5_visual_compare_2.5x_democache.png : 8-class x 8-method qualitative grid at ~2.5x
  - fig5_visual_compare_3.1x_democache.png : 8-class x 8-method qualitative grid at ~3.1x
  - fig6_pareto_democache_heun25.png       : Heun-25 zero-recalibration transfer Pareto curves
  - fig7_system_tradeoff_democache.png     : Fidelity vs. real GPU wall speedup + Peak VRAM / cache footprint
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from caching.policies import FullPolicy, DemoCachePolicy
from caching.samplers import sample_ode
from caching.sota_baselines import (
    sample_dicache,
    sample_hicache_block,
    sample_magcache,
    sample_sencache_official,
    sample_taylorseer_block,
    sample_teacache,
)
from eval.plots import _apply_paper_style, plot_visual_comparison
from models import SDVAEWrapper, load_sit_xl_2

SHOWCASE_CLASSES = [207, 360, 387, 974, 88, 979, 417, 279]
SHOWCASE_SHORT = [
    "Golden Retriever",
    "Otter",
    "Red Panda",
    "Geyser",
    "Macaw",
    "Valley",
    "Balloon",
    "Arctic Fox",
]

SOTA_STYLES = {
    "reduced":           {"label": "Reduced Steps",        "color": "#8c8c8c", "marker": "s", "ls": ":",  "lw": 1.6, "ms": 5.3},
    "fixed_taylor_w10":  {"label": "Fixed Linear Extrap.", "color": "#9467bd", "marker": "D", "ls": "-.", "lw": 1.8, "ms": 5.6},
    "teacache":          {"label": "TeaCache",             "color": "#e377c2", "marker": "p", "ls": "-.", "lw": 1.9, "ms": 6.4},
    "taylorseer_o1":     {"label": "TaylorSeer (O=1)",     "color": "#8c564b", "marker": "^", "ls": "--", "lw": 1.9, "ms": 6.2},
    "magcache":          {"label": "MagCache",             "color": "#17becf", "marker": "v", "ls": "--", "lw": 1.9, "ms": 6.2},
    "dicache":           {"label": "DiCache (d=1)",        "color": "#ff7f0e", "marker": "P", "ls": "-.", "lw": 1.9, "ms": 6.4},
    "hicache_o2":        {"label": "HiCache (O=2)",        "color": "#2ca02c", "marker": "X", "ls": "--", "lw": 2.0, "ms": 6.6},
    "sencache_official": {"label": "SenCache",             "color": "#1f77b4", "marker": "o", "ls": "--", "lw": 2.0, "ms": 6.2},
    "democache":         {"label": "DemoCache",            "color": "#d62728", "marker": "*", "ls": "-",  "lw": 2.7, "ms": 10.4},
}


def plot_sota_pareto(
    records: List[Dict],
    methods: List[str],
    save_path: Path,
    solver_name: str,
) -> None:
    _apply_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.55))
    metrics = [
        ("lpips", "LPIPS (↓ better)", "Perceptual Fidelity"),
        ("psnr", "PSNR [dB] (↑ better)", "Pixel Fidelity"),
        ("ssim", "SSIM (↑ better)", "Structural Fidelity"),
    ]

    for m in methods:
        pts = sorted([r for r in records if r["method"] == m], key=lambda d: d["eff_speedup"])
        if not pts:
            continue
        st = SOTA_STYLES[m]
        xs = [p["eff_speedup"] for p in pts]
        zorder = 10 if m == "democache" else 4
        for ax, (k, ylabel, title) in zip(axes, metrics):
            ys = [p[k] for p in pts]
            ax.plot(
                xs, ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                markersize=st["ms"],
                zorder=zorder,
            )
            ax.set_xlabel("Effective Speedup (Full NFE / Effective NFE)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title} ({solver_name})")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.5, 1.15),
        frameon=True,
        facecolor="white",
        fontsize=8.9,
        columnspacing=1.1,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_system_tradeoff(
    euler_records: List[Dict],
    latency_rows: List[Dict],
    save_path: Path,
) -> None:
    """2-panel system-level comparison at ~2.5x speedup (batch_size=8, RTX 5060 8 GB)."""
    _apply_paper_style()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.0, 4.55))

    lat_b8 = {r["method"]: r for r in latency_rows if r["batch_size"] == 8}

    def closest_25(m: str):
        cands = [r for r in euler_records if r["method"] == m]
        return min(cands, key=lambda d: abs(d["eff_speedup"] - 2.5)) if cands else None

    plot_methods = [
        ("reduced",           "Reduced-20",                (-6, 12)),
        ("fixed_taylor_w10",  "Fixed Linear\nExtrap.",     (12, 10)),
        ("teacache",          "TeaCache",                  (-8, -16)),
        ("taylorseer_o1",     "TaylorSeer\n(126 MiB)",     (0, -28)),
        ("magcache",          "MagCache",                  (2, -16)),
        ("dicache",           "DiCache\n(5.6 MiB)",        (0, -26)),
        ("hicache_o2",        "HiCache\n(189 MiB)",        (8, -28)),
        ("sencache_official", "SenCache",                  (-12, 11)),
        ("democache",         "DemoCache\n(0.03 MiB)",     (0, 12)),
    ]

    # Panel (a): Real Wall-Clock Speedup (x) vs. LPIPS (y, inverted so UP = better)
    for m, short_lbl, offset in plot_methods:
        if m not in lat_b8:
            continue
        er = closest_25(m)
        if er is None:
            continue
        lr = lat_b8[m]
        st = SOTA_STYLES.get(m, {"color": "#666666", "marker": "o"})
        x_val = lr["wall_speedup"]
        y_val = er["lpips"]
        size = 240 if m == "democache" else (120 if lr["cache_mib_per_sample"] > 50 else 95)
        scatter_kw = {"edgecolors": "black", "linewidths": 0.9} if m == "democache" else {}
        ax0.scatter(
            [x_val], [y_val],
            color=st["color"],
            marker=st["marker"],
            s=size,
            zorder=10 if m == "democache" else 5,
            **scatter_kw,
        )
        weight = "bold" if m == "democache" else "normal"
        col_t = "#b30000" if m == "democache" else "#222222"
        ax0.annotate(
            short_lbl,
            (x_val, y_val),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.3,
            fontweight=weight,
            color=col_t,
            ha="center",
        )

    ax0.set_xlim(1.20, 3.00)
    ax0.set_ylim(0.018, 0.215)
    ax0.invert_yaxis()
    ax0.set_xlabel("Measured GPU Wall-Clock Speedup (batch=8, ↑ better)")
    ax0.set_ylabel("LPIPS (inverted axis: ↑ better)")
    ax0.set_title("(a) Fidelity vs. Real GPU Speedup at ~2.5× Effective NFE")
    ax0.annotate(
        "Better (faster + sharper) ↗",
        xy=(0.97, 0.96), xycoords="axes fraction",
        ha="right", va="top", fontsize=8.8, style="italic", color="#444444",
    )

    # Panel (b): Peak GPU VRAM (GiB) at batch_size=8 with cache MiB/img labels
    bar_methods = [
        ("full",              "Full\nODE"),
        ("democache",         "DemoCache\n(Ours)"),
        ("magcache",          "Mag\nCache"),
        ("sencache_official", "Sen\nCache"),
        ("teacache",          "Tea\nCache"),
        ("dicache",           "Di\nCache"),
        ("taylorseer_o1",     "TaylorSeer\n(O=1)"),
        ("hicache_o2",        "HiCache\n(O=2)"),
    ]
    xs_b = np.arange(len(bar_methods))
    vrams = [lat_b8[m]["peak_vram_gib"] for m, _ in bar_methods]
    caches = [lat_b8[m]["cache_mib_per_sample"] for m, _ in bar_methods]
    colors = [
        "#8c8c8c" if m == "full"
        else ("#d62728" if m == "democache"
              else ("#2ca02c" if m == "hicache_o2"
                    else ("#8c564b" if m == "taylorseer_o1"
                          else ("#ff7f0e" if m == "dicache" else "#4c78a8"))))
        for m, _ in bar_methods
    ]
    bars = ax1.bar(xs_b, vrams, color=colors, width=0.58, alpha=0.90, edgecolor="#222222", linewidth=0.6)
    ax1.axhline(lat_b8["full"]["peak_vram_gib"], color="#555555", ls=":", lw=1.2)
    for bar, v, c in zip(bars, vrams, caches):
        c_lbl = "0 MiB" if c == 0 else (f"{c:.2f} MiB" if c < 1 else (f"{c:.1f} MiB" if c < 10 else f"{c:.0f} MiB"))
        is_ours = abs(c - 0.0312) < 0.002
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.05,
            f"{v:.2f} GiB\n({c_lbl})",
            ha="center", va="bottom", fontsize=7.2,
            fontweight="bold" if is_ours else "normal",
            color="#b30000" if is_ours else "#222222",
        )
    ax1.set_xticks(xs_b)
    ax1.set_xticklabels([lbl for _, lbl in bar_methods], fontsize=8.3)
    ax1.set_ylim(0, 3.45)
    ax1.set_ylabel("Peak GPU VRAM at batch_size=8 (GiB, ↓ better)")
    ax1.set_title("(b) Peak GPU VRAM & Cache Size per Image")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {save_path}")


@torch.no_grad()
def generate_visual_grids(
    matched_params: Dict[str, Dict[str, float]],
    fig_dir: Path,
    device: str = "cuda",
) -> None:
    model = load_sit_xl_2(ROOT / "models" / "SiT-XL-2-256.pt", device=device, dtype=torch.bfloat16)
    vae = SDVAEWrapper("stabilityai/sd-vae-ft-ema", device=device, dtype=torch.float16)
    cal_dir = ROOT / "outputs" / "calibration"
    tea_cal = torch.load(cal_dir / "teacache_sit_xl2_cfg4.0_steps50.pt", map_location="cpu", weights_only=False)
    mag_cal = torch.load(cal_dir / "magcache_2stream_sit_xl2_cfg4.0_steps50.pt", map_location="cpu", weights_only=False)
    sen_cal = torch.load(cal_dir / "sencache_official_sit_xl2_cfg4.0_steps50.pt", map_location="cpu", weights_only=False)

    gen_vis = torch.Generator(device="cpu").manual_seed(0)
    z_vis = torch.randn((len(SHOWCASE_CLASSES), 4, 32, 32), generator=gen_vis, dtype=torch.float32)
    y_vis = torch.tensor(SHOWCASE_CLASSES, dtype=torch.long)

    ref_res = sample_ode(model, z_vis, y_vis, FullPolicy(), num_steps=50, cfg_scale=4.0, solver="euler", device=device)
    ref_imgs = vae.decode(ref_res.latents, batch_size=8)

    for sp_key, fname_tag, stride_n, mag_k in [("2.50", "2.5x", 4, 6), ("3.12", "3.1x", 7, 8)]:
        imgs_dict = {"full": ref_imgs}
        titles_dict = {"full": "Full-50\n(1.00×)"}

        specs = [
            ("teacache", "TeaCache", lambda k=sp_key: sample_teacache(
                model, z_vis, y_vis, tea_cal=tea_cal,
                thresh=matched_params["teacache"][k],
                num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
            ("magcache", "MagCache", lambda k=sp_key, km=mag_k: sample_magcache(
                model, z_vis, y_vis, mag_ratios=mag_cal["mag_ratios_cond"],
                mag_ratios_uncond=mag_cal["mag_ratios_uncond"],
                thresh=matched_params["magcache"][k], max_skips_K=km,
                num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
            ("taylorseer_o1", "TaylorSeer\n(O=1)", lambda iv=stride_n: sample_taylorseer_block(
                model, z_vis, y_vis, interval=iv, max_order=1, num_steps=50, cfg_scale=4.0,
                solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
            ("dicache", "DiCache\n(d=1)", lambda k=sp_key: sample_dicache(
                model, z_vis, y_vis, thresh=matched_params["dicache"][k],
                probe_depth=1, gamma_max=1.5, num_steps=50, cfg_scale=4.0,
                solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
            ("hicache_o2", "HiCache\n(O=2,σ=.5)", lambda iv=stride_n: sample_hicache_block(
                model, z_vis, y_vis, interval=iv, max_order=2, hicache_scale=0.5,
                num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
            ("sencache_official", "SenCache", lambda k=sp_key: sample_sencache_official(
                model, z_vis, y_vis, sen_cal=sen_cal, thresh=matched_params["sencache_official"][k],
                max_skips_K=10, num_steps=50, cfg_scale=4.0, solver="euler", warmup_steps=10, cooldown_steps=1, device=device,
            )),
            ("democache", "DemoCache\n(Ours)", lambda k=sp_key: sample_ode(
                model, z_vis, y_vis,
                DemoCachePolicy(tau=matched_params["democache"][k], online=True, ema_beta=0.5, warmup_steps=10, cooldown_steps=1),
                num_steps=50, cfg_scale=4.0, solver="euler", device=device,
            )),
        ]

        for m_key, label, fn in specs:
            res = fn()
            imgs_dict[m_key] = vae.decode(res.latents, batch_size=8)
            eff_nfe = float(getattr(res, "eff_nfe_per_sample", res.nfe_per_sample).float().mean().item())
            sp_act = 100.0 / max(eff_nfe, 1e-6)
            sep = " " if "\n" in label else "\n"
            titles_dict[m_key] = f"{label}{sep}({sp_act:.2f}×)"
            print(f"  [Visual {fname_tag}] {m_key:18s}: EffNFE={eff_nfe:.2f} ({sp_act:.2f}x)")

        out_path = fig_dir / f"fig5_visual_compare_{fname_tag}_democache.png"
        plot_visual_comparison(imgs_dict, titles_dict, row_labels=SHOWCASE_SHORT, save_path=out_path)
        print(f"Saved {out_path}")


def main() -> None:
    res_dir = ROOT / "outputs" / "results"
    fig_dir = ROOT / "outputs" / "figures"

    with open(res_dir / "sota_euler50_cfg4.0.json", "r", encoding="utf-8") as f:
        euler_data = json.load(f)
    with open(res_dir / "sota_heun25_cfg4.0.json", "r", encoding="utf-8") as f:
        heun_data = json.load(f)
    with open(res_dir / "sota_latency_mem.json", "r", encoding="utf-8") as f:
        latency_rows = json.load(f)

    plot_methods = [
        "reduced", "fixed_taylor_w10", "teacache", "taylorseer_o1",
        "magcache", "dicache", "hicache_o2", "sencache_official", "democache",
    ]
    plot_sota_pareto(euler_data["records"], plot_methods, fig_dir / "fig2_pareto_democache_euler50.png", "Euler-50")
    plot_sota_pareto(heun_data["records"], plot_methods, fig_dir / "fig6_pareto_democache_heun25.png", "Heun-25")
    plot_system_tradeoff(euler_data["records"], latency_rows, fig_dir / "fig7_system_tradeoff_democache.png")
    if "--plots-only" not in sys.argv:
        generate_visual_grids(euler_data["matched_params"], fig_dir, device="cuda" if torch.cuda.is_available() else "cpu")
    print("All top-venue DemoCache figures generated cleanly!")


if __name__ == "__main__":
    main()
