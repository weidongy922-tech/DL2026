"""
Publication-quality matplotlib plotting helpers for the DemoCache paper & PPT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9.3,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.dpi": 200,
        }
    )


METHOD_STYLES = {
    "reduced": {"label": "Reduced Steps", "color": "#7f7f7f", "marker": "s", "ls": ":"},
    "static": {"label": "Static Periodic (W=10)", "color": "#ff7f0e", "marker": "^", "ls": "--"},
    "fixed_taylor": {"label": "Fixed Linear Extrap. (W=10)", "color": "#9467bd", "marker": "D", "ls": "-."},
    "offline_d2": {"label": "Offline 2nd-Diff (W=3)", "color": "#8c564b", "marker": "v", "ls": "-."},
    "offline_d2_w10": {"label": "Offline 2nd-Diff (W=10)", "color": "#bcbd22", "marker": "<", "ls": "--"},
    "democache_raw": {"label": "Online Residual Raw (W=3)", "color": "#17becf", "marker": "X", "ls": "-."},
    "democache_w3": {"label": "DemoCache (W=3, Minimal Warmup)", "color": "#2ca02c", "marker": "P", "ls": "-", "lw": 2.2, "ms": 7.5},
    "democache": {"label": "DemoCache (Ours, W=10)", "color": "#d62728", "marker": "*", "ls": "-", "lw": 2.6, "ms": 9.8},
}


def plot_motivation_figure(
    t_grid: np.ndarray,
    offline_d2_rel: np.ndarray,
    online_c_traces: np.ndarray,
    sample_labels: List[str],
    save_path: str | Path,
) -> None:
    """
    2-panel motivation figure:
      (a) Offline 1-step 2nd-Diff vs. Online Multi-Step Residual Curvature (mean ± std):
          offline 1-step 2nd-diff inflates near t->1 due to 1/h^2 jitter amplification,
          whereas online multi-step residual captures smooth temporal curvature decay.
      (b) Per-Sample Online Curvature Heterogeneity:
          individual trajectories exhibit large sample-specific curvature differences,
          motivating per-sample online adaptation rather than a static dataset-averaged curve.
    """
    _apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))

    online_c_mean = online_c_traces.mean(axis=0)
    online_c_std = online_c_traces.std(axis=0)

    # Panel (a)
    ax0 = axes[0]
    ax0.plot(t_grid, offline_d2_rel, color="#8c564b", lw=2.2, ls="--", label="Offline 1-step 2nd-Diff (dataset avg)")
    ax0.plot(t_grid, online_c_mean, color="#d62728", lw=2.4, label="Online Multi-Step Residual (mean ± std)")
    ax0.fill_between(
        t_grid,
        np.maximum(0.0, online_c_mean - online_c_std),
        online_c_mean + online_c_std,
        color="#d62728",
        alpha=0.18,
    )
    ax0.set_title("(a) Offline 1-Step 2nd-Diff vs. Online Observed Curvature")
    ax0.set_xlabel(r"Flow Time $t$ ($0$: noise $\rightarrow$ $1$: data)")
    ax0.set_ylabel(r"Normalized Curvature $\hat{c}(t)\,h^2 / \|v(t)\|_2$")
    ax0.legend(frameon=True, facecolor="white", fontsize=9.0, loc="upper right")

    # Panel (b): Select 4 diverse trajectories spanning low-to-high average curvature
    ax1 = axes[1]
    mean_per_sample = online_c_traces[:, 2:25].mean(axis=1)
    order = np.argsort(mean_per_sample)
    pick_idx = [order[0], order[len(order) // 3], order[(2 * len(order)) // 3], order[-1]]
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for idx, col in zip(pick_idx, palette):
        lbl = sample_labels[idx] if idx < len(sample_labels) else f"Sample #{idx}"
        ax1.plot(t_grid, online_c_traces[idx], lw=2.0, color=col, alpha=0.9, label=lbl)
    ax1.plot(t_grid, online_c_mean, color="black", lw=1.6, ls=":", label="Batch Mean (16 samples)")
    ax1.set_title("(b) Per-Sample Online Curvature Heterogeneity")
    ax1.set_xlabel(r"Flow Time $t$ ($0$: noise $\rightarrow$ $1$: data)")
    ax1.set_ylabel(r"Normalized Curvature $\hat{c}_i(t)\,h^2 / \|v_i(t)\|_2$")
    ax1.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper right")

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_curves(
    results: List[Dict],
    methods: List[str],
    save_path: str | Path,
    x_key: str = "nfe_speedup",
    x_label: str = "Effective Speedup (Full NFE / Method NFE)",
    solver_name: str = "",
) -> None:
    """Plot 3-panel Quality vs. Speedup Pareto curves (LPIPS, PSNR, SSIM)."""
    _apply_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    metrics = [
        ("lpips", "LPIPS (↓ better)"),
        ("psnr", "PSNR [dB] (↑ better)"),
        ("ssim", "SSIM (↑ better)"),
    ]

    for method in methods:
        pts = [r for r in results if r["method"] == method]
        if not pts:
            continue
        pts = sorted(pts, key=lambda d: d[x_key])
        style = METHOD_STYLES.get(method, {"label": method, "color": "black", "marker": "o", "ls": "-"})
        xs = [p[x_key] for p in pts]
        lw = style.get("lw", 2.0)
        ms = style.get("ms", 6.5)

        for ax, (m_key, m_label) in zip(axes, metrics):
            ys = [p[m_key] for p in pts]
            ax.plot(
                xs,
                ys,
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["ls"],
                linewidth=lw,
                markersize=ms,
            )
            ax.set_xlabel(x_label)
            ax.set_ylabel(m_label)

    suffix = f" ({solver_name})" if solver_name else ""
    axes[0].set_title(f"Perceptual Fidelity{suffix}")
    axes[1].set_title(f"Pixel Fidelity{suffix}")
    axes[2].set_title(f"Structural Fidelity{suffix}")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(len(labels), 3),
        bbox_to_anchor=(0.5, 1.12),
        frameon=True,
    )
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_warmup_ablation(warmup_rows: List[Dict], save_path: str | Path) -> None:
    """Plot effect of early-stage warmup steps W at matched ~2.5x speedup."""
    _apply_paper_style()
    ws = [r["warmup"] for r in warmup_rows]
    lpips = [r["lpips"] for r in warmup_rows]
    psnr = [r["psnr"] for r in warmup_rows]
    ssim = [r["ssim"] for r in warmup_rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))
    for ax, vals, color, title, ylabel in [
        (axes[0], lpips, "#d62728", "LPIPS vs. Warmup W (↓)", "LPIPS"),
        (axes[1], psnr, "#1f77b4", "PSNR vs. Warmup W (↑)", "PSNR [dB]"),
        (axes[2], ssim, "#2ca02c", "SSIM vs. Warmup W (↑)", "SSIM"),
    ]:
        ax.plot(ws, vals, marker="o", lw=2.3, ms=7, color=color)
        y_min, y_max = min(vals), max(vals)
        y_span = max(y_max - y_min, 1e-6)
        ax.set_ylim(y_min - 0.14 * y_span, y_max + 0.28 * y_span)
        ax.set_xlim(min(ws) - 1.2, max(ws) + 1.2)
        for x, y in zip(ws, vals):
            fmt = f"{y:.4f}" if y < 1.5 else f"{y:.2f}"
            ax.annotate(fmt, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
        ax.set_xticks(ws)
        ax.set_xticklabels([f"W={w}\n({w*2}%)" for w in ws])
        ax.set_xlabel("Early Warmup Steps W (out of 50)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_skip_heatmap(
    skip_map: np.ndarray,
    class_labels: List[str],
    save_path: str | Path,
    title: str = "DemoCache Per-Sample Adaptive Compute Allocation",
) -> None:
    """Visualize per-sample refresh (1) vs cached+extrapolated (0) schedule."""
    _apply_paper_style()
    n_samples, n_steps = skip_map.shape
    fig, (ax_hm, ax_bar) = plt.subplots(
        2, 1, figsize=(12, 4.8), gridspec_kw={"height_ratios": [3.2, 1.2]}, sharex=True
    )

    cmap = matplotlib.colors.ListedColormap(["#e8f4f8", "#1f77b4"])
    ax_hm.imshow(skip_map.astype(int), aspect="auto", cmap=cmap, interpolation="nearest")
    ax_hm.set_yticks(range(n_samples))
    ax_hm.set_yticklabels(class_labels, fontsize=9)
    ax_hm.set_ylabel("Sample (Class)")
    ax_hm.set_title(title)

    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#1f77b4", edgecolor="gray", label="Full DiT Eval (Refresh + Measure Residual)"),
        Patch(facecolor="#e8f4f8", edgecolor="gray", label="Skipped + 1st-Order Extrapolation"),
    ]
    ax_hm.legend(handles=legend_elems, loc="upper right", frameon=True, facecolor="white")

    refresh_rate = skip_map.mean(axis=0) * 100.0
    ax_bar.bar(np.arange(n_steps), refresh_rate, color="#d62728", alpha=0.8, width=0.8)
    ax_bar.set_ylabel("Refresh %")
    ax_bar.set_xlabel("ODE Timestep Index $k$ ($t_k = k / N$)")
    ax_bar.set_ylim(0, 108)

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_visual_comparison(
    method_images: Dict[str, torch.Tensor],
    method_titles: Dict[str, str],
    row_labels: List[str],
    save_path: str | Path,
) -> None:
    """Build clean labeled visual comparison grid across methods at matched speedup."""
    _apply_paper_style()
    methods = list(method_images.keys())
    n_cols = len(methods)
    n_rows = method_images[methods[0]].shape[0]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.7 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for col, m in enumerate(methods):
        imgs = method_images[m].clamp(0.0, 1.0)
        for row in range(n_rows):
            ax = axes[row, col]
            arr = imgs[row].permute(1, 2, 0).cpu().numpy()
            ax.imshow(arr)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(method_titles[m], fontsize=10.5, pad=6)
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=10, rotation=90, labelpad=6)

    fig.tight_layout(w_pad=0.3, h_pad=0.3)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
