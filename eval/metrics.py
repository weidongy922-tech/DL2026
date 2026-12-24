"""
Evaluation metrics for Flow Matching inference acceleration:
  - Paired image fidelity: PSNR, SSIM (Gaussian window), LPIPS (AlexNet)
  - ODE trajectory consistency: Latent RMSE & relative L2 error
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid


def compute_psnr(imgs: torch.Tensor, refs: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Per-image PSNR in dB for tensors of shape (N, C, H, W) in [0, 1]."""
    mse = (imgs.float() - refs.float()).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return 10.0 * torch.log10((data_range**2) / mse)


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window_2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


@torch.no_grad()
def compute_ssim(
    imgs: torch.Tensor,
    refs: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
    batch_size: int = 32,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Per-image SSIM matching Wang et al. (2004) for tensors in [0, 1]."""
    dev = torch.device(device)
    c = imgs.shape[1]
    window = _gaussian_window(window_size, sigma, c, dev)
    pad = window_size // 2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    scores = []
    for i in range(0, imgs.shape[0], batch_size):
        x = imgs[i : i + batch_size].to(dev, dtype=torch.float32)
        y = refs[i : i + batch_size].to(dev, dtype=torch.float32)

        mu_x = F.conv2d(x, window, padding=pad, groups=c)
        mu_y = F.conv2d(y, window, padding=pad, groups=c)

        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=c) - mu_x2
        sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=c) - mu_y2
        sigma_xy = F.conv2d(x * y, window, padding=pad, groups=c) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = num / den.clamp_min(1e-12)
        scores.append(ssim_map.mean(dim=(1, 2, 3)).cpu())
    return torch.cat(scores, dim=0)


class LPIPSMetric:
    """Wrapper around lpips.LPIPS (AlexNet by default) for batched GPU evaluation."""

    def __init__(self, net: str = "alex", device: str | torch.device = "cuda"):
        import lpips

        self.device = torch.device(device)
        self.loss_fn = lpips.LPIPS(net=net, verbose=False).to(self.device)
        self.loss_fn.eval()
        self.loss_fn.requires_grad_(False)

    @torch.no_grad()
    def compute(self, imgs: torch.Tensor, refs: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        """Return per-image LPIPS distance for tensors in [0, 1]."""
        vals = []
        for i in range(0, imgs.shape[0], batch_size):
            x = imgs[i : i + batch_size].to(self.device, dtype=torch.float32) * 2.0 - 1.0
            y = refs[i : i + batch_size].to(self.device, dtype=torch.float32) * 2.0 - 1.0
            d = self.loss_fn(x, y).view(-1)
            vals.append(d.cpu())
        return torch.cat(vals, dim=0)


def compute_latent_errors(latents: torch.Tensor, ref_latents: torch.Tensor) -> Dict[str, float]:
    """Compute latent-space ODE endpoint trajectory deviation metrics."""
    diff = (latents.float() - ref_latents.float()).flatten(1)
    ref_flat = ref_latents.float().flatten(1)
    rmse = diff.pow(2).mean(dim=1).sqrt()
    rel_l2 = diff.norm(dim=1) / ref_flat.norm(dim=1).clamp_min(1e-8)
    return {
        "latent_rmse": float(rmse.mean().item()),
        "latent_rel_l2": float(rel_l2.mean().item()),
    }


def save_image_grid(imgs: torch.Tensor, path: str | Path, nrow: int = 4) -> None:
    """Save a batch of images in [0, 1] (N, 3, H, W) as a clean PNG grid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = make_grid(imgs.clamp(0.0, 1.0), nrow=nrow, padding=2, pad_value=1.0)
    arr = (grid.permute(1, 2, 0).mul(255).round().byte().cpu().numpy())
    Image.fromarray(arr).save(path)
