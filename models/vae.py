"""
SD-VAE decoder wrapper for SiT-XL/2 (ImageNet 256x256).
Uses stabilityai/sd-vae-ft-ema with standard scaling factor 0.18215.
"""

from __future__ import annotations

from pathlib import Path

import torch
from diffusers import AutoencoderKL


class SDVAEWrapper:
    SCALING_FACTOR = 0.18215

    def __init__(
        self,
        model_id_or_path: str | Path = "stabilityai/sd-vae-ft-ema",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.vae = AutoencoderKL.from_pretrained(str(model_id_or_path))
        self.vae.eval()
        self.vae.requires_grad_(False)
        self.vae.to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, batch_size: int = 8) -> torch.Tensor:
        """
        Decode latents of shape (N, 4, 32, 32) -> float32 images in [0, 1] of shape (N, 3, 256, 256).
        Processes in mini-batches to stay comfortably within 8GB VRAM.
        """
        outs = []
        for i in range(0, latents.shape[0], batch_size):
            z = (latents[i : i + batch_size] / self.SCALING_FACTOR).to(
                device=self.device, dtype=self.dtype
            )
            img = self.vae.decode(z).sample
            img = ((img.float() + 1.0) / 2.0).clamp(0.0, 1.0)
            outs.append(img.cpu())
        return torch.cat(outs, dim=0)
