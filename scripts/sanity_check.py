"""
Sanity check script:
  1. Loads models/SiT-XL-2-256.pt with strict key matching.
  2. Loads stabilityai/sd-vae-ft-ema.
  3. Generates 8 iconic ImageNet 256x256 samples (50-step Euler, CFG=4.0)
     and saves outputs/sanity/sit_full50.png for visual verification.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from caching.policies import FullPolicy
from caching.samplers import sample_ode
from eval.metrics import save_image_grid
from models import SDVAEWrapper, load_sit_xl_2


SHOWCASE_CLASSES = [207, 360, 387, 974, 88, 979, 417, 279]
SHOWCASE_NAMES = [
    "Golden Retriever",
    "Otter",
    "Red Panda",
    "Geyser",
    "Macaw",
    "Valley",
    "Balloon",
    "Arctic Fox",
]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading SiT-XL/2 (bfloat16)...")
    model = load_sit_xl_2(ROOT / "models" / "SiT-XL-2-256.pt", device=device, dtype=torch.bfloat16)
    print(f"Model loaded! Peak VRAM after model load: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    print("Loading SD-VAE (stabilityai/sd-vae-ft-ema)...")
    vae = SDVAEWrapper("stabilityai/sd-vae-ft-ema", device=device, dtype=torch.float16)
    print(f"VAE loaded! Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    gen = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn((len(SHOWCASE_CLASSES), 4, 32, 32), generator=gen, dtype=torch.float32)
    y = torch.tensor(SHOWCASE_CLASSES, dtype=torch.long)

    # Warmup GPU kernels
    _ = sample_ode(model, z[:2], y[:2], FullPolicy(), num_steps=3, cfg_scale=4.0, device=device)

    res = sample_ode(model, z, y, FullPolicy(), num_steps=50, cfg_scale=4.0, solver="euler", device=device)
    print(
        f"50-step Euler (8 images, CFG=4.0): {res.elapsed_sec:.2f}s total "
        f"({res.elapsed_sec / len(SHOWCASE_CLASSES):.3f}s/img), "
        f"mean NFE={res.nfe_per_sample.float().mean():.1f}, "
        f"Peak VRAM={torch.cuda.max_memory_allocated() / 1e9:.2f} GB"
    )

    imgs = vae.decode(res.latents, batch_size=8)
    out_path = ROOT / "outputs" / "sanity" / "sit_full50.png"
    save_image_grid(imgs, out_path, nrow=4)
    print(f"Saved sanity grid to {out_path}")


if __name__ == "__main__":
    main()
