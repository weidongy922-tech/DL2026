"""
Scalable Interpolant Transformer (SiT) model implementation.
Matches the official willisma/SiT checkpoint keys (SiT-XL-2-256.pt) 100%,
using PyTorch native scaled_dot_product_attention for fast inference on modern GPUs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class PatchEmbed(nn.Module):
    """2D Image/Latent to Patch Embedding matching timm.models.vision_transformer.PatchEmbed keys."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 2,
        in_chans: int = 4,
        embed_dim: int = 1152,
        bias: bool = True,
    ):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)  # (N, T, D)
        return x


class Attention(nn.Module):
    """Multi-head self-attention matching timm Attention keys, backed by native PyTorch SDPA."""

    def __init__(self, dim: int, num_heads: int = 16, qkv_bias: bool = True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class Mlp(nn.Module):
    """Transformer MLP matching timm Mlp keys (fc1 -> GELU(tanh) -> fc2)."""

    def __init__(self, in_features: int, hidden_features: int, act_layer=None):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = act_layer() if act_layer is not None else nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TimestepEmbedder(nn.Module):
    """Embeds scalar continuous timesteps t in [0, 1] into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    """Embeds class labels into vector representations, with index num_classes reserved for null CFG."""

    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float = 0.1):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + int(use_cfg_embedding), hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def forward(self, labels: torch.Tensor, train: bool = False) -> torch.Tensor:
        if train and self.dropout_prob > 0:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
            labels = torch.where(drop_ids, self.num_classes, labels)
        return self.embedding_table(labels)


class SiTBlock(nn.Module):
    """SiT Transformer block with adaLN-Zero conditioning."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=lambda: nn.GELU(approximate="tanh"),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """Final adaLN-Zero projection layer of SiT."""

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])

    def _get_1d(dim: int, pos: np.ndarray) -> np.ndarray:
        omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
        omega = 1.0 / (10000**omega)
        pos = pos.reshape(-1)
        out = np.einsum("m,d->md", pos, omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    emb_h = _get_1d(embed_dim // 2, grid[0])
    emb_w = _get_1d(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


class SiT(nn.Module):
    """Scalable Interpolant Transformer (Flow Matching velocity network)."""

    def __init__(
        self,
        input_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        hidden_size: int = 1152,
        depth: int = 28,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        class_dropout_prob: float = 0.1,
        num_classes: int = 1000,
        learn_sigma: bool = True,
        cfg_channels: int = 3,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.cfg_channels = cfg_channels

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList(
            [SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self._init_pos_embed()

    def _init_pos_embed(self) -> None:
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches**0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], c, h * p, w * p))

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return predicted velocity v_theta(x, t, y) of shape (N, 4, H, W)."""
        x = self.x_embedder(x) + self.pos_embed
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y, self.training)
        c = t_emb + y_emb
        for block in self.blocks:
            x = block(x, c)
        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        if self.learn_sigma:
            x, _ = x.chunk(2, dim=1)
        return x

    def _apply_cfg(
        self,
        v_cond: torch.Tensor,
        v_uncond: torch.Tensor,
        cfg_scale: float,
    ) -> torch.Tensor:
        if self.cfg_channels < self.in_channels:
            v_cfg = v_cond.clone()
            ch = self.cfg_channels
            v_cfg[:, :ch] = v_uncond[:, :ch] + cfg_scale * (v_cond[:, :ch] - v_uncond[:, :ch])
        else:
            v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)
        return v_cfg

    @torch.no_grad()
    def velocity_cfg(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cfg_scale: float = 4.0,
    ) -> torch.Tensor:
        """
        Compute Classifier-Free Guided velocity field v_cfg(x, t, y).
        Matches official willisma/SiT forward_with_cfg semantics (cfg applied to first
        `cfg_channels` latent channels, default 3; set cfg_channels=4 for all channels).
        Always returns tensor in the same dtype as x.
        """
        if cfg_scale == 1.0:
            return self.forward(x, t, y)

        y_null = torch.full_like(y, self.num_classes)
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t, t], dim=0)
        y_in = torch.cat([y, y_null], dim=0)
        out = self.forward(x_in, t_in, y_in)
        v_cond, v_uncond = out.chunk(2, dim=0)
        return self._apply_cfg(v_cond, v_uncond, cfg_scale)

    @torch.no_grad()
    def velocity_cfg_trunk_cache(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cfg_scale: float,
        refresh_mask: torch.Tensor,
        cached_res_cond: torch.Tensor,
        cached_res_uncond: Optional[torch.Tensor] = None,
        refresh_mask_uncond: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Transformer-trunk residual caching forward pass (used by official TeaCache,
        MagCache, and SenCache).
        Supports independent per-stream refresh masks (cond & uncond) as used in
        TeaCache4Wan2.1 and MagCache4Wan2.1, or shared masks (when refresh_mask_uncond
        is None, matching SenCache).
        Returns (v_cfg, cached_res_cond, cached_res_uncond).
        """
        use_cfg = (cfg_scale != 1.0)
        if use_cfg:
            y_null = torch.full_like(y, self.num_classes)
            x_in = torch.cat([x, x], dim=0)
            t_in = torch.cat([t, t], dim=0)
            y_in = torch.cat([y, y_null], dim=0)
            mask_u = refresh_mask if refresh_mask_uncond is None else refresh_mask_uncond
            mask_all = torch.cat([refresh_mask, mask_u], dim=0)
        else:
            x_in, t_in, y_in = x, t, y
            mask_all = refresh_mask

        h_in = self.x_embedder(x_in) + self.pos_embed
        c = self.t_embedder(t_in) + self.y_embedder(y_in, self.training)

        if mask_all.all():
            h_out = h_in
            for block in self.blocks:
                h_out = block(h_out, c)
            res = h_out - h_in
            if use_cfg:
                res_c, res_u = res.chunk(2, dim=0)
                cached_res_cond.copy_(res_c)
                if cached_res_uncond is not None:
                    cached_res_uncond.copy_(res_u)
            else:
                cached_res_cond.copy_(res)
        elif not mask_all.any():
            if use_cfg:
                assert cached_res_uncond is not None
                res = torch.cat([cached_res_cond, cached_res_uncond], dim=0)
            else:
                res = cached_res_cond
            h_out = h_in + res
        else:
            # Per-stream subset batching: run transformer blocks only on refreshed streams
            h_act = h_in[mask_all]
            c_act = c[mask_all]
            h_act_in = h_act
            for block in self.blocks:
                h_act = block(h_act, c_act)
            res_act = h_act - h_act_in
            if use_cfg:
                assert cached_res_uncond is not None
                n_c = int(refresh_mask.sum().item())
                if n_c > 0:
                    cached_res_cond[refresh_mask] = res_act[:n_c]
                if int(mask_u.sum().item()) > 0:
                    cached_res_uncond[mask_u] = res_act[n_c:]
                res_all = torch.cat([cached_res_cond, cached_res_uncond], dim=0)
            else:
                cached_res_cond[refresh_mask] = res_act
                res_all = cached_res_cond
            h_out = h_in + res_all

        out = self.final_layer(h_out, c)
        out = self.unpatchify(out)
        if self.learn_sigma:
            out, _ = out.chunk(2, dim=1)
        if use_cfg:
            v_cond, v_uncond = out.chunk(2, dim=0)
            v_cfg = self._apply_cfg(v_cond, v_uncond, cfg_scale)
        else:
            v_cfg = out
        return v_cfg, cached_res_cond, cached_res_uncond

    @torch.no_grad()
    def velocity_cfg_teacache(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cfg_scale: float,
        in_skip_zone: bool,
        rel_l1_thresh: float,
        coeffs_cond: np.ndarray,
        coeffs_uncond: Optional[np.ndarray],
        state: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Exact vectorized TeaCache (CVPR 2025 Highlight; ali-vilab/TeaCache/TeaCache4FLUX &
        TeaCache4Wan2.1) forward pass in a single pass with zero redundant embedding calls:
          - Computes Block-0 adaLN modulated input `mod_inp` once per step.
          - Tracks cond and uncond streams independently per sample (matching TeaCache4Wan2.1).
          - Accumulates poly1d(coeffs)(rel_L1(mod_inp, prev_mod_inp)) since last refresh.
          - Skips all 28 transformer blocks when acc < rel_l1_thresh and reuses cached trunk
            residual `h_out - h_in`.
        Returns (v_cfg, full_nfe_per_sample).
        """
        B = x.shape[0]
        device = x.device
        dtype = x.dtype
        use_cfg = (cfg_scale != 1.0)
        S = 2 * B if use_cfg else B
        num_patches = self.x_embedder.num_patches
        hidden_dim = self.pos_embed.shape[-1]

        if "prev_mod" not in state:
            state["prev_mod"] = torch.zeros((S, num_patches, hidden_dim), device=device, dtype=dtype)
            state["prev_res"] = torch.zeros((S, num_patches, hidden_dim), device=device, dtype=dtype)
            state["has_prev"] = torch.zeros(S, dtype=torch.bool, device=device)
            state["acc_dist"] = torch.zeros(S, dtype=torch.float32, device=device)
            # Pre-store polynomial coefficients as float32 tensors on GPU for zero CPU sync overhead
            cc = torch.tensor(coeffs_cond, device=device, dtype=torch.float32)
            cu = torch.tensor(
                coeffs_cond if coeffs_uncond is None else coeffs_uncond,
                device=device,
                dtype=torch.float32,
            )
            state["coeffs_cond"] = cc
            state["coeffs_uncond"] = cu

        if use_cfg:
            y_null = torch.full_like(y, self.num_classes)
            x_in = torch.cat([x, x], dim=0)
            t_in = torch.cat([t, t], dim=0)
            y_in = torch.cat([y, y_null], dim=0)
        else:
            x_in, t_in, y_in = x, t, y

        h_in = self.x_embedder(x_in) + self.pos_embed
        c = self.t_embedder(t_in) + self.y_embedder(y_in, self.training)
        shift_msa, scale_msa, _, _, _, _ = self.blocks[0].adaLN_modulation(c).chunk(6, dim=1)
        mod_inp = modulate(self.blocks[0].norm1(h_in), shift_msa, scale_msa)

        prev_mod = state["prev_mod"]
        prev_res = state["prev_res"]
        has_prev = state["has_prev"]
        acc_dist = state["acc_dist"]

        if not in_skip_zone:
            refresh_s = torch.ones(S, dtype=torch.bool, device=device)
            acc_dist.zero_()
        else:
            num_l1 = (mod_inp.float() - prev_mod.float()).abs().flatten(1).mean(dim=1)
            den_l1 = prev_mod.float().abs().flatten(1).mean(dim=1).clamp_min(1e-8)
            rel_l1 = num_l1 / den_l1

            # Evaluate fitted degree-4 polynomial via Horner's method on GPU (exact match to np.poly1d)
            def _eval_poly(coeffs_t: torch.Tensor, x_v: torch.Tensor) -> torch.Tensor:
                val = torch.zeros_like(x_v)
                for coeff in coeffs_t:
                    val = val * x_v + coeff
                return val

            if use_cfg:
                rescaled_c = _eval_poly(state["coeffs_cond"], rel_l1[:B]).clamp_min(0.0)
                rescaled_u = _eval_poly(state["coeffs_uncond"], rel_l1[B:]).clamp_min(0.0)
                rescaled = torch.cat([rescaled_c, rescaled_u], dim=0)
            else:
                rescaled = _eval_poly(state["coeffs_cond"], rel_l1).clamp_min(0.0)

            acc_dist.add_(rescaled)
            refresh_s = (~has_prev) | (acc_dist >= rel_l1_thresh)
            acc_dist[refresh_s] = 0.0

        # TeaCache updates previous_modulated_input on EVERY step (exact match to official repo)
        prev_mod.copy_(mod_inp)
        has_prev.fill_(True)

        if refresh_s.all():
            h_out = h_in
            for block in self.blocks:
                h_out = block(h_out, c)
            prev_res.copy_(h_out - h_in)
        elif not refresh_s.any():
            h_out = h_in + prev_res
        else:
            h_act = h_in[refresh_s]
            c_act = c[refresh_s]
            h_act_in = h_act
            for block in self.blocks:
                h_act = block(h_act, c_act)
            prev_res[refresh_s] = h_act - h_act_in
            h_out = h_in + prev_res

        out = self.final_layer(h_out, c)
        out = self.unpatchify(out)
        if self.learn_sigma:
            out, _ = out.chunk(2, dim=1)
        if use_cfg:
            v_cond, v_uncond = out.chunk(2, dim=0)
            v_cfg = self._apply_cfg(v_cond, v_uncond, cfg_scale).float()
            full_nfe_b = refresh_s[:B].float() + refresh_s[B:].float()
        else:
            v_cfg = out.float()
            full_nfe_b = refresh_s.float()
        return v_cfg, full_nfe_b

    @torch.no_grad()
    def compute_block0_modulated_input(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cfg_scale: float,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute TeaCache Block-0 adaLN-modulated input feature:
          modulated_inp = modulate(blocks[0].norm1(h_in), shift_msa, scale_msa)
        matching ali-vilab/TeaCache (TeaCache4FLUX / TeaCache4Lumina2 / TeaCache4Wan2.1).
        Returns (mod_cond, mod_uncond).
        """
        use_cfg = (cfg_scale != 1.0)
        if use_cfg:
            y_null = torch.full_like(y, self.num_classes)
            x_in = torch.cat([x, x], dim=0)
            t_in = torch.cat([t, t], dim=0)
            y_in = torch.cat([y, y_null], dim=0)
        else:
            x_in, t_in, y_in = x, t, y

        h_in = self.x_embedder(x_in) + self.pos_embed
        c = self.t_embedder(t_in) + self.y_embedder(y_in, self.training)
        shift_msa, scale_msa, _, _, _, _ = self.blocks[0].adaLN_modulation(c).chunk(6, dim=1)
        mod_inp = modulate(self.blocks[0].norm1(h_in), shift_msa, scale_msa)
        if use_cfg:
            mod_c, mod_u = mod_inp.chunk(2, dim=0)
            return mod_c, mod_u
        return mod_inp, None

    @torch.no_grad()
    def velocity_cfg_dicache(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cfg_scale: float,
        in_skip_zone: bool,
        rel_l1_thresh: float,
        probe_depth: int,
        gamma_max: float,
        state: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Exact vectorized DiCache (ICLR 2026; Bujiazi/DiCache/WAN2.1 & FLUX) forward pass:
          - Separate per-stream (cond & uncond) state per sample (S = 2*B for CFG, B otherwise).
          - Outside skip zone (warmup / cooldown): runs all 28 blocks, records probe state
            at `probe_depth` and pushes full/probe residuals into 2-entry history windows.
          - Inside skip zone:
              1. Online Probe Profiling: runs blocks[0:probe_depth] on all streams to obtain
                 test_h, computes delta_y = rel_L1(test_h, prev_probe_h), accumulates acc_dist.
              2. Refresh streams (acc_dist >= rel_l1_thresh): resumes from test_h through
                 blocks[probe_depth:] (zero wasted probe compute!), resets acc_dist = 0,
                 updates residual_window & probe_residual_window.
              3. Skip streams (acc_dist < rel_l1_thresh): applies Dynamic Cache Trajectory
                 Alignment (DCTA):
                   gamma = clip(rel_L1_num / rel_L1_den, 1.0, gamma_max)
                   h_out = h_in + res_prev + gamma * (res_cur - res_prev)
                 (falls back to h_in + res_cur if fewer than 2 anchors exist).
              4. Updates prev_probe_h = test_h on ALL streams.
        Returns (v_cfg, full_nfe_per_sample, eff_nfe_per_sample).
        """
        B = x.shape[0]
        device = x.device
        dtype = x.dtype
        use_cfg = (cfg_scale != 1.0)
        S = 2 * B if use_cfg else B
        num_layers = len(self.blocks)
        num_patches = self.x_embedder.num_patches
        hidden_dim = self.pos_embed.shape[-1]

        if "prev_probe" not in state:
            state["prev_probe"] = torch.zeros((S, num_patches, hidden_dim), device=device, dtype=dtype)
            state["res_prev"] = torch.zeros((S, num_patches, hidden_dim), device=device, dtype=dtype)
            state["res_cur"] = torch.zeros((S, num_patches, hidden_dim), device=device, dtype=dtype)
            state["probe_res_prev"] = torch.zeros((S, num_patches, hidden_dim), device=device, dtype=dtype)
            state["probe_res_cur"] = torch.zeros((S, num_patches, hidden_dim), device=device, dtype=dtype)
            state["win_cnt"] = torch.zeros(S, dtype=torch.long, device=device)
            state["acc_dist"] = torch.zeros(S, dtype=torch.float32, device=device)

        if use_cfg:
            y_null = torch.full_like(y, self.num_classes)
            x_in = torch.cat([x, x], dim=0)
            t_in = torch.cat([t, t], dim=0)
            y_in = torch.cat([y, y_null], dim=0)
        else:
            x_in, t_in, y_in = x, t, y

        h_in = self.x_embedder(x_in) + self.pos_embed
        c = self.t_embedder(t_in) + self.y_embedder(y_in, self.training)

        prev_probe = state["prev_probe"]
        res_prev = state["res_prev"]
        res_cur = state["res_cur"]
        probe_res_prev = state["probe_res_prev"]
        probe_res_cur = state["probe_res_cur"]
        win_cnt = state["win_cnt"]
        acc_dist = state["acc_dist"]

        if not in_skip_zone:
            # Direct full forward through all 28 blocks (no probe overhead)
            h = h_in
            test_h = h_in
            for idx_b, block in enumerate(self.blocks):
                h = block(h, c)
                if idx_b == probe_depth - 1:
                    test_h = h
            h_out = h

            new_res = h_out - h_in
            new_probe_res = test_h - h_in
            has_one = win_cnt >= 1
            if has_one.any():
                res_prev[has_one] = res_cur[has_one]
                probe_res_prev[has_one] = probe_res_cur[has_one]
            res_cur.copy_(new_res)
            probe_res_cur.copy_(new_probe_res)
            win_cnt.add_(1)
            prev_probe.copy_(test_h)
            acc_dist.zero_()

            stream_full_nfe = torch.ones(S, dtype=torch.float32, device=device)
            stream_eff_nfe = torch.ones(S, dtype=torch.float32, device=device)
        else:
            # 1. Online Probe Profiling: run blocks[0:probe_depth] on all streams
            test_h = h_in
            for idx_b in range(probe_depth):
                test_h = self.blocks[idx_b](test_h, c)

            # delta_y = mean(|test_h - prev_probe|) / mean(|prev_probe|) per stream
            num_dy = (test_h.float() - prev_probe.float()).abs().flatten(1).mean(dim=1)
            den_dy = prev_probe.float().abs().flatten(1).mean(dim=1).clamp_min(1e-8)
            delta_y = num_dy / den_dy
            acc_dist.add_(delta_y)

            refresh_s = (win_cnt == 0) | (acc_dist >= rel_l1_thresh)
            acc_dist[refresh_s] = 0.0
            skip_s = ~refresh_s

            h_out = torch.empty_like(h_in)
            stream_full_nfe = torch.zeros(S, dtype=torch.float32, device=device)
            stream_eff_nfe = torch.full(
                (S,), float(probe_depth) / float(num_layers), dtype=torch.float32, device=device
            )

            # 2. Resume refreshing streams from test_h through remaining blocks[probe_depth:]
            if refresh_s.any():
                h_r = test_h[refresh_s]
                c_r = c[refresh_s]
                for block in self.blocks[probe_depth:]:
                    h_r = block(h_r, c_r)
                h_out[refresh_s] = h_r

                new_res_r = h_r - h_in[refresh_s]
                new_probe_res_r = test_h[refresh_s] - h_in[refresh_s]
                had_one_r = refresh_s & (win_cnt >= 1)
                if had_one_r.any():
                    res_prev[had_one_r] = res_cur[had_one_r]
                    probe_res_prev[had_one_r] = probe_res_cur[had_one_r]
                res_cur[refresh_s] = new_res_r
                probe_res_cur[refresh_s] = new_probe_res_r
                win_cnt[refresh_s] += 1
                stream_full_nfe[refresh_s] = 1.0
                stream_eff_nfe[refresh_s] = 1.0

            # 3. Dynamic Cache Trajectory Alignment (DCTA) for skipped streams
            if skip_s.any():
                use_dcta = skip_s & (win_cnt >= 2)
                use_copy = skip_s & (win_cnt < 2)
                if use_dcta.any():
                    cur_ind = test_h[use_dcta] - h_in[use_dcta]
                    pr_prev = probe_res_prev[use_dcta]
                    pr_cur = probe_res_cur[use_dcta]
                    g_num = (cur_ind.float() - pr_prev.float()).abs().flatten(1).mean(dim=1)
                    g_den = (pr_cur.float() - pr_prev.float()).abs().flatten(1).mean(dim=1).clamp_min(1e-8)
                    gamma = (g_num / g_den).clamp(1.0, gamma_max).to(dtype).view(-1, 1, 1)
                    aligned_res = res_prev[use_dcta] + gamma * (res_cur[use_dcta] - res_prev[use_dcta])
                    h_out[use_dcta] = h_in[use_dcta] + aligned_res
                if use_copy.any():
                    h_out[use_copy] = h_in[use_copy] + res_cur[use_copy]

            # 4. Update previous probe state on ALL streams (exact match to official DiCache)
            prev_probe.copy_(test_h)

        out = self.final_layer(h_out, c)
        out = self.unpatchify(out)
        if self.learn_sigma:
            out, _ = out.chunk(2, dim=1)
        if use_cfg:
            v_cond, v_uncond = out.chunk(2, dim=0)
            v_cfg = self._apply_cfg(v_cond, v_uncond, cfg_scale).float()
            full_nfe_b = stream_full_nfe[:B] + stream_full_nfe[B:]
            eff_nfe_b = stream_eff_nfe[:B] + stream_eff_nfe[B:]
        else:
            v_cfg = out.float()
            full_nfe_b = stream_full_nfe
            eff_nfe_b = stream_eff_nfe
        return v_cfg, full_nfe_b, eff_nfe_b

    @staticmethod
    def _hermite_poly(u: torch.Tensor, n: int) -> torch.Tensor:
        """Physicist's Hermite polynomial H_n(u): H_{n+1}(u) = 2u H_n(u) - 2n H_{n-1}(u)."""
        if n == 0:
            return torch.ones_like(u)
        if n == 1:
            return 2.0 * u
        h_prev = torch.ones_like(u)
        h_curr = 2.0 * u
        for k in range(2, n + 1):
            h_next = 2.0 * u * h_curr - 2.0 * (k - 1) * h_prev
            h_prev, h_curr = h_curr, h_next
        return h_curr

    @torch.no_grad()
    def velocity_cfg_block_taylor(
        self,
        x: torch.Tensor,
        t_scalar: float,
        y: torch.Tensor,
        cfg_scale: float,
        refresh_mask: torch.Tensor,
        cache_state: dict,
        max_order: int = 1,
        eval_idx: Optional[int] = None,
        coord: Optional[float] = None,
        prediction_mode: str = "taylor",
        hicache_scale: float = 0.5,
        warmup_steps: int = 10,
    ) -> torch.Tensor:
        """
        Official block-level TaylorSeer (ICCV 2025; Shenyi-Z/TaylorSeer/TaylorSeer-DiT) &
        HiCache (ICLR 2026; fenglang918/HiCache) forward pass.
        Caches finite-difference derivatives (order 0..max_order) of every block's
        attention and MLP outputs (separately for cond & uncond streams).
          - On single-stage solvers (Euler), `coord` equals integer `eval_idx`, matching
            `difference_distance = activated_steps[-1] - activated_steps[-2]`.
          - On multi-stage solvers (Heun), `coord` uses step-normalized continuous time
            so duplicate predictor/corrector timestamps (|d_prev| <= 1e-4) never corrupt
            finite-difference derivatives.
          - On skipped steps, computes only the `gate_msa` and `gate_mlp` slices of
            `adaLN_modulation` (mathematically bit-for-bit identical to official
            TaylorSeer-DiT while avoiding 2/3 unused shift/scale projections).
          - prediction_mode == "taylor":
              F_pred = F_0 + sum_{k=1..O} (x^k / k!) * Delta^k F
          - prediction_mode == "hicache":
              F_pred = F_0 + sum_{k=1..O} (H_k(sigma * x) / k!) * (sigma^k) * Delta^k F
        """
        B = x.shape[0]
        device = x.device
        dtype = x.dtype
        use_cfg = (cfg_scale != 1.0)
        n_streams = 2 if use_cfg else 1
        num_layers = len(self.blocks)
        num_patches = self.x_embedder.num_patches
        hidden_dim = self.pos_embed.shape[-1]

        if "attn_d" not in cache_state:
            cache_state["attn_d"] = [
                [
                    torch.zeros((n_streams, B, num_patches, hidden_dim), device=device, dtype=dtype)
                    for _ in range(max_order + 1)
                ]
                for _ in range(num_layers)
            ]
            cache_state["mlp_d"] = [
                [
                    torch.zeros((n_streams, B, num_patches, hidden_dim), device=device, dtype=dtype)
                    for _ in range(max_order + 1)
                ]
                for _ in range(num_layers)
            ]
            cache_state["num_factors"] = torch.zeros(B, dtype=torch.long, device=device)
            cache_state["last_coord"] = torch.zeros(B, dtype=torch.float32, device=device)

        attn_d = cache_state["attn_d"]
        mlp_d = cache_state["mlp_d"]
        num_factors = cache_state["num_factors"]
        last_coord = cache_state["last_coord"]
        if coord is not None:
            cur_coord = float(coord)
        elif eval_idx is not None:
            cur_coord = float(eval_idx)
        else:
            cur_coord = float(t_scalar)
        # Official first_enhance derivative-start guard: allow 2*max_order steps before warmup ends
        # so multi-stage solvers (Heun duplicate timestamps) also populate full order-O derivatives
        # while remaining bit-for-bit identical on single-stage Euler.
        deriv_enabled = True if eval_idx is None else (eval_idx >= max(warmup_steps - 2 * max_order, 1))

        v_out = torch.empty((B, self.in_channels, x.shape[2], x.shape[3]), device=device, dtype=torch.float32)

        # ---- 1. Full forward pass for refreshed samples ----
        if refresh_mask.any():
            idx_r = refresh_mask.nonzero(as_tuple=False).squeeze(1)
            b_r = idx_r.shape[0]
            x_r = x[idx_r]
            y_r = y[idx_r]
            t_r = torch.full((b_r,), t_scalar, device=device, dtype=dtype)
            if use_cfg:
                y_null = torch.full_like(y_r, self.num_classes)
                x_in = torch.cat([x_r, x_r], dim=0)
                t_in = torch.cat([t_r, t_r], dim=0)
                y_in = torch.cat([y_r, y_null], dim=0)
            else:
                x_in, t_in, y_in = x_r, t_r, y_r

            h = self.x_embedder(x_in) + self.pos_embed
            c = self.t_embedder(t_in) + self.y_embedder(y_in, self.training)

            nf_r = num_factors[idx_r]
            d_prev = cur_coord - last_coord[idx_r]  # (b_r,)
            can_diff = (nf_r >= 1) & (d_prev.abs() > 1e-4) & deriv_enabled
            d_safe = torch.where(can_diff, d_prev, torch.ones_like(d_prev)).view(1, b_r, 1, 1)

            def _update_taylor(layer_cache: list[torch.Tensor], feat_2b: torch.Tensor) -> None:
                # feat_2b shape: (n_streams * b_r, N, D) -> (n_streams, b_r, N, D)
                f0 = feat_2b.view(n_streams, b_r, num_patches, hidden_dim)
                new_factors = [f0]
                for order in range(max_order):
                    prev_f = layer_cache[order][:, idx_r]
                    diff = ((new_factors[order].float() - prev_f.float()) / d_safe).to(dtype)
                    valid = (can_diff & (nf_r > order)).view(1, b_r, 1, 1)
                    new_factors.append(torch.where(valid, diff, layer_cache[order + 1][:, idx_r]))
                for order in range(max_order + 1):
                    layer_cache[order][:, idx_r] = new_factors[order]

            for layer_idx, block in enumerate(self.blocks):
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                    block.adaLN_modulation(c).chunk(6, dim=1)
                )
                attn_out = block.attn(modulate(block.norm1(h), shift_msa, scale_msa))
                _update_taylor(attn_d[layer_idx], attn_out)
                h = h + gate_msa.unsqueeze(1) * attn_out

                mlp_out = block.mlp(modulate(block.norm2(h), shift_mlp, scale_mlp))
                _update_taylor(mlp_d[layer_idx], mlp_out)
                h = h + gate_mlp.unsqueeze(1) * mlp_out

            # Update per-sample metadata after all blocks
            new_nf = torch.where(
                can_diff,
                (nf_r + 1).clamp_max(max_order + 1),
                nf_r.clamp_min(1),
            )
            num_factors[idx_r] = new_nf
            last_coord[idx_r] = cur_coord

            out_r = self.final_layer(h, c)
            out_r = self.unpatchify(out_r)
            if self.learn_sigma:
                out_r, _ = out_r.chunk(2, dim=1)
            if use_cfg:
                vc, vu = out_r.chunk(2, dim=0)
                v_out[idx_r] = self._apply_cfg(vc, vu, cfg_scale).float()
            else:
                v_out[idx_r] = out_r.float()

        # ---- 2. Taylor or Scaled-Hermite (HiCache) forecast for skipped samples ----
        skip_mask = ~refresh_mask
        if skip_mask.any():
            idx_s = skip_mask.nonzero(as_tuple=False).squeeze(1)
            b_s = idx_s.shape[0]
            x_s = x[idx_s]
            y_s = y[idx_s]
            t_s = torch.full((b_s,), t_scalar, device=device, dtype=dtype)
            if use_cfg:
                y_null = torch.full_like(y_s, self.num_classes)
                x_in = torch.cat([x_s, x_s], dim=0)
                t_in = torch.cat([t_s, t_s], dim=0)
                y_in = torch.cat([y_s, y_null], dim=0)
            else:
                x_in, t_in, y_in = x_s, t_s, y_s

            h = self.x_embedder(x_in) + self.pos_embed
            c = self.t_embedder(t_in) + self.y_embedder(y_in, self.training)

            nf_s = num_factors[idx_s]  # (b_s,)
            dx_cur = (cur_coord - last_coord[idx_s]).view(1, b_s, 1, 1)  # float32

            # Precompute basis weights w_k for k = 0..max_order
            weights = []
            if prediction_mode == "hicache":
                u_scaled = dx_cur * float(hicache_scale)
                fact = 1.0
                for order in range(max_order + 1):
                    if order == 0:
                        w = torch.ones_like(dx_cur)
                    else:
                        fact *= float(order)
                        hk = self._hermite_poly(u_scaled, order)
                        w = (hk / fact) * (float(hicache_scale) ** order)
                    mask_ord = (nf_s > order).view(1, b_s, 1, 1).to(torch.float32)
                    weights.append((w * mask_ord).to(dtype))
            else:
                dx_pow = torch.ones_like(dx_cur)
                fact = 1.0
                for order in range(max_order + 1):
                    if order > 0:
                        dx_pow = dx_pow * dx_cur
                        fact *= float(order)
                    mask_ord = (nf_s > order).view(1, b_s, 1, 1).to(torch.float32)
                    weights.append((dx_pow / fact * mask_ord).to(dtype))

            c_silu = F.silu(c)

            for layer_idx, block in enumerate(self.blocks):
                # Mathematically identical to block.adaLN_modulation(c).chunk(6, dim=1),
                # computing only the 2 used gate slices (gate_msa, gate_mlp) instead of all 6.
                lin = block.adaLN_modulation[1]
                w_msa = lin.weight[2 * hidden_dim : 3 * hidden_dim]
                b_msa = lin.bias[2 * hidden_dim : 3 * hidden_dim]
                w_mlp = lin.weight[5 * hidden_dim : 6 * hidden_dim]
                b_mlp = lin.bias[5 * hidden_dim : 6 * hidden_dim]
                gate_msa = F.linear(c_silu, w_msa, b_msa)
                gate_mlp = F.linear(c_silu, w_mlp, b_mlp)

                # Taylor / Hermite sum for attn & mlp across valid orders
                sa = attn_d[layer_idx][0][:, idx_s] * weights[0]
                mp = mlp_d[layer_idx][0][:, idx_s] * weights[0]
                for order in range(1, max_order + 1):
                    sa = sa + attn_d[layer_idx][order][:, idx_s] * weights[order]
                    mp = mp + mlp_d[layer_idx][order][:, idx_s] * weights[order]

                sa = sa.reshape(n_streams * b_s, num_patches, hidden_dim)
                mp = mp.reshape(n_streams * b_s, num_patches, hidden_dim)
                h = h + gate_msa.unsqueeze(1) * sa + gate_mlp.unsqueeze(1) * mp

            out_s = self.final_layer(h, c)
            out_s = self.unpatchify(out_s)
            if self.learn_sigma:
                out_s, _ = out_s.chunk(2, dim=1)
            if use_cfg:
                vc, vu = out_s.chunk(2, dim=0)
                v_out[idx_s] = self._apply_cfg(vc, vu, cfg_scale).float()
            else:
                v_out[idx_s] = out_s.float()

        return v_out


def SiT_XL_2(**kwargs) -> SiT:
    return SiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


def load_sit_xl_2(
    ckpt_path: str | Path = "models/SiT-XL-2-256.pt",
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    cfg_channels: int = 3,
) -> SiT:
    """Load pre-trained SiT-XL/2 (256x256) weights strictly and set to eval mode."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SiT checkpoint not found at {ckpt_path}")

    model = SiT_XL_2(input_size=32, num_classes=1000, learn_sigma=True, cfg_channels=cfg_channels)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "ema" in state_dict:
        state_dict = state_dict["ema"]
    elif isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]

    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: {missing}, {unexpected}"
    model.eval()
    model.requires_grad_(False)
    model.to(device=device, dtype=dtype)
    return model
