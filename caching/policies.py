"""
Caching policies for Flow Matching ODE inference:
  Reference Controls:
    1. FullPolicy: unaccelerated full ODE sampling (and Reduced Steps).
    2. StaticPeriodicPolicy: fixed-stride 0th-order velocity reuse.
    3. FixedTaylorPolicy: fixed-stride 1st-order linear velocity extrapolation.

  Proposed Method & Ablations:
    4. DemoCachePolicy (Adaptive Feature Caching with Online Residual Curvature Estimation):
       - 1st-order linear velocity prediction P_1(t_k) through the two most recent anchors (t_prev, t_c).
       - Second-order remainder skip decision criterion:
           e_hat_k = 0.5 * c_hat * |t_k - t_c| * |t_k - t_prev| / (||v(t_c)||_2 + 1e-6) < tau
       - Online curvature estimation from observed refresh-step prediction residuals:
           c_obs = 2 * ||v(t_k) - P_1(t_k)||_2 / (|t_k - t_c| * |t_k - t_prev|)
           c_hat <- ema_beta * c_hat + (1 - ema_beta) * c_obs
       - Supports ablation modes:
           * offline_d2:     uses offline 2nd-difference curve alpha_2(t) instead of online residual
           * democache_raw:  online residual (ema_beta=0.0, warmup=3)
           * democache_w3:   online residual + EMA (ema_beta=0.5, warmup=3)
           * democache:      full DemoCache (ema_beta=0.5, warmup=10 unified 20% warmup)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


class CachingPolicy:
    """Base class for per-sample dynamic or static caching policies."""

    def __init__(self, warmup_steps: int = 2, cooldown_steps: int = 1):
        self.warmup_steps = warmup_steps
        self.cooldown_steps = cooldown_steps
        self.batch_size: int = 0
        self.total_evals: int = 0
        self.device: torch.device = torch.device("cpu")

        self.has_cache: Optional[torch.Tensor] = None
        self.has_prev: Optional[torch.Tensor] = None
        self.anchor_x: Optional[torch.Tensor] = None
        self.anchor_v: Optional[torch.Tensor] = None
        self.anchor_t: Optional[torch.Tensor] = None
        self.anchor_v_norm: Optional[torch.Tensor] = None
        self.prev_v: Optional[torch.Tensor] = None
        self.prev_t: Optional[torch.Tensor] = None
        self.steps_since_refresh: Optional[torch.Tensor] = None

    def reset(self, batch_size: int, total_evals: int, device: torch.device) -> None:
        self.batch_size = batch_size
        self.total_evals = total_evals
        self.device = device
        self.has_cache = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.has_prev = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.anchor_x = None
        self.anchor_v = None
        self.anchor_t = torch.zeros(batch_size, dtype=torch.float32, device=device)
        self.anchor_v_norm = torch.ones(batch_size, dtype=torch.float32, device=device)
        self.prev_v = None
        self.prev_t = torch.zeros(batch_size, dtype=torch.float32, device=device)
        self.steps_since_refresh = torch.zeros(batch_size, dtype=torch.long, device=device)

    def _force_refresh_mask(self, eval_idx: int) -> torch.Tensor:
        if eval_idx < self.warmup_steps or eval_idx >= self.total_evals - self.cooldown_steps:
            return torch.ones(self.batch_size, dtype=torch.bool, device=self.device)
        return ~self.has_cache

    def decide_refresh(
        self,
        eval_idx: int,
        x: torch.Tensor,
        t: float,
        dt_step: float,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError

    def predict_cached(
        self,
        mask: torch.Tensor,
        t: float,
        error_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.anchor_v[mask]

    def update_cache(
        self,
        refresh_mask: torch.Tensor,
        x_refreshed: torch.Tensor,
        v_refreshed: torch.Tensor,
        t: float,
    ) -> None:
        if self.anchor_v is None:
            self.anchor_x = torch.zeros(
                (self.batch_size, *x_refreshed.shape[1:]), dtype=torch.float32, device=self.device
            )
            self.anchor_v = torch.zeros_like(self.anchor_x)
            self.prev_v = torch.zeros_like(self.anchor_x)

        if refresh_mask.any():
            distinct_t = (float(t) - self.anchor_t).abs() > 1e-4
            had_cache = refresh_mask & self.has_cache & distinct_t
            if had_cache.any():
                self.prev_v[had_cache] = self.anchor_v[had_cache]
                self.prev_t[had_cache] = self.anchor_t[had_cache]
                self.has_prev[had_cache] = True

            self.anchor_x[refresh_mask] = x_refreshed.float()
            self.anchor_v[refresh_mask] = v_refreshed.float()
            self.anchor_t[refresh_mask] = float(t)
            self.anchor_v_norm[refresh_mask] = (
                v_refreshed.float().flatten(1).norm(dim=1).clamp_min(1e-6)
            )
            self.has_cache[refresh_mask] = True
            self.steps_since_refresh[refresh_mask] = 0

        skip_mask = ~refresh_mask
        if skip_mask.any():
            self.steps_since_refresh[skip_mask] += 1


class FullPolicy(CachingPolicy):
    def __init__(self):
        super().__init__(warmup_steps=0, cooldown_steps=0)

    def decide_refresh(self, eval_idx: int, x: torch.Tensor, t: float, dt_step: float):
        return torch.ones(self.batch_size, dtype=torch.bool, device=self.device), None


class StaticPeriodicPolicy(CachingPolicy):
    def __init__(self, interval: int = 2, warmup_steps: int = 2, cooldown_steps: int = 1):
        super().__init__(warmup_steps=warmup_steps, cooldown_steps=cooldown_steps)
        assert interval >= 1
        self.interval = interval

    def decide_refresh(self, eval_idx: int, x: torch.Tensor, t: float, dt_step: float):
        force = self._force_refresh_mask(eval_idx)
        # Official stride convention: after the last warmup step (warmup_steps - 1),
        # skip `interval - 1` steps before refreshing again (no redundant refresh at eval_idx == warmup_steps).
        anchor_start = max(self.warmup_steps - 1, 0)
        if eval_idx >= self.warmup_steps and (eval_idx - anchor_start) % self.interval == 0:
            return torch.ones(self.batch_size, dtype=torch.bool, device=self.device), None
        return force, None


class FixedTaylorPolicy(CachingPolicy):
    def __init__(self, interval: int = 2, warmup_steps: int = 2, cooldown_steps: int = 1):
        super().__init__(warmup_steps=warmup_steps, cooldown_steps=cooldown_steps)
        assert interval >= 1
        self.interval = interval

    def decide_refresh(self, eval_idx: int, x: torch.Tensor, t: float, dt_step: float):
        force = self._force_refresh_mask(eval_idx)
        # Official stride convention: after the last warmup step (warmup_steps - 1),
        # skip `interval - 1` steps before refreshing again (no redundant refresh at eval_idx == warmup_steps).
        anchor_start = max(self.warmup_steps - 1, 0)
        if eval_idx >= self.warmup_steps and (eval_idx - anchor_start) % self.interval == 0:
            return torch.ones(self.batch_size, dtype=torch.bool, device=self.device), None
        return force, None

    def predict_cached(
        self,
        mask: torch.Tensor,
        t: float,
        error_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        v_c = self.anchor_v[mask]
        can_extrap = self.has_prev[mask]
        dt_prev = self.anchor_t[mask] - self.prev_t[mask]
        valid_extrap = can_extrap & (dt_prev.abs() > 1e-4)
        if not valid_extrap.any():
            return v_c

        dt_cur = float(t) - self.anchor_t[mask]
        ratio = (dt_cur / dt_prev.clamp_min(1e-4)).view(-1, 1, 1, 1)
        v_pred = v_c + ratio * (v_c - self.prev_v[mask])
        return torch.where(valid_extrap.view(-1, 1, 1, 1), v_pred, v_c)


class DemoCachePolicy(CachingPolicy):
    """
    DemoCache: Adaptive Feature Caching with Online Residual Curvature Estimation.

    At every step t_k:
      1. Linear velocity prediction through the two most recent anchors (t_prev, t_c):
           P_1(t_k) = v(t_c) + (v(t_c) - v(t_prev)) / (t_c - t_prev) * (t_k - t_c)
      2. Second-order remainder relative error estimate:
           e_hat_k = 0.5 * c_hat * |t_k - t_c| * |t_k - t_prev| / (||v(t_c)||_2 + 1e-6)
         Skip network iff e_hat_k < tau; otherwise evaluate v(t_k).
      3. On refresh steps (when online=True), invert the realized prediction residual:
           c_obs = 2 * ||v(t_k) - P_1(t_k)||_2 / (|t_k - t_c| * |t_k - t_prev|)
           c_hat <- ema_beta * c_hat + (1 - ema_beta) * c_obs

    When `online=False`, uses an offline 2nd-difference profile `(t_grid, alpha2)` for ablation.
    """

    def __init__(
        self,
        tau: float = 0.5,
        online: bool = True,
        ema_beta: float = 0.5,
        warmup_steps: int = 10,
        cooldown_steps: int = 1,
        offline_t_grid: Optional[np.ndarray] = None,
        offline_alpha2: Optional[np.ndarray] = None,
    ):
        super().__init__(warmup_steps=max(warmup_steps, 3), cooldown_steps=cooldown_steps)
        self.tau = float(tau)
        self.online = online
        self.ema_beta = float(ema_beta)
        self.offline_t_grid = offline_t_grid
        self.offline_alpha2 = offline_alpha2

        self.c_est: Optional[torch.Tensor] = None
        self.has_c_est: Optional[torch.Tensor] = None

    def reset(self, batch_size: int, total_evals: int, device: torch.device) -> None:
        super().reset(batch_size, total_evals, device)
        self.c_est = torch.zeros(batch_size, dtype=torch.float32, device=device)
        self.has_c_est = torch.zeros(batch_size, dtype=torch.bool, device=device)

    def _query_offline_alpha2(self, t: float) -> float:
        assert self.offline_t_grid is not None and self.offline_alpha2 is not None
        tc = float(np.clip(t, self.offline_t_grid[0], self.offline_t_grid[-1]))
        return float(np.interp(tc, self.offline_t_grid, self.offline_alpha2))

    def _extrapolate_subset(self, mask: torch.Tensor, t: float) -> torch.Tensor:
        v_c = self.anchor_v[mask]
        can_extrap = self.has_prev[mask]
        dt_prev = self.anchor_t[mask] - self.prev_t[mask]
        valid = can_extrap & (dt_prev.abs() > 1e-4)
        if not valid.any():
            return v_c
        dt_cur = float(t) - self.anchor_t[mask]
        ratio = (dt_cur / dt_prev.clamp_min(1e-4)).view(-1, 1, 1, 1)
        v_pred = v_c + ratio * (v_c - self.prev_v[mask])
        return torch.where(valid.view(-1, 1, 1, 1), v_pred, v_c)

    def decide_refresh(
        self,
        eval_idx: int,
        x: torch.Tensor,
        t: float,
        dt_step: float,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        force = self._force_refresh_mask(eval_idx)
        if self.online:
            force = force | (~self.has_c_est) | (~self.has_prev)
        else:
            force = force | (~self.has_prev)

        if force.all():
            return force, None

        dt1 = (float(t) - self.anchor_t).abs()
        dt2 = (float(t) - self.prev_t).abs()
        # Second-order remainder relative error estimate
        e_hat = 0.5 * self.c_est * dt1 * dt2 / self.anchor_v_norm
        refresh_mask = force | (e_hat >= self.tau)
        return refresh_mask, e_hat

    def predict_cached(
        self,
        mask: torch.Tensor,
        t: float,
        error_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._extrapolate_subset(mask, t)

    def update_cache(
        self,
        refresh_mask: torch.Tensor,
        x_refreshed: torch.Tensor,
        v_refreshed: torch.Tensor,
        t: float,
    ) -> None:
        # Measure online extrapolation residual BEFORE shifting anchors!
        if refresh_mask.any():
            if self.online and self.anchor_v is not None:
                dt1 = (float(t) - self.anchor_t[refresh_mask]).abs()
                dt2 = (float(t) - self.prev_t[refresh_mask]).abs()
                can_meas = self.has_prev[refresh_mask] & (dt1 > 1e-4) & (dt2 > 1e-4)
                if can_meas.any():
                    v_pred = self._extrapolate_subset(refresh_mask, t)
                    res_norm = (v_refreshed.float() - v_pred).flatten(1).norm(dim=1)
                    denom = (0.5 * dt1 * dt2).clamp_min(1e-8)
                    c_obs = res_norm / denom

                    global_idx = refresh_mask.nonzero(as_tuple=False).squeeze(1)
                    meas_local = can_meas.nonzero(as_tuple=False).squeeze(1)
                    for li in meas_local:
                        gi = global_idx[li]
                        if self.has_c_est[gi] and self.ema_beta > 0.0:
                            self.c_est[gi] = (
                                self.ema_beta * self.c_est[gi]
                                + (1.0 - self.ema_beta) * c_obs[li]
                            )
                        else:
                            self.c_est[gi] = c_obs[li]
                            self.has_c_est[gi] = True
            elif not self.online:
                a2 = self._query_offline_alpha2(t)
                self.c_est[refresh_mask] = a2
                self.has_c_est[refresh_mask] = True

        # Now shift anchors and store refreshed state
        super().update_cache(refresh_mask, x_refreshed, v_refreshed, t)


def build_policy(
    method: str,
    eps: float = 0.5,
    interval: int = 2,
    warmup_steps: int = 2,
    cooldown_steps: int = 1,
    ema_beta: float = 0.5,
    offline_t_grid: Optional[np.ndarray] = None,
    offline_alpha2: Optional[np.ndarray] = None,
) -> CachingPolicy:
    """Factory helper for all reference control, ablation, and DemoCache policies."""
    m = method.lower()
    if m in ("full", "reduced"):
        return FullPolicy()
    if m == "static":
        return StaticPeriodicPolicy(interval=interval, warmup_steps=warmup_steps, cooldown_steps=cooldown_steps)
    if m == "fixed_taylor":
        return FixedTaylorPolicy(interval=interval, warmup_steps=warmup_steps, cooldown_steps=cooldown_steps)
    if m == "offline_d2":
        return DemoCachePolicy(
            tau=eps,
            online=False,
            warmup_steps=warmup_steps,
            cooldown_steps=cooldown_steps,
            offline_t_grid=offline_t_grid,
            offline_alpha2=offline_alpha2,
        )
    if m == "democache_raw":
        return DemoCachePolicy(
            tau=eps, online=True, ema_beta=0.0, warmup_steps=warmup_steps, cooldown_steps=cooldown_steps
        )
    if m in ("democache_w3", "democache"):
        return DemoCachePolicy(
            tau=eps, online=True, ema_beta=ema_beta, warmup_steps=warmup_steps, cooldown_steps=cooldown_steps
        )
    raise ValueError(f"Unknown caching method: {method}")
