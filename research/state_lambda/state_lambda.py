"""Reconstruction of Team-12 report's PPO-Lag-State-Lambda local penalty.

NOT recovered historical source code. A minimal independently testable algorithm
component consistent with the described structure, not a reproduction of the
report's numerical results without retraining.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class StateLambdaConfig:
    alpha: float = 0.5
    beta: float = 0.5
    lambda_max: float = 10.0
    normalize_signals: bool = True
    eps: float = 1e-6


def effective_lambda(global_lambda: float | torch.Tensor,
                     cost_value: torch.Tensor,
                     cost_target: torch.Tensor,
                     cfg: StateLambdaConfig = StateLambdaConfig()) -> torch.Tensor:
    """Risk-aware per-sample multiplier; use only during policy actor updates.

    Risk proxy: nonnegative V_cost(s).
    Uncertainty proxy: abs(bootstrap target - V_cost(s)); this is a
    prediction/TD residual proxy, NOT a calibrated epistemic uncertainty.

    Under the reconstructed formula, lambda_i is lambda_global multiplied
    by (1 + alpha * normalized_risk + beta * normalized_residual), then
    clipped. The source report does not unambiguously export the numerical
    coefficients or all details of the original implementation.
    """
    v = cost_value.reshape(-1).detach()
    target = cost_target.reshape(-1).detach()
    assert v.shape == target.shape, 'cost_value and cost_target must match'
    risk = v.clamp_min(0)
    residual = (target - v).abs()
    if cfg.normalize_signals:
        risk = risk / (risk.mean() + cfg.eps)
        residual = residual / (residual.mean() + cfg.eps)
    g = torch.as_tensor(global_lambda, dtype=v.dtype, device=v.device).detach()
    result = g * (1.0 + cfg.alpha * (risk - 1.0) + cfg.beta * (residual - 1.0)) if cfg.normalize_signals else g * (1.0 + cfg.alpha * risk + cfg.beta * residual)
    return result.clamp(min=0.0, max=cfg.lambda_max).detach()


def mixed_advantage(adv_reward: torch.Tensor, adv_cost: torch.Tensor,
                    lam_eff: torch.Tensor) -> torch.Tensor:
    """Match OmniSafe PPOLag advantage convention: (A_r-lambda*A_c)/(1+lambda)."""
    a_r = adv_reward.reshape(-1)
    a_c = adv_cost.reshape(-1)
    lam = lam_eff.reshape(-1).detach()
    assert a_r.shape == a_c.shape == lam.shape
    return (a_r - lam * a_c) / (1.0 + lam)
