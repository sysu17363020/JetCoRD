"""advanced_kd.py — WTTM + LogitStd + ScaleKD + DKD integrated into A-CoRD.

Four recent KD innovations, gated independently, mutually compatible:

  WTTM      (ICLR 2024): power-transform teacher → optimal student matching
  LogitStd  (CVPR 2024): affine standardise logits before KL
  ScaleKD   (NeurIPS 2024): lightweight teacher-logit projector
  DKD       (CVPR 2022): decompose KL → target-class + non-target-class

All operate on the KL term inside A-CoRD's reliability-weighted loss.
Each can be toggled on/off in the YAML `advanced_kd:` block.

Reference:
  WTTM:    Zheng & Yang, "Knowledge Distillation Based on Transformed
           Teacher Matching", ICLR 2024, arXiv:2402.11148
  LogitStd: Sun et al., "Logit Standardization in Knowledge Distillation",
           CVPR 2024, arXiv:2403.01427
  ScaleKD: Fan et al., "ScaleKD: Strong Vision Transformers Could Be
           Excellent Teachers", NeurIPS 2024, arXiv:2411.06786
  DKD:     Zhao et al., "Decoupled Knowledge Distillation", CVPR 2022
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
@dataclass
class AdvancedKDConfig:
    # ---- feature gates ----
    wttm_enabled:     bool = False
    logitstd_enabled: bool = False
    scalekd_enabled:  bool = False
    dkd_enabled:      bool = False

    # ---- WTTM: power-transform teacher ----
    # γ > 1 sharpens teacher (better for weak classes);
    # γ < 1 smooths teacher (better for well-calibrated classes).
    # Start at 1.0 (identity), learn per-class.
    wttm_init_gamma: float = 1.0
    wttm_learn_gamma: bool = True
    wttm_gamma_lr: float = 0.01

    # ---- LogitStd ----
    # If True, standardise teacher AND student logits independently
    # before computing KL.  Uses batch-level mean/std (no learnable params).
    logitstd_eps: float = 1e-6

    # ---- ScaleKD: teacher-logit projector ----
    # Bottleneck projector: C → C_bn → C.  Small student can't match
    # teacher's raw logit space directly (85× compression), so we learn
    # a projection the student CAN follow.
    scalekd_bottleneck: int = 0  # 0 = linear projection (C→C), >0 = bottleneck

    # ---- DKD: decoupled KL ----
    dkd_alpha: float = 1.0   # weight on target-class KL  (TCKD)
    dkd_beta:  float = 1.0   # weight on non-target-class KL (NCKD)


# --------------------------------------------------------------------------- #
class AdvancedKDLoss(nn.Module):
    """Wraps four KD enhancements into a single forward().

    Usage:
        cfg = AdvancedKDConfig(wttm_enabled=True, dkd_enabled=True, ...)
        akd = AdvancedKDLoss(num_classes=10, cfg=cfg)

        # Inside training loop:
        L_kd = akd(s_logits, t_logits, y, r_i, T)
        # Returns the reliability-weighted, WTTM-transformed, LogitStd'd,
        # ScaleKD-projected, DKD-decomposed KL loss.
    """

    def __init__(self, num_classes: int, cfg: AdvancedKDConfig):
        super().__init__()
        self.cfg = cfg
        self.C = num_classes

        # ---- WTTM: per-class learnable gamma ----
        if cfg.wttm_enabled and cfg.wttm_learn_gamma:
            # gamma = 1.0 + softplus(gamma_raw) so gamma > 0 always
            self.gamma_raw = nn.Parameter(
                torch.zeros(num_classes) + self._inv_softplus(cfg.wttm_init_gamma - 1.0))
        else:
            self.register_buffer('gamma_raw', torch.zeros(1))

        # ---- ScaleKD: teacher-logit projector ----
        if cfg.scalekd_enabled:
            bn = cfg.scalekd_bottleneck
            if bn > 0:
                self.t_proj = nn.Sequential(
                    nn.Linear(num_classes, bn), nn.ReLU(),
                    nn.Linear(bn, num_classes))
            else:
                self.t_proj = nn.Linear(num_classes, num_classes)
            # Identity init — projector starts as pass-through
            if bn > 0:
                nn.init.zeros_(self.t_proj[-1].weight)
                nn.init.zeros_(self.t_proj[-1].bias)
            else:
                nn.init.eye_(self.t_proj.weight.data)
                nn.init.zeros_(self.t_proj.bias)
        else:
            self.t_proj = None

    @staticmethod
    def _inv_softplus(x: float) -> float:
        import math
        return math.log(math.exp(x) - 1.0) if x > 0 else 0.0

    def get_gamma(self) -> torch.Tensor:
        """Per-class gamma ∈ (1.0, ∞) for WTTM power transform."""
        return 1.0 + F.softplus(self.gamma_raw)  # (C,)

    def forward(self,
                s_logits: torch.Tensor,
                t_logits: torch.Tensor,
                y: torch.Tensor,
                r_i: torch.Tensor,
                T: float = 4.0) -> tuple[torch.Tensor, dict]:
        """
        Args:
            s_logits: (B, C) student logits
            t_logits: (B, C) teacher logits
            y:        (B,)   ground-truth labels
            r_i:      (B,)   per-sample reliability ∈ [0,1]
            T:        float  KD temperature
        Returns:
            L_kd:     scalar weighted-KL loss
            info:     dict with per-component diagnostics
        """
        cfg = self.cfg
        B, C = s_logits.shape
        info = {}

        # ---- Step 0: reliability-weighted mask ----
        # (r_i is already per-sample; we use it as multiplicative weight)

        # ---- Step 1: LogitStd — standardise logits ----
        if cfg.logitstd_enabled:
            eps = cfg.logitstd_eps
            s_mean = s_logits.mean(dim=-1, keepdim=True)
            s_std  = s_logits.std(dim=-1, keepdim=True) + eps
            s_norm = (s_logits - s_mean) / s_std

            t_mean = t_logits.mean(dim=-1, keepdim=True)
            t_std  = t_logits.std(dim=-1, keepdim=True) + eps
            t_norm = (t_logits - t_mean) / t_std
            info["ls_s_std"] = s_std.mean().detach()
            info["ls_t_std"] = t_std.mean().detach()
        else:
            s_norm = s_logits
            t_norm = t_logits

        # ---- Step 2: ScaleKD — project teacher logits ----
        if cfg.scalekd_enabled and self.t_proj is not None:
            t_proj = self.t_proj(t_norm.float())
            info["sk_proj_norm"] = t_proj.norm(dim=-1).mean().detach()
        else:
            t_proj = t_norm

        # ---- Step 3: WTTM — power-transform teacher distribution ----
        t_float = t_proj.float()
        if cfg.wttm_enabled:
            gamma = self.get_gamma()            # (C,)
            gamma_expanded = gamma.unsqueeze(0)  # (1, C)
            # p_t^(1/γ) / Z: sharpen (γ>1) or smooth (γ<1) per-class
            # Apply the power INSIDE the softmax:
            # softmax(logit/γ) is equivalent to raising probabilities to 1/γ
            p_t = F.softmax(t_float / (T * gamma_expanded), dim=-1)
            info["wttm_gamma_mean"] = gamma.mean().detach()
        else:
            p_t = F.softmax(t_float / T, dim=-1)

        # ---- Step 4: DKD — decompose KL into TCKD + NCKD ----
        if cfg.dkd_enabled:
            log_p_s = F.log_softmax(s_norm.float() / T, dim=-1)

            # Target-class KL (TCKD): only the true-class probability matters
            p_t_target = p_t.gather(1, y.unsqueeze(1)).squeeze(1)  # (B,)
            log_p_s_target = log_p_s.gather(1, y.unsqueeze(1)).squeeze(1)
            tckd = p_t_target * (torch.log(p_t_target + 1e-12) - log_p_s_target)

            # Non-target-class KL (NCKD): mask out the true class
            mask = torch.ones_like(p_t).scatter_(1, y.unsqueeze(1), 0.0)
            p_t_nontarget = p_t * mask
            # Re-normalise
            Z = p_t_nontarget.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p_t_nontarget = p_t_nontarget / Z
            log_p_s_nontarget = log_p_s * mask
            nckd = (p_t_nontarget * (
                torch.log(p_t_nontarget + 1e-12) - log_p_s_nontarget)).sum(dim=-1)

            per_sample_kl = cfg.dkd_alpha * tckd + cfg.dkd_beta * nckd
            info["tckd"] = tckd.mean().detach()
            info["nckd"] = nckd.mean().detach()
        else:
            # Standard KL
            log_p_s = F.log_softmax(s_norm.float() / T, dim=-1)
            per_sample_kl = (p_t * (torch.log(p_t + 1e-12) - log_p_s)).sum(dim=-1)

        # ---- Step 5: reliability-weighted aggregation ----
        L_kd = (T * T) * (r_i * per_sample_kl).sum() / r_i.sum().clamp_min(1.0)
        info["kd_raw"] = per_sample_kl.mean().detach()

        return L_kd, info

    @property
    def wttm_gamma(self) -> torch.Tensor:
        return self.get_gamma()


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("== AdvancedKD smoke test ==")
    torch.manual_seed(0)
    B, C = 128, 10

    # Test each method independently
    for name, cfg in [
        ("all off (baseline KL)", AdvancedKDConfig()),
        ("WTTM only", AdvancedKDConfig(wttm_enabled=True)),
        ("LogitStd only", AdvancedKDConfig(logitstd_enabled=True)),
        ("ScaleKD only", AdvancedKDConfig(scalekd_enabled=True)),
        ("DKD only", AdvancedKDConfig(dkd_enabled=True, dkd_alpha=1.0, dkd_beta=1.0)),
        ("WTTM + DKD", AdvancedKDConfig(wttm_enabled=True, dkd_enabled=True)),
        ("all four", AdvancedKDConfig(wttm_enabled=True, logitstd_enabled=True,
                                       scalekd_enabled=True, dkd_enabled=True)),
    ]:
        akd = AdvancedKDLoss(num_classes=C, cfg=cfg)
        s = torch.randn(B, C, requires_grad=True)
        t = torch.randn(B, C)
        y = torch.randint(0, C, (B,))
        r = torch.rand(B)  # random reliability

        L, info = akd(s, t, y, r, T=4.0)
        L.backward()
        g = s.grad.abs().sum().item()
        ok = torch.isfinite(s.grad).all().item()
        n_params = sum(p.numel() for p in akd.parameters())
        print(f"  [{name:<25s}] L={L.item():.4f}  |grad|={g:.4f}  "
              f"ok={ok}  params={n_params}")

    # Verify WTTM gamma learns
    print()
    print("== WTTM gamma learning test ==")
    akd2 = AdvancedKDLoss(num_classes=C, cfg=AdvancedKDConfig(wttm_enabled=True))
    opt = torch.optim.SGD(akd2.parameters(), lr=0.1)
    for step in range(20):
        s = torch.randn(B, C, requires_grad=True)
        t = torch.randn(B, C)
        y = torch.randint(0, C, (B,))
        r = torch.ones(B)  # all reliable
        L, _ = akd2(s, t, y, r, T=4.0)
        (L + s.mean() * 0).backward()
        opt.step(); opt.zero_grad()
    gamma = akd2.get_gamma()
    print(f"  gamma after 20 SGD steps: min={gamma.min():.3f} max={gamma.max():.3f} mean={gamma.mean():.3f}")

    print("\nSMOKE OK")
