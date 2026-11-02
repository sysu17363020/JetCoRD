"""bgrej_losses.py — Two new distillation losses targeting bg-rejection.

Both losses operate on the *final fused logits* (after RAI) so that the
gate + student + teacher all receive gradient signal that is correlated
with the metric we actually report (1/eps_bg at fixed signal eff).

  HND  — Hard-Negative-aware Distillation
         Anti-distillation on (y == bg) ∧ (teacher_D_high) samples:
         actively *push down* student's binary discriminant on the same
         background jets the teacher mis-ranks as signal. This directly
         targets the high-purity tail (Hqql@0.99, Tbl@0.995, b-vs-c@0.77)
         where 1/eps_bg lives.

  PWP  — Per-Working-Point Quantile-Surrogate Loss
         Differentiable surrogate for bg-rej at fixed sig-eff. Uses a
         soft (sigmoid) approximation of the indicator I[D_bg >= tau]
         after a soft-quantile of D_sig.  Quantiles used at TRAIN TIME
         are deliberately DISJOINT from the working points we REPORT
         (e.g. train on {0.3, 0.5, 0.7, 0.9}; report at 0.77 / 0.99 /
         0.995), so the loss measures the same underlying quantity but
         does NOT memorise the test-time threshold.

Both losses share a private helper, `_binary_disc(logits, sig, bg)`,
which computes D = P_sig / (P_sig + P_bg) in the standard weaver/ParT
OvO convention used elsewhere in this codebase.

All losses are written so they default to zero contribution (return
torch.zeros((), device=...) when the per-pair subset is empty) — safe
to use inside autocast and with mixed-precision GradScaler.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
@dataclass
class BgRejConfig:
    # Whether each loss is active.
    hnd_enabled:   bool = False
    pwp_enabled:   bool = False

    # ------ HND options ------
    # Threshold on the teacher's binary discriminant; we consider a true-bg
    # jet a 'hard negative' if D_teacher > hnd_teacher_thresh. Default 0.9
    # captures the top-decile-bg-jets where the teacher already fails.
    hnd_teacher_thresh: float = 0.9
    # Per-pair multiplicative weight on the HND term.
    hnd_weight: float = 0.1
    # Sigmoid sharpness for the soft step on (D_stu - margin_target):
    # higher = harder push, lower = smoother gradient. 8.0 is stable.
    hnd_sharpness: float = 8.0
    # We pull D_stu BELOW this target on hard negatives. 0.5 is the
    # "decision boundary"; lower = more aggressive (anti-distillation).
    hnd_target: float = 0.4

    # ------ PWP options ------
    # Set of TRAINING quantiles (disjoint from reported WPs).
    pwp_train_quantiles: Sequence[float] = field(
        default_factory=lambda: (0.30, 0.50, 0.70, 0.90))
    # Sigmoid sharpness in the soft step counting bg above threshold.
    pwp_sharpness: float = 20.0
    # Per-pair multiplicative weight on the PWP term.
    pwp_weight: float = 0.05
    # If a (sig, bg) pair has fewer than this many SIG jets in the batch,
    # we skip it (the soft quantile is unstable).
    pwp_min_sig: int = 8
    pwp_min_bg:  int = 8

    # ------ Per-domain class-pairs to optimise ------
    # ATLAS class indices: b=0, u=1, c=2  (verified against pp_output_*.h5,
    #   flavour_label 0→b, 1→u, 2→c; see PAPER2_REVISION_ARCHIVE.md §1 B3.
    #   NOTE the earlier "b=0,c=1,u=2" comment here was the old B1 convention.)
    # JC    class indices: QCD=0, Hbb=1, Hcc=2, Hgg=3, H4q=4,
    #                       Hqql=5, Zqq=6, Wqq=7, Tbqq=8, Tbl=9
    # Default: pairs whose 1/eps_bg we report in the paper, but we ONLY
    # use them for HND (which is hard-negative-mining, not threshold-aware).
    # PWP uses the same pairs with DIFFERENT thresholds (see above).
    # With the verified ATLAS order the pairs below read:
    #   (0,2)=b|bg=c, (0,1)=b|bg=u, (1,2)=u|bg=c, (1,0)=u|bg=b.
    atlas_pairs: Sequence[tuple[int, int]] = field(
        default_factory=lambda: ((0, 2), (0, 1), (1, 2), (1, 0)))
    jc_pairs:    Sequence[tuple[int, int]] = field(
        default_factory=lambda: ((1, 0), (2, 0), (3, 0), (4, 0),
                                  (5, 0), (6, 0), (7, 0), (8, 0), (9, 0)))
    # ----- Per-pair HND override -----
    # If non-empty, HND only activates on THESE pairs (overrides the domain
    # default).  PWP still uses the full atlas_pairs / jc_pairs.
    # Set to [] to keep the old behaviour (HND on all pairs).
    hnd_atlas_pairs: Sequence[tuple[int, int]] = field(default_factory=tuple)
    hnd_jc_pairs:    Sequence[tuple[int, int]] = field(default_factory=tuple)


# --------------------------------------------------------------------------- #
def _binary_disc(logits: torch.Tensor, sig: int, bg: int) -> torch.Tensor:
    """OvO binary discriminant D = P_sig / (P_sig + P_bg). Numerically stable
    via softmax over the two columns (avoids overflow on raw logits).
    """
    # (B, 2) two-class restricted softmax — equivalent to P/(P+P) when we
    # subtract the max and exponentiate inside softmax.
    two = torch.stack([logits[:, sig], logits[:, bg]], dim=-1)  # (B, 2)
    p = torch.softmax(two.float(), dim=-1)
    # D = p_sig / (p_sig + p_bg) = p_sig because they renormalise to 1.
    return p[:, 0]


def _soft_quantile(x: torch.Tensor, q: float, sharpness: float = 50.0) -> torch.Tensor:
    """Differentiable soft quantile via sigmoid-rank weighting.

    For a 1-D tensor `x` and quantile level q in (0, 1), returns the smooth
    estimator
        sum_i x_i * w_i,   w_i = softmax_j[-sharpness * |rank_i/N - (1-q)|]
    i.e. a weighted average of the elements closest to the (1-q)-th
    fractional rank, equivalent to torch.quantile in the limit
    sharpness -> infinity.

    Used to pick the threshold tau at fixed signal efficiency q without
    breaking the autograd graph.
    """
    x = x.float()
    N = x.numel()
    if N == 0:
        return x.new_zeros(())
    sorted_x, _ = torch.sort(x)
    # Fractional rank: 0 .. 1
    pos = torch.linspace(0.0, 1.0, N, device=x.device, dtype=x.dtype)
    target = 1.0 - q
    w = torch.softmax(-sharpness * (pos - target).abs(), dim=0)
    return (w * sorted_x).sum()


# --------------------------------------------------------------------------- #
def hnd_loss(logits: torch.Tensor,
             t_logits: torch.Tensor,
             y: torch.Tensor,
             pairs: Iterable[tuple[int, int]],
             cfg: BgRejConfig) -> tuple[torch.Tensor, dict]:
    """Hard-Negative-aware Distillation loss.

    For each pair (sig, bg) we identify true-bg jets that the *teacher*
    mis-ranks as having D_teacher > hnd_teacher_thresh. On those samples
    (and only those) we pull D_student < hnd_target with a sigmoid push:

        L_hnd[pair] = mean_i  sigmoid( sharpness · (D_stu_i - target) )

    This is the inverse of the teacher's mistake — the student is taught
    to actively *disagree* with the teacher on these jets. No gradient
    flows on teacher-correct samples (they get filtered out), so the
    loss leaves the easy mass distribution alone.
    """
    total = torch.zeros((), device=logits.device, dtype=logits.dtype)
    n_pairs_used = 0
    info: dict = {"n_hard_per_pair": {}}
    for sig, bg in pairs:
        # True-bg jets only
        mask_bg = (y == bg)
        if mask_bg.sum() < 2:
            continue
        D_t_bg = _binary_disc(t_logits[mask_bg], sig, bg).detach()
        hard = D_t_bg > cfg.hnd_teacher_thresh   # (n_bg,) bool
        n_hard = int(hard.sum().item())
        info["n_hard_per_pair"][f"{sig}_{bg}"] = n_hard
        if n_hard < 2:
            continue
        # Student D on the same jets
        D_s = _binary_disc(logits[mask_bg], sig, bg)        # (n_bg,)
        D_s_hard = D_s[hard]                                # (n_hard,)
        # Sigmoid push: penalise samples with D_s > target.
        push = torch.sigmoid(cfg.hnd_sharpness * (D_s_hard - cfg.hnd_target))
        total = total + push.mean().to(total.dtype)
        n_pairs_used += 1
    if n_pairs_used > 0:
        total = total / float(n_pairs_used)
    info["n_pairs"] = n_pairs_used
    return cfg.hnd_weight * total, info


def pwp_loss(logits: torch.Tensor,
             t_logits: torch.Tensor,
             y: torch.Tensor,
             pairs: Iterable[tuple[int, int]],
             cfg: BgRejConfig) -> tuple[torch.Tensor, dict]:
    """Per-Working-Point Quantile-Surrogate Loss.

    For each pair (sig, bg) and each training quantile q in pwp_train_quantiles:
        D_s_sig = D_student[y == sig]
        D_s_bg  = D_student[y == bg]
        tau     = soft_quantile(D_s_sig, q)
        eps_bg_soft = mean_i sigmoid( sharpness · (D_s_bg_i - tau) )
        L_pwp[pair, q] = -log(1 / eps_bg_soft + 1e-6)
                        = log(eps_bg_soft + 1e-6)

    Note: t_logits is NOT used for the loss itself (only for diagnostics
    can return teacher's eps_bg). The student is rewarded for reducing
    its own background efficiency at fixed signal efficiency, which is
    exactly the metric we report — just at DIFFERENT q values.
    """
    total = torch.zeros((), device=logits.device, dtype=logits.dtype)
    n_terms = 0
    info: dict = {"eps_bg_per_pair_q": {}}
    for sig, bg in pairs:
        sig_mask = (y == sig)
        bg_mask  = (y == bg)
        if sig_mask.sum() < cfg.pwp_min_sig or bg_mask.sum() < cfg.pwp_min_bg:
            continue
        # Compute student D on the two subsets (cast to fp32 for numerical
        # stability of the soft quantile + sigmoid step).
        # We slice from the full logits tensor before binary_disc so the
        # gradient path goes through the full model output.
        D_s_sig = _binary_disc(logits[sig_mask], sig, bg).float()
        D_s_bg  = _binary_disc(logits[bg_mask],  sig, bg).float()
        for q in cfg.pwp_train_quantiles:
            tau = _soft_quantile(D_s_sig, float(q))
            # Soft count of bg jets with D_s_bg >= tau (normalised by |bg|).
            eps_bg_soft = torch.sigmoid(cfg.pwp_sharpness * (D_s_bg - tau)).mean()
            # Avoid log(0); +1e-6 acts as a floor and bounds gradient.
            term = torch.log(eps_bg_soft + 1e-6)
            total = total + term.to(total.dtype)
            n_terms += 1
            info["eps_bg_per_pair_q"][f"{sig}_{bg}_q{q:.2f}"] = float(eps_bg_soft.detach())
    if n_terms > 0:
        total = total / float(n_terms)
    info["n_terms"] = n_terms
    return cfg.pwp_weight * total, info


# --------------------------------------------------------------------------- #
class BgRejLoss(nn.Module):
    """Convenience wrapper exposing HND + PWP behind a single `.forward()`."""

    def __init__(self, cfg: BgRejConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self,
                logits: torch.Tensor,
                t_logits: torch.Tensor,
                y: torch.Tensor,
                domain: str) -> tuple[torch.Tensor, dict]:
        """Return total bg-rej-aware loss + per-component info dict."""
        cfg = self.cfg
        if domain == "atlas":
            all_pairs = cfg.atlas_pairs
            hnd_pairs = cfg.hnd_atlas_pairs if cfg.hnd_atlas_pairs else all_pairs
        elif domain == "jc":
            all_pairs = cfg.jc_pairs
            hnd_pairs = cfg.hnd_jc_pairs if cfg.hnd_jc_pairs else all_pairs
        else:
            raise ValueError(f"unknown domain={domain!r}")

        total = torch.zeros((), device=logits.device, dtype=logits.dtype)
        info: dict = {}
        if cfg.hnd_enabled:
            L_hnd, info_hnd = hnd_loss(logits, t_logits, y, hnd_pairs, cfg)
            total = total + L_hnd
            info["hnd"] = float(L_hnd.detach())
            info["hnd_info"] = info_hnd
        if cfg.pwp_enabled:
            L_pwp, info_pwp = pwp_loss(logits, t_logits, y, all_pairs, cfg)
            total = total + L_pwp
            info["pwp"] = float(L_pwp.detach())
            info["pwp_info"] = info_pwp
        return total, info


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("== bgrej_losses smoke test ==")
    torch.manual_seed(0)
    B, Ca, Cj = 256, 3, 10

    # Make ATLAS logits where teacher and student disagree on b-vs-c
    s_logits_a = torch.randn(B, Ca, requires_grad=True)
    t_logits_a = torch.randn(B, Ca) * 2.0
    y_a = torch.randint(0, Ca, (B,))

    cfg = BgRejConfig(hnd_enabled=True, pwp_enabled=True,
                      hnd_weight=0.1, pwp_weight=0.05)
    loss_mod = BgRejLoss(cfg)
    L_a, info_a = loss_mod(s_logits_a, t_logits_a, y_a, "atlas")
    print(f"  ATLAS  L={L_a.item():.5f}  info_keys={list(info_a.keys())}")
    L_a.backward()
    g = s_logits_a.grad.abs().sum().item()
    print(f"  ATLAS  |grad(s_logits)|={g:.5f}  finite={torch.isfinite(s_logits_a.grad).all().item()}")

    # JC pass
    s_logits_j = torch.randn(B, Cj, requires_grad=True)
    t_logits_j = torch.randn(B, Cj) * 2.0
    y_j = torch.randint(0, Cj, (B,))
    L_j, info_j = loss_mod(s_logits_j, t_logits_j, y_j, "jc")
    print(f"  JC     L={L_j.item():.5f}  info_keys={list(info_j.keys())}")
    L_j.backward()
    g = s_logits_j.grad.abs().sum().item()
    print(f"  JC     |grad(s_logits)|={g:.5f}  finite={torch.isfinite(s_logits_j.grad).all().item()}")

    # Test HND-only and PWP-only (independent ablation)
    cfg2 = BgRejConfig(hnd_enabled=True, pwp_enabled=False)
    L2, _ = BgRejLoss(cfg2)(s_logits_a.detach().requires_grad_(),
                              t_logits_a, y_a, "atlas")
    print(f"  HND-only:  L={L2.item():.5f}")

    cfg3 = BgRejConfig(hnd_enabled=False, pwp_enabled=True)
    L3, _ = BgRejLoss(cfg3)(s_logits_a.detach().requires_grad_(),
                              t_logits_a, y_a, "atlas")
    print(f"  PWP-only:  L={L3.item():.5f}")

    # Sanity: soft quantile -> torch.quantile as sharpness -> inf
    print()
    print("== soft_quantile vs torch.quantile ==")
    x = torch.randn(2048).cumsum(0)
    for q in (0.3, 0.5, 0.7, 0.9, 0.99):
        sq = _soft_quantile(x, q, sharpness=500.0).item()
        hq = torch.quantile(x, 1.0 - q).item()
        print(f"  q={q:.2f}  soft={sq:.4f}  hard={hq:.4f}  diff={abs(sq-hq):.4f}")

    print("\nSMOKE OK")
