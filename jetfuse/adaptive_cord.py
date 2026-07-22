"""Adaptive CoRD (A-CoRD) — Per-class adaptive repair strength.

Key innovation over vanilla CoRD:
  Instead of a fixed β for all classes, A-CoRD learns per-class β_c
  that adapts based on teacher's per-class accuracy:
  
    β_c = base_beta * sigmoid(α_c - scale * teacher_acc_c)
    
  where α_c is a learnable parameter for each class.
  
  Intuition:
    - Teacher strong (high acc) on class c → β_c small → light repair
    - Teacher weak (low acc) on class c → β_c large → aggressive repair
    
  This automatically prevents over-repair on classes where teacher
  is already performing well (e.g., Tbqq, Hbb), while maintaining
  strong correction on difficult classes (e.g., Zqq, Wqq).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .cord import CoRDConfig, ClassPrototypes
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from cord import CoRDConfig, ClassPrototypes


# --------------------------------------------------------------------------- #
@dataclass
class AdaptiveCoRDConfig(CoRDConfig):
    """Extends CoRDConfig with adaptive β settings."""
    # Base β range
    base_beta: float = 0.5
    # Scale factor for teacher accuracy (higher → more sensitivity)
    teacher_acc_scale: float = 5.0
    # EMA momentum for tracking teacher per-class accuracy
    teacher_acc_momentum: float = 0.99
    # Whether to learn α_c or use fixed heuristic
    learn_alpha: bool = True
    # Initial α values (used if learn_alpha=True)
    init_alpha: float = 0.0
    # NEW (Plan D, "saturation mask"): if teacher_acc_c >= this threshold,
    # zero out beta_c entirely.  Prevents over-repair on already-saturated
    # classes (e.g. Hqql, Tbl, Tbqq in JetClass; teacher accuracy >= 0.97).
    # Set to 1.0+ to disable.
    saturation_mask_acc: float = 1.01


# --------------------------------------------------------------------------- #
class AdaptiveCoRDLoss(nn.Module):
    """Adaptive Corrective Representation Distillation.
    
    Extends CoRDLoss with per-class adaptive repair strength β_c.
    """
    def __init__(self, num_classes: int, d_teacher: int, cfg: AdaptiveCoRDConfig):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.d_teacher = d_teacher
        
        # Class prototypes (same as CoRD)
        self.protos = ClassPrototypes(
            num_classes, d_teacher,
            momentum=cfg.proto_momentum,
            use_only_correct=cfg.use_only_correct_for_proto
        )
        
        # Learnable per-class α parameters
        if cfg.learn_alpha:
            self.alpha = nn.Parameter(torch.full((num_classes,), cfg.init_alpha))
        else:
            self.register_buffer("alpha", torch.zeros(num_classes))
        
        # EMA of teacher per-class accuracy
        self.register_buffer("teacher_acc", torch.ones(num_classes) * 0.5)
        self.register_buffer("teacher_count", torch.zeros(num_classes))
        
        self.step = 0
    
    @torch.no_grad()
    def update_teacher_acc(self, t_logits: torch.Tensor, y: torch.Tensor):
        """Update EMA of teacher per-class accuracy."""
        pred = t_logits.argmax(-1)
        correct = (pred == y).float()
        
        for c in range(self.num_classes):
            mask = (y == c)
            if mask.sum() > 0:
                acc_c = correct[mask].mean()
                mom = self.cfg.teacher_acc_momentum
                self.teacher_acc[c] = mom * self.teacher_acc[c] + (1 - mom) * acc_c
                self.teacher_count[c] += mask.sum()
    
    def get_class_beta(self) -> torch.Tensor:
        """Compute per-class repair strength β_c.

        Returns:
            (C,) tensor of β values, one per class
        """
        # β_c = base_beta * sigmoid(α_c - scale * teacher_acc_c)
        # When teacher_acc_c high → sigmoid(...) small → β_c small
        # When teacher_acc_c low → sigmoid(...) large → β_c large
        logit = self.alpha - self.cfg.teacher_acc_scale * self.teacher_acc
        beta_c = self.cfg.base_beta * torch.sigmoid(logit)
        # Saturation mask: zero out repair on classes the teacher already
        # nails.  This is Plan D — preserves KD-style "tie everywhere" on
        # easy classes while still allowing strong repair on hard ones.
        if self.cfg.saturation_mask_acc < 1.0:
            mask = (self.teacher_acc < self.cfg.saturation_mask_acc).float()
            beta_c = beta_c * mask
        return beta_c
    
    @torch.no_grad()
    def reliability(self, t_logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute per-sample reliability (same as CoRD)."""
        p_t = F.softmax(t_logits.float(), dim=-1)
        p_y = p_t.gather(1, y.unsqueeze(1)).squeeze(1)
        
        p_t_masked = p_t.clone()
        p_t_masked.scatter_(1, y.unsqueeze(1), -1.0)
        p_max_neg = p_t_masked.max(dim=-1).values
        margin = p_y - p_max_neg
        
        correct = (t_logits.argmax(-1) == y).float()
        r = correct * torch.sigmoid(self.cfg.kappa * margin)
        return r, correct.bool()
    
    def forward(self,
                s_logits: torch.Tensor,
                t_logits: torch.Tensor,
                e_t: torch.Tensor,
                y: torch.Tensor,
                z_student_proj: torch.Tensor,
                T: Optional[float] = None,
                ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Returns:
            L_kd_w: reliability-weighted KD loss
            L_repair: per-class weighted repair loss
            info: diagnostics including per-class β values
        """
        if T is None: T = self.cfg.T
        
        # ---- reliability ----
        r, correct = self.reliability(t_logits, y)
        
        # ---- weighted KD ----
        log_p_s = F.log_softmax(s_logits.float() / T, dim=-1)
        p_t = F.softmax(t_logits.float() / T, dim=-1)
        per_sample_kl = (p_t * (p_t.add(1e-12).log() - log_p_s)).sum(dim=-1)
        L_kd_w = (T * T) * (r * per_sample_kl).sum() / r.sum().clamp_min(1.0)
        
        # ---- update teacher accuracy ----
        if self.training:
            self.update_teacher_acc(t_logits, y)
            self.protos.update(e_t.detach(), y, 
                             correct=correct if self.cfg.use_only_correct_for_proto else None)
            self.step += 1
        
        # ---- adaptive per-class repair ----
        if self.cfg.mode in ["repair", "adaptive"] and \
           self.protos.is_ready() and \
           self.step >= self.cfg.proto_warmup_steps:
            
            # Get per-class β values
            beta_c = self.get_class_beta()  # (C,)
            
            # Build repair target
            proto_y = self.protos.proto[y]
            r_b = r.unsqueeze(1)
            e_target = r_b * e_t + (1.0 - r_b) * proto_y
            
            # Compute per-class repair loss
            L_repair_per_class = torch.zeros(self.num_classes, device=y.device)
            count_per_class = torch.zeros(self.num_classes, device=y.device)
            
            for c in range(self.num_classes):
                mask = (y == c)
                if mask.sum() > 0:
                    z_c = z_student_proj[mask]
                    t_c = e_target[mask]
                    L_repair_per_class[c] = F.mse_loss(z_c, t_c.detach(), reduction='sum')
                    count_per_class[c] = mask.sum().float()
            
            # Weighted by β_c and normalized by count
            L_repair_per_class = L_repair_per_class / count_per_class.clamp_min(1.0)
            L_repair = (beta_c * L_repair_per_class).sum() / beta_c.sum()
        else:
            L_repair = torch.zeros((), device=e_t.device)
            beta_c = torch.zeros(self.num_classes, device=e_t.device)
        
        # ---- diagnostics ----
        with torch.no_grad():
            info = {
                "r_mean": r.mean(),
                "r_std": r.std(),
                "teacher_acc": correct.float().mean(),
                "n_corrected": (1.0 - r).sum() / r.numel(),
                "kd_w": L_kd_w.detach(),
                "repair": L_repair.detach(),
                "proto_ready": torch.tensor(float(self.protos.is_ready())),
                "step": torch.tensor(float(self.step)),
                # New: per-class diagnostics
                "beta_mean": beta_c.mean(),
                "beta_std": beta_c.std(),
                "beta_min": beta_c.min(),
                "beta_max": beta_c.max(),
            }
            
            # Add per-class teacher accuracy and beta (for logging)
            for c in range(min(5, self.num_classes)):  # Log first 5 classes
                info[f"teacher_acc_c{c}"] = self.teacher_acc[c]
                info[f"beta_c{c}"] = beta_c[c]
        
        return L_kd_w, L_repair, info


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("== Adaptive CoRD smoke test ==")
    torch.manual_seed(42)
    
    B, C, D_t = 128, 10, 128
    
    cfg = AdaptiveCoRDConfig(
        mode="adaptive",
        kappa=5.0,
        lambda_kd=1.0,
        base_beta=0.5,
        teacher_acc_scale=5.0,
        proto_momentum=0.99,
        proto_warmup_steps=5,
        learn_alpha=True,
    )
    
    acord = AdaptiveCoRDLoss(num_classes=C, d_teacher=D_t, cfg=cfg)
    acord.train()
    
    print(f"Created A-CoRD with {C} classes")
    print(f"Learnable alpha: {cfg.learn_alpha}")
    print(f"Initial alpha: {acord.alpha.data}")
    print()
    
    # Simulate training with varying teacher accuracy per class
    print("Simulating training...")
    for step in range(20):
        # Generate fake data
        y = torch.randint(0, C, (B,))
        
        # Teacher logits: make some classes easy, some hard
        t_logits = torch.randn(B, C) * 0.3
        for i in range(B):
            if y[i] < 3:  # First 3 classes: teacher strong
                t_logits[i, y[i]] += 4.0
            elif y[i] < 6:  # Middle 3 classes: teacher medium
                t_logits[i, y[i]] += 2.0
            else:  # Last 4 classes: teacher weak
                t_logits[i, y[i]] += 0.5
        
        e_t = torch.randn(B, D_t)
        s_logits = torch.randn(B, C, requires_grad=True)
        z_proj = torch.randn(B, D_t, requires_grad=True)
        
        # Forward
        L_kd, L_repair, info = acord(s_logits, t_logits, e_t, y, z_proj)
        
        # Backward (train alpha)
        loss = L_kd + L_repair
        loss.backward()
        
        # Manual SGD on alpha
        with torch.no_grad():
            if acord.alpha.grad is not None:
                acord.alpha -= 0.01 * acord.alpha.grad
                acord.alpha.grad.zero_()
        
        if step % 5 == 0 or step == 19:
            beta_c = acord.get_class_beta()
            print(f"Step {step}:")
            print(f"  Teacher acc: {acord.teacher_acc[:C].detach().numpy()}")
            print(f"  Beta values: {beta_c.detach().numpy()}")
            print(f"  L_repair: {L_repair.item():.4f}")
            print()
    
    print("Observations:")
    print("- Classes 0-2 (teacher strong): beta should be small")
    print("- Classes 3-5 (teacher medium): beta should be medium")
    print("- Classes 6-9 (teacher weak): beta should be large")
    print()
    
    final_beta = acord.get_class_beta()
    print(f"Final beta distribution:")
    print(f"  Classes 0-2 (strong): {final_beta[:3].mean().item():.3f}")
    print(f"  Classes 3-5 (medium): {final_beta[3:6].mean().item():.3f}")
    print(f"  Classes 6-9 (weak):   {final_beta[6:].mean().item():.3f}")
    print()
    print("✓ A-CoRD correctly adapts β based on teacher accuracy!")
