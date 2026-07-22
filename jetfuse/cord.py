"""CoRD — Corrective Representation Distillation.

Core idea (your insight):
  Teachers are not perfect oracles. Their hidden representation e_t and
  their logits both encode systematic errors. Naive distillation propagates
  these errors into the student, capping the student's accuracy at the
  teacher's. To break that ceiling, the student must:

    1. Recognize when the teacher is right vs wrong (per-sample reliability)
    2. Imitate strongly when teacher is right (soft target)
    3. Actively CORRECT the teacher's representation when wrong
       (pull the latent toward the true class's natural region)

Two operating modes:
  • CoRD-Soft   : reliability-weighted KD only (no representation correction)
                  L = CE + λ_kd · r_i · KD + 0 · L_repair
  • CoRD-Repair : full pipeline (weighted KD + representation repair)
                  L = CE + λ_kd · r_i · KD + β · L_repair

Repair target construction (no teacher head needed):
  We maintain EMA class prototypes μ_c ∈ R^{D_teacher} for each true class,
  built from the (e_t, y_true) pairs of samples WHERE THE TEACHER WAS RIGHT
  (so prototypes are clean). For samples where the teacher was wrong, we
  build a "corrected target":

      e_target = (1 - r_i) · μ_{y_i}  +  r_i · e_t

  i.e., when teacher correct (r→1) the target is e_t itself; when teacher
  wrong (r→0) the target is the clean prototype of the true class.

  The student backbone output z is projected back to teacher space via an
  EmbeddingAdapter (already in losses.py), and matched to e_target by MSE.

Why prototypes instead of teacher-head gradients?
  - No need to load teacher classifier (cleaner, more portable)
  - Prototypes denoise: built only from teacher-correct samples
  - Class-prototype targets are a stable signal (gradient-based correction
    is unstable when student z is far from teacher manifold)

Reliability score:
  r_i = 1[ŷ_t == y] · σ(κ · m_t)
  where m_t = p_t[y] - max_{c≠y} p_t[c] is the teacher's margin on truth.
  When teacher is right and confident: r_i → 1
  When teacher is wrong:               r_i = 0 (indicator kills it)
  When teacher is right but unsure:    r_i ∈ (0, 0.5)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
@dataclass
class CoRDConfig:
    mode: str = "repair"               # "off" | "soft" | "repair" | "selective"
    kappa: float = 5.0                 # reliability sharpness
    lambda_kd: float = 1.0             # weight on reliability-weighted KD
    beta: float = 0.5                  # weight on representation repair
    T: float = 4.0                     # KD temperature (reused if outer not given)
    proto_momentum: float = 0.99       # EMA decay for class prototypes
    proto_warmup_steps: int = 200      # use raw e_t as target during warmup
    use_only_correct_for_proto: bool = True   # build prototypes from teacher-correct samples only

    # Selective mode: only apply repair to specific classes
    enable_repair_for_classes: Optional[list] = None  # e.g. [0, 1, 6, 7] for ATLAS b,c + JC Wqq,Zqq


# --------------------------------------------------------------------------- #
class ClassPrototypes(nn.Module):
    """EMA per-class prototype in teacher embedding space.

    Stored as a buffer (no grad). Updated only when teacher is correct on
    that sample (controlled by `use_only_correct_for_proto`), so prototypes
    represent "what this class looks like to the teacher when it gets it right".
    """
    def __init__(self, num_classes: int, dim: int, momentum: float = 0.99,
                 use_only_correct: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim
        self.momentum = momentum
        self.use_only_correct = use_only_correct
        # Prototypes start at zero; the `initialized` mask tracks first touch
        self.register_buffer("proto", torch.zeros(num_classes, dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("update_count", torch.zeros(num_classes, dtype=torch.long))

    @torch.no_grad()
    def update(self, e_t: torch.Tensor, y: torch.Tensor,
               correct: Optional[torch.Tensor] = None):
        """Update prototypes from (e_t, y).

        Args:
            e_t: (B, D) teacher embeddings
            y:   (B,)  true labels
            correct: (B,) bool, teacher_correct mask. If None, uses all samples.
        """
        if self.use_only_correct:
            assert correct is not None, "use_only_correct=True requires correct mask"
            mask = correct
        else:
            mask = torch.ones_like(y, dtype=torch.bool)

        for c in range(self.num_classes):
            sel = (y == c) & mask
            n = sel.sum().item()
            if n == 0:
                continue
            mean = e_t[sel].mean(dim=0)
            if not self.initialized[c]:
                self.proto[c] = mean
                self.initialized[c] = True
            else:
                self.proto[c] = self.momentum * self.proto[c] + (1.0 - self.momentum) * mean
            self.update_count[c] += n

    def is_ready(self) -> bool:
        """All classes have at least one prototype update."""
        return bool(self.initialized.all().item())


# --------------------------------------------------------------------------- #
class CoRDLoss(nn.Module):
    """Compute reliability + KD-weighted + representation-repair losses.

    Forward returns three scalars and a dict of diagnostics. The caller adds
    them into the total training loss with desired weights.
    """
    def __init__(self, num_classes: int, d_teacher: int, cfg: CoRDConfig):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.d_teacher = d_teacher
        self.protos = ClassPrototypes(num_classes, d_teacher,
                                       momentum=cfg.proto_momentum,
                                       use_only_correct=cfg.use_only_correct_for_proto)
        self.step = 0

    @torch.no_grad()
    def reliability(self, t_logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute per-sample reliability r ∈ [0, 1].

        r_i = 1[ŷ_t == y_i] * sigmoid(κ * margin_on_truth_i)
        """
        p_t = F.softmax(t_logits.float(), dim=-1)             # (B, C)
        p_y = p_t.gather(1, y.unsqueeze(1)).squeeze(1)        # (B,)
        # margin = p_t[y] - max_{c≠y} p_t[c]
        p_t_masked = p_t.clone()
        p_t_masked.scatter_(1, y.unsqueeze(1), -1.0)          # mask out true class
        p_max_neg = p_t_masked.max(dim=-1).values             # (B,) max over non-truth
        margin = p_y - p_max_neg                               # (B,) ∈ [-1, 1]
        correct = (t_logits.argmax(-1) == y).float()           # (B,)
        r = correct * torch.sigmoid(self.cfg.kappa * margin)
        return r, correct.bool()

    def forward(self,
                s_logits: torch.Tensor,        # (B, C) student logits
                t_logits: torch.Tensor,        # (B, C) teacher logits
                e_t: torch.Tensor,             # (B, D_t) teacher emb (student input)
                y: torch.Tensor,               # (B,) true label
                z_student_proj: torch.Tensor,  # (B, D_t) adapter(student_z)
                T: Optional[float] = None,
                ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Returns:
            L_kd_w   : reliability-weighted KD scalar (already T^2 scaled,
                       batch-mean over RELIABILITY-WEIGHTED samples)
            L_repair : representation repair scalar (MSE in teacher space)
            info     : dict of diagnostic scalars (r_mean, teacher_acc, ...)
        """
        if T is None: T = self.cfg.T

        # ---- reliability ----
        r, correct = self.reliability(t_logits, y)             # (B,), (B,)

        # ---- weighted KD ----
        # per-sample KL (don't reduce yet)
        log_p_s = F.log_softmax(s_logits.float() / T, dim=-1)
        p_t     = F.softmax    (t_logits.float() / T, dim=-1)
        per_sample_kl = (p_t * (p_t.add(1e-12).log() - log_p_s)).sum(dim=-1)  # (B,)
        # reliability-weighted, normalized by sum(r) so weight stays comparable
        L_kd_w = (T * T) * (r * per_sample_kl).sum() / r.sum().clamp_min(1.0)

        # ---- prototype maintenance ----
        if self.training:
            self.protos.update(e_t.detach(), y, correct=correct if self.cfg.use_only_correct_for_proto else None)
            self.step += 1

        # ---- representation repair ----
        if self.cfg.mode in ["repair", "selective"] and self.protos.is_ready() and self.step >= self.cfg.proto_warmup_steps:
            proto_y = self.protos.proto[y]                    # (B, D_t) clean prototype of truth class
            # target = r·e_t + (1-r)·proto_y
            # When teacher correct: target = e_t (no change)
            # When teacher wrong:   target = proto_y (pull toward truth class region)
            r_b = r.unsqueeze(1)                               # (B, 1)
            e_target = r_b * e_t + (1.0 - r_b) * proto_y       # (B, D_t)

            # Selective mode: only repair specific classes
            if self.cfg.mode == "selective" and self.cfg.enable_repair_for_classes is not None:
                class_mask = torch.zeros_like(y, dtype=torch.bool)
                for cls in self.cfg.enable_repair_for_classes:
                    class_mask |= (y == cls)

                if class_mask.any():
                    z_sel = z_student_proj[class_mask]
                    t_sel = e_target[class_mask]
                    L_repair = F.mse_loss(z_sel, t_sel.detach())
                else:
                    L_repair = torch.zeros((), device=e_t.device)
            else:
                # Full repair mode
                L_repair = F.mse_loss(z_student_proj, e_target.detach())
        else:
            L_repair = torch.zeros((), device=e_t.device)

        # ---- diagnostics ----
        with torch.no_grad():
            info = {
                "r_mean":         r.mean(),
                "r_std":          r.std(),
                "teacher_acc":    correct.float().mean(),
                "n_corrected":    (1.0 - r).sum() / r.numel(),   # fraction "needing correction"
                "kd_w":           L_kd_w.detach(),
                "repair":         L_repair.detach(),
                "proto_ready":    torch.tensor(float(self.protos.is_ready())),
                "step":           torch.tensor(float(self.step)),
            }

        return L_kd_w, L_repair, info


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("== CoRD smoke ==")
    torch.manual_seed(0)
    B, C, D_t, D_s = 64, 3, 128, 64

    cfg = CoRDConfig(mode="repair", kappa=5.0, lambda_kd=1.0, beta=0.5,
                     proto_momentum=0.9, proto_warmup_steps=2)
    cord = CoRDLoss(num_classes=C, d_teacher=D_t, cfg=cfg)
    cord.train()

    # Fake data:  ~70% teacher correct, with realistic margins
    y = torch.randint(0, C, (B,))
    # build teacher logits that's right on 70% of samples
    t_logits = torch.randn(B, C) * 0.3
    correct_mask = torch.rand(B) < 0.7
    for i in range(B):
        if correct_mask[i]:
            t_logits[i, y[i]] += 3.0    # confident correct
        else:
            wrong = (y[i] + 1) % C
            t_logits[i, wrong] += 2.0   # confidently wrong

    e_t = torch.randn(B, D_t) * 0.3
    # bias e_t per-class so prototypes will form
    for i in range(B):
        e_t[i, y[i] * 30:(y[i]+1) * 30] += 1.0

    s_logits = (torch.randn(B, C) * 0.5).requires_grad_(True)
    # mock adapter output (student z projected to teacher space)
    z_proj = (torch.randn(B, D_t) * 0.3).requires_grad_(True)

    # run a few steps so prototypes warm up
    for step in range(5):
        L_kd_w, L_repair, info = cord(s_logits, t_logits, e_t, y, z_proj)
        if step == 0 or step == 4:
            print(f" step {step}: r_mean={info['r_mean']:.3f}  teacher_acc={info['teacher_acc']:.3f}  "
                  f"L_kd_w={L_kd_w.item():.4f}  L_repair={L_repair.item():.4f}  "
                  f"proto_ready={info['proto_ready'].item()}")

    # gradient test
    total = L_kd_w + cfg.beta * L_repair
    total.backward()
    g_s = s_logits.grad.abs().sum().item()
    g_z = z_proj.grad.abs().sum().item()
    print(f" grad |s_logits|={g_s:.3f}  |z_proj|={g_z:.3f}  (both >0 ⇒ both losses contribute)")

    print()
    print("== reliability test ==")
    cfg2 = CoRDConfig(mode="soft")
    cord2 = CoRDLoss(C, D_t, cfg2)
    # all-right teacher
    t_all_right = torch.full((4, C), -2.0)
    y_test = torch.tensor([0, 1, 2, 0])
    for i, c in enumerate(y_test): t_all_right[i, c] = 5.0
    r_all_right, _ = cord2.reliability(t_all_right, y_test)
    print(f" all-right teacher: r = {r_all_right.tolist()}  (should be ≈1)")
    # all-wrong teacher
    t_all_wrong = torch.full((4, C), -2.0)
    for i, c in enumerate(y_test): t_all_wrong[i, (c + 1) % C] = 5.0
    r_all_wrong, _ = cord2.reliability(t_all_wrong, y_test)
    print(f" all-wrong teacher: r = {r_all_wrong.tolist()}  (should be exactly 0)")
    # uncertain teacher (right argmax, low margin)
    t_unsure = torch.zeros(4, C)
    for i, c in enumerate(y_test): t_unsure[i, c] = 0.2   # tiny margin
    r_unsure, _ = cord2.reliability(t_unsure, y_test)
    print(f" right-but-unsure teacher: r = {r_unsure.tolist()}  (should be in [0.5, 0.7])")
