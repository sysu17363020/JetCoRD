"""JetFuse-Tiny v2 — Reliability-Aware Inference + Class-Conditional Backbone.

Two architecture innovations on top of JetFuseTinyModel:

(A) Reliability-Aware Inference Fusion
    --------------------------------------------------
    At inference we have access to teacher_logits (they come from the cache,
    same way as in training). Let:
      - s = student backbone path → student_logits  (free to disagree with teacher)
      - r = sigmoid(gate_head(z))   ∈ [0,1]          (per-sample reliability)
    The model output is a *mixture*:
      final_logits = r · teacher_logits + (1 - r) · student_logits
    Intuition: when the gate decides the teacher is reliable, copy it; when
    not, trust the student. This is the **inference-time twin** of A-CoRD's
    *training-time* reliability r_i = 1[ŷ_t == y] · σ(κ·margin).
    Differences from the existing RGC path (which is residual on top of
    teacher: final = teacher + (1-r)·Δ):
      - here student is a *full* classifier, not a residual,
      - r weights teacher *up* (r close to 1 → trust teacher),
      - works well when student is on average competitive with teacher
        (which our 77k tiny is, after CoRD/A-CoRD training).

(B) Class-Conditional Backbone (soft routing)
    --------------------------------------------------
    The backbone today is class-agnostic. We inject a **soft class hint**
    derived from the teacher's softmax distribution:
      class_emb_in = E[class_emb[c] · softmax(t/T)_c]   (B, D)
      z_proj += class_emb_in
    where E is a per-domain nn.Embedding(C_domain, D). At inference we have
    teacher_logits, so this is fully deployable. Soft over hard avoids the
    discrete branching pathology and lets the backbone learn class-specific
    feature emphasis (e.g. b-vs-c specifics distinct from u-vs-* specifics).

Parameter cost (D=64):
    gate_head:        D·D + D + D·1  ≈ 4.2k
    class_emb_atlas:  3·D = 192
    class_emb_jc:     10·D = 640
    Total extra:      ~5k → model still < 83k

Backwards-compat: when both flags are off, behavior is identical to v1.
"""
from __future__ import annotations
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JetFuseTinyV2Config:
    d_teacher: int = 128
    d_model:   int = 64
    ffn_mult:  int = 3
    num_blocks: int = 2
    dropout:   float = 0.05
    atlas_num_classes: int = 3
    jc_num_classes:   int = 10
    use_domain_token: bool = True

    # -------- Reliability-Aware Inference Fusion (A) --------
    use_rai: bool = True
    # gate bias init: sigmoid(gate_bias_init) is the *initial trust in teacher*.
    # 0.0 → start at 0.5/0.5 mix; +2.0 → start by trusting teacher 88%.
    gate_bias_init: float = 0.0
    # If True, the gate is per-class (C-dim) instead of scalar.
    gate_per_class: bool = False

    # -------- Class-Conditional Backbone (B) --------
    use_ccb: bool = True
    # Temperature on teacher softmax used to compute the soft class hint.
    # Higher → softer hint; lower → harder. 1.0 is a safe default.
    ccb_temperature: float = 1.0

    # -------- Plan F: Residual Student --------
    # If True, the student head's *final* linear is zero-init and its
    # output is interpreted as a logit-space delta:
    #     final = t_logits + (1 - gate) · delta   (if use_rai)
    #     final = t_logits + delta                (otherwise)
    # At initialization delta ≡ 0 so the model is *exactly* the teacher;
    # training learns only the correction.  This preserves teacher's
    # well-calibrated tail on saturated classes (Hqql/Tbl/Tbqq) where
    # 1/eps_bg lives, and avoids the calibration drift introduced by the
    # additive `gate · t + (1-gate) · student` blend.
    use_residual: bool = False

	    # -------- RCD^2: Reliability-Conditioned Dynamic Depth -----------
	    # A small depth-gate head predicts teacher reliability from
    # [projected_input, teacher_logits] BEFORE the backbone.  Samples
    # predicted as reliable skip the second ResMLP block (~40% FLOP
    # reduction on ~80% of jets).  The depth gate is trained via BCE
    # to track r_i, so the SAME reliability signal controls three axes:
    #   r_i ->  { loss weight, teacher/student mix, computation depth }
    use_rcd2: bool = False
    rcd2_threshold: float = 0.95    # skip block_1 when depth_conf > this


# --------------------------------------------------------------------------- #
class ResMLPBlock(nn.Module):
    """Same as v1 — layer-scaled residual MLP."""
    def __init__(self, d: int, ffn_mult: int = 3, dropout: float = 0.05):
        super().__init__()
        hidden = ffn_mult * d
        self.norm = nn.LayerNorm(d)
        self.fc1  = nn.Linear(d, hidden)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2  = nn.Linear(hidden, d)
        self.gamma = nn.Parameter(torch.ones(d) * 1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc1(h); h = self.act(h); h = self.drop(h)
        h = self.fc2(h); h = self.drop(h)
        return x + self.gamma * h


# --------------------------------------------------------------------------- #
class JetFuseTinyV2Model(nn.Module):
    """Tiny student v2 — adds RAI fusion + class-conditional backbone."""

    DOMAIN_ID = {"atlas": 0, "jc": 1}

    def __init__(self, cfg: JetFuseTinyV2Config):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        Ca, Cj = cfg.atlas_num_classes, cfg.jc_num_classes

        # input projection (D=64 backbone working dim)
        self.proj_in = nn.Sequential(
            nn.LayerNorm(cfg.d_teacher),
            nn.Linear(cfg.d_teacher, D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        if cfg.use_domain_token:
            self.domain_emb = nn.Embedding(2, D)
            nn.init.zeros_(self.domain_emb.weight)

        # ---- (B) Class-Conditional Backbone — soft hint via teacher softmax ----
        if cfg.use_ccb:
            # per-domain class embeddings (small)
            self.class_emb_atlas = nn.Embedding(Ca, D)
            self.class_emb_jc    = nn.Embedding(Cj, D)
            # zero-init so the model starts identical to v1 (clean ablation)
            nn.init.zeros_(self.class_emb_atlas.weight)
            nn.init.zeros_(self.class_emb_jc.weight)

        # shared ResMLP backbone
        self.blocks = nn.ModuleList([
            ResMLPBlock(D, cfg.ffn_mult, cfg.dropout)
            for _ in range(cfg.num_blocks)
        ])
        self.final_norm = nn.LayerNorm(D)

        # per-domain classification heads
        self.head_atlas = nn.Sequential(
            nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(2 * D, Ca),
        )
        self.head_jc = nn.Sequential(
            nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(2 * D, Cj),
        )
        # Plan F: zero-init last linear of each head so the student initially
        # emits a delta of 0 — i.e. final = teacher exactly at step 0.
        if cfg.use_residual:
            with torch.no_grad():
                self.head_atlas[-1].weight.zero_()
                self.head_atlas[-1].bias.zero_()
                self.head_jc[-1].weight.zero_()
                self.head_jc[-1].bias.zero_()

        # ---- (A) Reliability-Aware Inference Fusion ----
        if cfg.use_rai:
            gate_out = max(Ca, Cj) if cfg.gate_per_class else 1
            self.gate_head = nn.Sequential(
                nn.Linear(D, D), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(D, gate_out),
            )
            # bias init controls initial trust in teacher
            nn.init.constant_(self.gate_head[-1].bias, cfg.gate_bias_init)
        else:
            self.gate_head = None

        # ---- RCD^2: depth gate predicts reliability before backbone ---
        if cfg.use_rcd2:
            # Input: proj_in(z) (D,) + teacher_logits (C,) -> small MLP -> 1
            Cd = max(cfg.atlas_num_classes, cfg.jc_num_classes)
            self.depth_gate = nn.Sequential(
                nn.Linear(D + Cd, D), nn.GELU(),
                nn.Linear(D, 1),
            )
            nn.init.constant_(self.depth_gate[-1].bias, 0.0)
        else:
            self.depth_gate = None

    # -------------------------------------------------------------------
    def _backbone(self, z: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            z = blk(z)
        return self.final_norm(z)

    def forward(self, e_t: torch.Tensor, domain: str,
                t_logits: torch.Tensor | None = None) -> dict:
        """
        Args:
            e_t:      (B, 128)   in-domain teacher jet embedding
            domain:   'atlas' | 'jc'
            t_logits: (B, C)     teacher logits — REQUIRED whenever use_rai or
                                 use_ccb is True (both true in default config).
        """
        cfg = self.cfg
        z = self.proj_in(e_t)

        if cfg.use_domain_token:
            d_id = self.DOMAIN_ID[domain]
            z = z + self.domain_emb(
                torch.tensor([d_id], device=z.device)
            ).expand(z.size(0), -1)

        # ---- (B) inject soft class hint from teacher softmax ----
        if cfg.use_ccb:
            if t_logits is None:
                raise ValueError("use_ccb=True requires t_logits at forward")
            # softmax with temperature, in fp32 for stability
            p_t = F.softmax(t_logits.float() / cfg.ccb_temperature, dim=-1)
            if domain == "atlas":
                emb_table = self.class_emb_atlas.weight  # (Ca, D)
            else:
                emb_table = self.class_emb_jc.weight     # (Cj, D)
            # (B, C) @ (C, D) -> (B, D), match dtype of z
            class_hint = (p_t @ emb_table).to(z.dtype)
            z = z + class_hint

        # ---- RCD^2: reliability-conditioned dynamic depth ----
        if cfg.use_rcd2 and self.depth_gate is not None:
            # Pad teacher logits to the max class count for the depth gate
            Cd_gate = self.depth_gate[0].in_features - cfg.d_model
            if t_logits is not None:
                tl_pad = t_logits.to(z.dtype)
                if tl_pad.size(-1) < Cd_gate:
                    tl_pad = F.pad(tl_pad, (0, Cd_gate - tl_pad.size(-1)))
            else:
                tl_pad = torch.zeros(z.size(0), Cd_gate, device=z.device, dtype=z.dtype)
            depth_conf = torch.sigmoid(self.depth_gate(
                torch.cat([z, tl_pad], dim=-1)))  # (B, 1)
            # Block 0 always runs
            z0 = self.blocks[0](z)
            # Block 1: only for low-confidence samples
            mask_deep = (depth_conf.squeeze(-1) < cfg.rcd2_threshold)
            if mask_deep.any():
                # Safe: compute deep path separately, then merge via index_copy
                z0_deep = self.blocks[1](z0[mask_deep])
                # Build output: start from z0, replace deep samples
                # Use index_copy_ on a contiguous copy to avoid clone() crash
                z1 = z0.clone()
                idx = mask_deep.nonzero(as_tuple=True)[0]
                z1 = z1.index_copy(0, idx, z0_deep)
            else:
                z1 = z0
            # If num_blocks > 2, remaining blocks always run (safety)
            for i in range(2, len(self.blocks)):
                z1 = self.blocks[i](z1)
            z = self.final_norm(z1)
            out = {"jet_emb": z, "depth_conf": depth_conf,
                   "rcd2_skip_frac": 1.0 - mask_deep.float().mean()}
        else:
            z = self._backbone(z)
            out = {"jet_emb": z}

        if domain == "atlas":
            head, C = self.head_atlas, cfg.atlas_num_classes
        elif domain == "jc":
            head, C = self.head_jc, cfg.jc_num_classes
        else:
            raise ValueError(f"unknown domain={domain!r}")

        student_logits = head(z)
        out["student_logits"] = student_logits

        # ---- Plan F: residual mode — student emits a delta added to teacher ----
        # We re-interpret `student_logits` as `delta_logits` and provide a base
        # of `t_logits`.  All downstream losses still see the *effective*
        # student output via out["logits"].
        if cfg.use_residual:
            if t_logits is None:
                raise ValueError("use_residual=True requires t_logits at forward")
            delta_logits = student_logits
            t_match = t_logits.to(delta_logits.dtype)
            # Make student_logits the "what the student alone would predict"
            # estimate: t + delta.  This keeps stu_ce semantics intact.
            student_logits = t_match + delta_logits
            out["student_logits"] = student_logits
            out["delta_logits"] = delta_logits

        # ---- (A) Reliability-Aware Inference Fusion ----
        if cfg.use_rai:
            if t_logits is None:
                raise ValueError("use_rai=True requires t_logits at forward")
            gate_raw = self.gate_head(z)
            if cfg.gate_per_class:
                gate_logit = gate_raw[:, :C]
            else:
                gate_logit = gate_raw  # (B, 1)
            gate = torch.sigmoid(gate_logit)
            if cfg.use_residual:
                # final = teacher + (1 - gate) · delta
                # gate≈1 (trust teacher) → final ≈ teacher (zero correction)
                # gate≈0 (don't trust)   → final ≈ teacher + delta (full correction)
                t_match = t_logits.to(student_logits.dtype)
                final = t_match + (1.0 - gate) * out["delta_logits"]
            else:
                # final = r · teacher + (1 - r) · student
                # broadcast: gate (B,1) × t (B,C) and (1-gate) × s (B,C) both work
                final = gate * t_logits.to(student_logits.dtype) \
                      + (1.0 - gate) * student_logits
            out["logits"]     = final
            out["gate"]       = gate          # how much we trust teacher
            out["gate_logit"] = gate_logit
            out["base_logits"] = t_logits
        else:
            out["logits"] = student_logits

        return out

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("== JetFuseTinyV2 smoke ==")
    for name, cfg in [
        ("v2 default (RAI+CCB)",     JetFuseTinyV2Config()),
        ("v2 RAI only",              JetFuseTinyV2Config(use_ccb=False)),
        ("v2 CCB only",              JetFuseTinyV2Config(use_rai=False)),
        ("v2 disable both = v1",     JetFuseTinyV2Config(use_rai=False, use_ccb=False)),
        ("v2 per-class gate",        JetFuseTinyV2Config(gate_per_class=True)),
    ]:
        m = JetFuseTinyV2Model(cfg)
        e = torch.randn(8, 128)
        ta = torch.randn(8, cfg.atlas_num_classes)
        tj = torch.randn(8, cfg.jc_num_classes)
        oa = m(e, "atlas", t_logits=ta if (cfg.use_rai or cfg.use_ccb) else None)
        oj = m(e, "jc",    t_logits=tj if (cfg.use_rai or cfg.use_ccb) else None)
        ok = all(torch.isfinite(v).all() for v in [oa["logits"], oj["logits"]])
        print(f"  [{name:30s}] params={m.num_parameters()/1e3:5.1f}k  "
              f"atlas={tuple(oa['logits'].shape)}  jc={tuple(oj['logits'].shape)}  "
              f"finite={ok}")

    print()
    print("== gradient sanity ==")
    cfg = JetFuseTinyV2Config()
    m = JetFuseTinyV2Model(cfg)
    e = torch.randn(4, 128, requires_grad=False)
    ta = torch.randn(4, 3)
    y = torch.tensor([0, 1, 2, 1])
    out = m(e, "atlas", t_logits=ta)
    loss = F.cross_entropy(out["logits"], y)
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
    print(f"  total |grad|={g:.4f}  loss={loss.item():.4f}  gate_mean={out['gate'].mean().item():.3f}")

    print()
    print("== ablation: gate=1 should reduce to teacher copy ==")
    cfg = JetFuseTinyV2Config(use_ccb=False, gate_bias_init=20.0)  # gate ≈ 1
    m = JetFuseTinyV2Model(cfg).eval()
    e = torch.randn(16, 128)
    ta = torch.randn(16, 3) * 5
    out = m(e, "atlas", t_logits=ta)
    diff = (out["logits"] - ta).abs().max().item()
    print(f"  gate≈1: |final - teacher|_max = {diff:.2e}  (should be ~0)")

    print()
    print("== ablation: gate=0 should reduce to student-only ==")
    cfg = JetFuseTinyV2Config(use_ccb=False, gate_bias_init=-20.0)  # gate ≈ 0
    m = JetFuseTinyV2Model(cfg).eval()
    out = m(e, "atlas", t_logits=ta)
    diff = (out["logits"] - out["student_logits"]).abs().max().item()
    print(f"  gate≈0: |final - student|_max = {diff:.2e}  (should be ~0)")

    print("\nSMOKE OK")
