"""JetFuse-Tiny — the new main line.

Story (paper one-liner):
  "A unified ~80k-parameter downstream model built on top of the hidden
   representations of GN2 and ParT, simultaneously surpassing each teacher
   on its native domain while costing 1/30 the parameters of the two
   teachers combined."

Architecture:
  • single-path input: each jet brings ONE teacher embedding (in-domain)
    - ATLAS jet → e_t = GN2  jet_emb (128)
    - JC    jet → e_t = ParT jet_emb (128)
  • a learnable [DOMAIN] embedding tells the shared backbone which task
    it is currently solving (atlas vs jc)
  • shared ResMLP backbone (D=64, 2 blocks) refines the embedding
  • two thin classification heads (ATLAS 3-cls, JC 10-cls)
  • optional auxiliary physics-regression head (pT, η, mass)

This avoids the "one side is zero" pathology of the previous concat
baseline: each jet feeds ONE real teacher into ONE projection, and the
backbone learns a shared cross-task representation.

NB. raw `inputs`, `mask` are NOT used — the student lives entirely in
teacher-embedding space. This is what makes it tiny.
"""
from __future__ import annotations
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JetFuseTinyConfig:
    d_teacher: int = 128
    d_model:   int = 64               # backbone working dim (tiny!)
    ffn_mult:  int = 3                # ResMLP block hidden = ffn_mult * d_model
    num_blocks: int = 2               # depth of shared backbone
    dropout:   float = 0.05
    atlas_num_classes: int = 3
    jc_num_classes:   int = 10
    use_domain_token: bool = True     # learnable [DOMAIN] embedding
    use_physics_head: bool = False    # auxiliary (pT, η, mass) regression
    n_physics: int = 3                # number of regressed kinematics
    linear_head: bool = False         # if True, per-domain heads are pure
                                      # Linear(D,C) — useful for linear-probe
                                      # sanity check that the *backbone* (not
                                      # the head) is what hurts bg_rej.
    # ----- RGC: Reliability-Gated Correction -----
    # When enabled, the model becomes a *residual corrector* over the teacher:
    #   final = teacher_logits + (1 - r(z)) * Δ(z)
    # where r ∈ [0,1] is a per-sample reliability gate and Δ is a per-class
    # logit residual. At inference the teacher logits are available (they
    # come from the cache) so this is a deployable architecture. Cf.
    # `RGC_anchor`/`RGC_rel` losses in tiny_train.py.
    rgc_enabled: bool = False
    rgc_gate_per_class: bool = False  # if True, r is per-class (C-dim sigmoid)
                                      # rather than scalar.


# --------------------------------------------------------------------------- #
#  Building blocks                                                            #
# --------------------------------------------------------------------------- #
class ResMLPBlock(nn.Module):
    """LayerNorm → Linear → GELU → Dropout → Linear → Dropout, with residual.

    A standard MLP-Mixer / ResMLP style block adapted for jet-level vectors
    (no token mixing since we have a single jet vector, not a sequence).
    """
    def __init__(self, d: int, ffn_mult: int = 3, dropout: float = 0.05):
        super().__init__()
        hidden = ffn_mult * d
        self.norm = nn.LayerNorm(d)
        self.fc1  = nn.Linear(d, hidden)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2  = nn.Linear(hidden, d)
        # LayerScale: small init so the block is near-identity at the start
        self.gamma = nn.Parameter(torch.ones(d) * 1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + self.gamma * h


# --------------------------------------------------------------------------- #
#  Tiny model                                                                 #
# --------------------------------------------------------------------------- #
class JetFuseTinyModel(nn.Module):
    """The new main-line student."""

    DOMAIN_ID = {"atlas": 0, "jc": 1}

    def __init__(self, cfg: JetFuseTinyConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        # -- input projection: 128-d teacher emb → D-d backbone space --
        self.proj_in = nn.Sequential(
            nn.LayerNorm(cfg.d_teacher),
            nn.Linear(cfg.d_teacher, D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # -- learnable [DOMAIN] embedding (added, not concatenated, so D
        #    stays small) --
        if cfg.use_domain_token:
            self.domain_emb = nn.Embedding(2, D)
            # zero-init so the model starts indifferent to domain
            nn.init.zeros_(self.domain_emb.weight)

        # -- shared ResMLP backbone --
        self.blocks = nn.ModuleList([
            ResMLPBlock(D, cfg.ffn_mult, cfg.dropout)
            for _ in range(cfg.num_blocks)
        ])
        self.final_norm = nn.LayerNorm(D)

        # -- per-domain classification heads --
        if cfg.linear_head:
            # pure linear probe: Linear(D, C). Useful sanity check.
            self.head_atlas = nn.Linear(D, cfg.atlas_num_classes)
            self.head_jc    = nn.Linear(D, cfg.jc_num_classes)
        else:
            self.head_atlas = nn.Sequential(
                nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(2 * D, cfg.atlas_num_classes),
            )
            self.head_jc = nn.Sequential(
                nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(2 * D, cfg.jc_num_classes),
            )

        # -- optional auxiliary physics-regression head (jet pT, η, mass) --
        if cfg.use_physics_head:
            self.head_phys = nn.Sequential(
                nn.Linear(D, D), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(D, cfg.n_physics),
            )
        else:
            self.head_phys = None

        # -- RGC: shared reliability-gate head + per-domain head shape --
        # When rgc_enabled, the per-domain `head_atlas/head_jc` outputs are
        # interpreted as the *residual* Δ(z), and a shared gate r(z) decides
        # how much of Δ to add to the teacher.
        if cfg.rgc_enabled:
            gate_out = max(cfg.atlas_num_classes, cfg.jc_num_classes) \
                if cfg.rgc_gate_per_class else 1
            self.gate_head = nn.Sequential(
                nn.Linear(D, D), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(D, gate_out),
            )
            # bias init: start with sigmoid(2.5) ≈ 0.924 — model starts by
            # trusting the teacher almost completely (essentially a copy).
            nn.init.constant_(self.gate_head[-1].bias, 2.5)
            # zero-init the *last* layer of the residual heads so Δ ≈ 0
            # at the start — pure copy of teacher at init.
            for head in (self.head_atlas, self.head_jc):
                last = head if isinstance(head, nn.Linear) else head[-1]
                nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        else:
            self.gate_head = None

    # -------------------------------------------------------------------
    def _backbone(self, z: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            z = blk(z)
        return self.final_norm(z)

    def forward(self, e_t: torch.Tensor, domain: str,
                t_logits: torch.Tensor | None = None) -> dict:
        """
        Args:
            e_t:  (B, 128)  in-domain teacher jet embedding
            domain: 'atlas' | 'jc'
            t_logits: (B, C) teacher logits — REQUIRED when cfg.rgc_enabled,
                ignored otherwise. The final student logits are
                  teacher + (1 - r(z)) * Δ(z)
                with r ∈ [0,1] a per-sample (or per-class) reliability gate.
        Returns dict with:
            logits   — final classification logits
            jet_emb  — post-backbone embedding
            (RGC)  delta, gate, base_logits
            (phys) phys
        """
        z = self.proj_in(e_t)
        if self.cfg.use_domain_token:
            d_id = self.DOMAIN_ID[domain]
            z = z + self.domain_emb(
                torch.tensor([d_id], device=z.device)
            ).expand(z.size(0), -1)

        z = self._backbone(z)
        out = {"jet_emb": z}

        if domain == "atlas":
            head = self.head_atlas
            C = self.cfg.atlas_num_classes
        elif domain == "jc":
            head = self.head_jc
            C = self.cfg.jc_num_classes
        else:
            raise ValueError(f"unknown domain={domain!r}")

        head_out = head(z)

        if self.cfg.rgc_enabled:
            if t_logits is None:
                raise ValueError("rgc_enabled requires t_logits at forward")
            delta = head_out  # (B, C) — interpreted as logit residual
            gate_raw = self.gate_head(z)  # (B, 1) or (B, Cmax) — PRE-sigmoid
            if self.cfg.rgc_gate_per_class:
                gate_logit = gate_raw[:, :C]
            else:
                gate_logit = gate_raw  # (B, 1)
            gate = torch.sigmoid(gate_logit)
            # final = teacher + (1 - r) * Δ
            final = t_logits + (1.0 - gate) * delta
            out["logits"]      = final
            out["delta"]       = delta
            out["gate"]        = gate          # the *reliability* (1=trust teacher)
            out["gate_logit"]  = gate_logit    # raw, for autocast-safe BCE
            out["base_logits"] = t_logits
        else:
            out["logits"] = head_out

        if self.head_phys is not None:
            out["phys"] = self.head_phys(z)
        return out

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("== JetFuseTiny smoke ==")
    for cfg_name, cfg in [
        ("base (D=64, 2 blocks, no phys)",
            JetFuseTinyConfig()),
        ("with-phys",
            JetFuseTinyConfig(use_physics_head=True)),
        ("no-domain-token",
            JetFuseTinyConfig(use_domain_token=False)),
        ("D=48 (super-tiny)",
            JetFuseTinyConfig(d_model=48, num_blocks=2)),
        ("D=96 4 blocks (capacity scan)",
            JetFuseTinyConfig(d_model=96, num_blocks=4)),
    ]:
        m = JetFuseTinyModel(cfg)
        e = torch.randn(8, 128)
        out_a = m(e, "atlas")
        out_j = m(e, "jc")
        ok = torch.isfinite(out_a["logits"]).all().item() and \
             torch.isfinite(out_j["logits"]).all().item()
        print(f"  [{cfg_name:38s}]  params={m.num_parameters()/1e3:6.1f}k  "
              f"atlas={tuple(out_a['logits'].shape)}  "
              f"jc={tuple(out_j['logits'].shape)}  "
              f"finite={ok}")
        if "phys" in out_a:
            print(f"    + phys head shape = {tuple(out_a['phys'].shape)}")

    print()
    print("== gradient sanity (D=64 base) ==")
    m = JetFuseTinyModel(JetFuseTinyConfig())
    e = torch.randn(4, 128, requires_grad=False)
    y = torch.tensor([0, 1, 2, 1])
    out = m(e, "atlas")
    loss = F.cross_entropy(out["logits"], y)
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
    print(f"  total |grad| = {g:.4f}  loss = {loss.item():.4f}")

    print()
    print("== domain token effect ==")
    m = JetFuseTinyModel(JetFuseTinyConfig()).eval()
    e = torch.randn(4, 128)
    o_a = m(e, "atlas")["jet_emb"]
    o_j = m(e, "jc")["jet_emb"]
    # at init domain_emb is 0, so jet_emb should be identical regardless of domain
    diff0 = (o_a - o_j).abs().max().item()
    print(f"  at init, |jet_emb_atlas - jet_emb_jc|_max = {diff0:.2e}  "
          f"(should be ~0 because domain_emb is zero-init)")
    # use a non-uniform per-dim perturbation (uniform DC offset would be
    # stripped by downstream LayerNorm — that's WHY we use Embedding(2, D)
    # with per-dim values rather than a scalar).
    with torch.no_grad():
        torch.manual_seed(0)
        m.domain_emb.weight.copy_(torch.randn_like(m.domain_emb.weight) * 0.5)
    o_a = m(e, "atlas")["jet_emb"]
    o_j = m(e, "jc")["jet_emb"]
    diff1 = (o_a - o_j).abs().max().item()
    print(f"  after random domain_emb perturbation: |Δ|_max = {diff1:.4f}  "
          f"(should be >> 0)")
    assert diff1 > 1e-3, "domain token has no effect — check architecture!"
    print("  ✓ domain token propagates through to jet_emb")
