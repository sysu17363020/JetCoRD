"""JetFuse-Tiny — joint trainer (v2 with resume + early-stop + 48h-aware).

Trains the JetFuseTinyModel on top of GN2 (ATLAS) and ParT (JC) cached
teacher jet embeddings. Single shared ~77k backbone with two per-domain
heads and a learnable [DOMAIN] embedding.

Each optimizer step:
  - 1 ATLAS micro-batch  (uses GN2 e_t,  ATLAS head, domain="atlas")
  - 1 JC    micro-batch  (uses ParT e_t, JC    head, domain="jc")
  -> grads accumulate, then a single AdamW step.

Per-domain loss = a_ce * CE  +  a_kd * T^2 * KL(softmax(s/T) || softmax(t/T))

Robustness features (v2):
  * --resume-dir DIR   atomic load model+EMA+opt+scaler+RNG+patience state
  * early-stop:        monitor EMA val avg acc, patience=3, min_delta=5e-4
  * time-aware quit:   if elapsed > time_limit_h, save and exit cleanly
  * EARLY_STOPPED flag file written when converged (slurm chain stops)
  * atomic ckpt write: write to .tmp then mv
  * ablation CLI:      --single-domain, --hard-label-only

Logging is structured (one JSON dict per epoch) so check_convergence.py
can parse without regex on prints.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))            # for `student.*`
sys.path.insert(0, str(HERE.parent.parent))     # for `distill.*` style imports

from jetfuse.tiny_model        import JetFuseTinyModel, JetFuseTinyConfig
from jetfuse.tiny_model_v2     import JetFuseTinyV2Model, JetFuseTinyV2Config
from jetfuse.tiny_dataset      import TeacherEmbOnlyDataset, collate
from jetfuse.tiny_dataset_fast import make_fast_loader
from jetfuse.cord              import CoRDLoss, CoRDConfig
from jetfuse.adaptive_cord     import AdaptiveCoRDLoss, AdaptiveCoRDConfig
from jetfuse.bgrej_losses      import BgRejLoss, BgRejConfig
from jetfuse.advanced_kd       import AdvancedKDLoss, AdvancedKDConfig
from student.losses            import EmbeddingAdapter
from student.ema               import ModelEMA


# --------------------------------------------------------------------------- #
def make_loader(h5_path, batch_size, num_workers, shuffle):
    """Slow h5-backed loader (original). Kept for back-compat / debugging."""
    ds = TeacherEmbOnlyDataset(h5_path, return_logits=True)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                    num_workers=num_workers, collate_fn=collate,
                    pin_memory=True, drop_last=shuffle,
                    persistent_workers=num_workers > 0)
    return ds, dl


def make_loader_dispatch(h5_path, batch_size, num_workers, shuffle, in_memory):
    """Pick fast in-RAM loader or slow h5 loader based on cfg flag."""
    if in_memory:
        return make_fast_loader(h5_path, batch_size, num_workers, shuffle)
    return make_loader(h5_path, batch_size, num_workers, shuffle)


def kd_kl(s_logits, t_logits, T):
    log_p_s = F.log_softmax(s_logits / T, dim=-1)
    p_t     = F.softmax    (t_logits / T, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)


# --------------------------------------------------------------------------- #
#  RGC — Reliability-Gated Correction losses                                  #
# --------------------------------------------------------------------------- #
def rgc_anchor_loss(final_logits, teacher_logits, T: float = 4.0):
    """KL(final || teacher) — discourages the residual Δ from drifting away
    from the teacher when there is no error to correct. Symmetric in a soft
    sense; we use the teacher as anchor (target)."""
    log_p_s = F.log_softmax(final_logits / T, dim=-1)
    p_t     = F.softmax    (teacher_logits / T, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)


def rgc_reliability_loss(gate_logit, teacher_logits, y):
    """Supervise the reliability gate with the *ground truth* of whether the
    teacher is right. Free, exact training-time supervision.

    Uses BCE-with-logits (autocast-safe).

    gate_logit: (B,1) or (B,C) PRE-sigmoid gate output — 1 = trust teacher
    teacher_logits: (B,C)
    y: (B,) long
    """
    t_pred  = teacher_logits.argmax(-1)
    t_right = (t_pred == y).float()  # (B,)
    if gate_logit.dim() == 2 and gate_logit.size(1) > 1:
        # per-class gate: supervise the gate at the *true class* index.
        g = gate_logit.gather(1, y.unsqueeze(1)).squeeze(1)
    else:
        g = gate_logit.view(-1)
    return F.binary_cross_entropy_with_logits(g, t_right)


def rgc_residual_reg(delta):
    """L2 regulariser on the residual logit Δ — keep nudges small."""
    return (delta ** 2).mean()


# --------------------------------------------------------------------------- #
#  v2 RAI fusion auxiliary losses                                             #
# --------------------------------------------------------------------------- #
def v2_gate_anchor(gate_logit, t_logits, y, kappa: float = 5.0):
    """Pulls the gate (post-sigmoid) toward the same reliability quantity
    used by A-CoRD:  r_i = 1[ŷ_t == y] · σ(κ · margin).

    BCE(gate_logit, target) trains the gate to equal that target.
    `gate_logit` is the *pre-sigmoid* logit (B,) or (B,C); when it is (B,1)
    we squeeze it. We compare against the scalar reliability target.
    """
    with torch.no_grad():
        p_t = torch.softmax(t_logits.float(), dim=-1)
        p_y = p_t.gather(1, y.unsqueeze(1)).squeeze(1)
        p_t_neg = p_t.clone()
        p_t_neg.scatter_(1, y.unsqueeze(1), -1.0)
        margin  = p_y - p_t_neg.max(dim=-1).values
        correct = (t_logits.argmax(-1) == y).float()
        target  = correct * torch.sigmoid(kappa * margin)            # (B,)
    if gate_logit.dim() == 2 and gate_logit.size(-1) == 1:
        gate_logit = gate_logit.squeeze(-1)
    elif gate_logit.dim() == 2:
        # per-class gate → average over classes for the scalar anchor
        gate_logit = gate_logit.mean(dim=-1)
    return F.binary_cross_entropy_with_logits(gate_logit.float(), target)


# --------------------------------------------------------------------------- #
#  Physics-flavoured background rejection (kept inline so this script has    #
#  zero extra deps). Matches the definition in distill/eval.py.              #
# --------------------------------------------------------------------------- #
def _bg_rejection_np(y_true, probs, sig_cls: int, bg_cls: int,
                     sig_eff: float = 0.70):
    """1/eps_bg at fixed signal efficiency.
    Discriminant: D = P_sig / (P_sig + P_bg) — weaver/ParT convention.
    """
    keep = (y_true == sig_cls) | (y_true == bg_cls)
    if keep.sum() == 0:
        return float("nan")
    ps = probs[keep, sig_cls]
    pb = probs[keep, bg_cls]
    s  = ps / (ps + pb + 1e-30)
    yk = (y_true[keep] == sig_cls)
    sig_scores = s[yk]
    if sig_scores.size == 0:
        return float("nan")
    thr    = float(np.quantile(sig_scores, 1.0 - sig_eff))
    eps_bg = float((s[~yk] >= thr).mean())
    return float("inf") if eps_bg <= 0 else 1.0 / eps_bg


# Key physics working points (small, train-time monitoring set).
# ATLAS class indices: b=0, c=1, u=2
# JC    class indices: QCD=0, Hbb=1, Hcc=2, Hgg=3, H4q=4, Hqql=5, Zqq=6, Wqq=7, Tbqq=8, Tbl=9
#
# Expanded set so the combined_metric covers the WPs that actually move
# epoch-to-epoch — particularly @0.6 ATLAS WPs (where method differences
# are largest) and the JC classes where v1 CoRD beats teacher.
ATLAS_KEY_BGS = [
    ("bu70", 0, 2, 0.70),   # b-vs-u @ 0.70   — primary b-tagging WP
    ("bu60", 0, 2, 0.60),   # b-vs-u @ 0.60   — tighter WP
    ("bc70", 0, 1, 0.70),   # b-vs-c @ 0.70
    ("bc60", 0, 1, 0.60),   # b-vs-c @ 0.60   — main differentiator
    ("cu70", 1, 2, 0.70),   # c-vs-u @ 0.70
    ("cu30", 1, 2, 0.30),   # c-vs-u @ 0.30   — tight c-WP
]
JC_KEY_BGS = [
    ("Hbb50",  1, 0, 0.50),  # Hbb-vs-QCD
    ("Hcc50",  2, 0, 0.50),  # Hcc-vs-QCD
    ("Hgg50",  3, 0, 0.50),  # Hgg-vs-QCD
    ("H4q50",  4, 0, 0.50),  # H4q-vs-QCD
    ("Wqq50",  7, 0, 0.50),  # Wqq-vs-QCD  — v1 CoRD's win
    ("Tbqq50", 8, 0, 0.50),  # Tbqq-vs-QCD — top-tagging
]


@torch.no_grad()
def evaluate(model, dl_a, dl_j, device, do_a=True, do_j=True):
    """Eval. Returns dict with acc, agree, ECE-lite, and key 1/eps_bg numbers.

    For each domain we collect (s_prob, t_prob, y) and compute:
      - argmax acc                       (raw classification quality)
      - argmax agree with teacher        (distillation fidelity)
      - per-WP 1/eps_bg for student AND teacher
                                         (physics quality, the metric
                                          physicists actually quote)
    Memory: ATLAS val ~1.5M × 3 cls × 4B  + JC val ~1.0M × 10 cls × 4B  ≈ 60 MB total.
    """
    model.eval()

    def _run(dl, domain, key_bgs):
        ys, sp, tp = [], [], []
        for batch in dl:
            e = batch["e_t"].to(device, non_blocking=True)
            y = batch["y"]
            t = batch["t_logits"]
            # v2 always feeds t_logits (RAI/CCB consume them); RGC also does.
            mc = getattr(model, "cfg", None)
            need_tl = bool(getattr(mc, "rgc_enabled", False) \
                           or getattr(mc, "use_rai", False) \
                           or getattr(mc, "use_ccb", False))
            if need_tl:
                s_logits = model(e, domain,
                                 t_logits=t.to(device, non_blocking=True))["logits"]
            else:
                s_logits = model(e, domain)["logits"]
            ys.append(y.numpy())
            sp.append(torch.softmax(s_logits.float().cpu(), dim=-1).numpy())
            tp.append(torch.softmax(t.float(),              dim=-1).numpy())
        if not ys:
            return None
        y_all = np.concatenate(ys)
        s_all = np.concatenate(sp)
        t_all = np.concatenate(tp)
        s_pred = s_all.argmax(-1)
        t_pred = t_all.argmax(-1)
        acc   = float((s_pred == y_all).mean())
        agree = float((s_pred == t_pred).mean())
        bg = {}
        for name, sig, bg_c, eff in key_bgs:
            bg[name]            = _bg_rejection_np(y_all, s_all, sig, bg_c, eff)
            bg[f"{name}_tch"]   = _bg_rejection_np(y_all, t_all, sig, bg_c, eff)
        return {"acc": acc, "agree": agree, "bg_rej": bg}

    out = {}
    out["atlas"] = _run(dl_a, "atlas", ATLAS_KEY_BGS) if do_a else None
    out["jc"]    = _run(dl_j, "jc",    JC_KEY_BGS)    if do_j else None
    model.train()

    # Backward-compatible flat keys (used by existing code paths).
    a = out["atlas"]; j = out["jc"]
    flat = {
        "atlas_acc":   a["acc"]   if a else float("nan"),
        "atlas_agree": a["agree"] if a else float("nan"),
        "jc_acc":      j["acc"]   if j else float("nan"),
        "jc_agree":    j["agree"] if j else float("nan"),
        "atlas_bg_rej": a["bg_rej"] if a else {},
        "jc_bg_rej":    j["bg_rej"] if j else {},
    }
    return flat


def atomic_save(obj, path):
    """Write to .tmp then rename. Prevents corrupt ckpt from interrupted writes."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def avg_acc(val_dict, do_a, do_j):
    """Average of available domains."""
    parts = []
    if do_a and not math.isnan(val_dict["atlas_acc"]): parts.append(val_dict["atlas_acc"])
    if do_j and not math.isnan(val_dict["jc_acc"]):    parts.append(val_dict["jc_acc"])
    return float(np.mean(parts)) if parts else 0.0


# Keys we monitor for the bg_rej component of the model-selection metric.
# Includes the headline WPs whose epoch-to-epoch movement actually
# distinguishes good runs from saturated-on-ACC ones (b-vs-c@0.6,
# c-vs-u@0.3, plus the JC heads where v1 CoRD vs A-CoRD trade off).
_METRIC_ATLAS_BG = ["bu70", "bu60", "bc70", "bc60", "cu70", "cu30"]
_METRIC_JC_BG    = ["Hbb50", "Hcc50", "Hgg50", "H4q50", "Wqq50", "Tbqq50"]

def combined_metric(val_dict, do_a, do_j, bg_weight: float = 0.05):
    """Model-selection metric that combines accuracy with bg-rejection.

    Plain ACC saturates after ~1 epoch on this hidden-as-input setup; using
    only ACC for best.pt selection means `best_epoch` always = 0, even
    though the model keeps improving on the physics-relevant bg_rej tails.

    metric = mean(ACC over domains)
           + bg_weight * mean( log(1 + bg_rej[k]) / log(1 + bg_rej_tch[k]) )

    The bg-rej component is RELATIVE to the teacher — it sums to ≈1 when
    the student matches the teacher, >1 when it beats it. With 12 keys
    covering both bg_rej tails (ATLAS b-tag WPs + JC class heads), a 5%
    average improvement over teacher → +0.0025 metric, comparable to
    ACC's typical late-epoch drift, so the bg-rej tail starts driving
    best.pt selection in late epochs.
    """
    acc = avg_acc(val_dict, do_a, do_j)
    bg_terms = []
    if do_a:
        bg  = val_dict.get("atlas_bg_rej", {}) or {}
        for k in _METRIC_ATLAS_BG:
            s = bg.get(k); t = bg.get(f"{k}_tch")
            if s is not None and t is not None and s > 0 and t > 0 \
               and math.isfinite(s) and math.isfinite(t):
                bg_terms.append(math.log1p(s) / math.log1p(t))
    if do_j:
        bg  = val_dict.get("jc_bg_rej", {}) or {}
        for k in _METRIC_JC_BG:
            s = bg.get(k); t = bg.get(f"{k}_tch")
            if s is not None and t is not None and s > 0 and t > 0 \
               and math.isfinite(s) and math.isfinite(t):
                bg_terms.append(math.log1p(s) / math.log1p(t))
    bg_score = float(np.mean(bg_terms)) if bg_terms else 1.0
    return acc + bg_weight * bg_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config_tiny.yaml"))
    ap.add_argument("--device", default="cuda")
    # I/O & resume
    ap.add_argument("--out-dir", default="",
                    help="Output directory; if exists with last.pt, auto-resumes. "
                         "If empty, creates a new timestamped dir under train.out_dir.")
    ap.add_argument("--force-restart", action="store_true",
                    help="Ignore any existing last.pt; start fresh.")
    # ablation flags
    ap.add_argument("--single-domain", choices=["atlas", "jc", "none"], default="none")
    ap.add_argument("--hard-label-only", action="store_true",
                    help="Set a_kd=0 (disable KD), only CE; for the no-KD ablation.")
    ap.add_argument("--cord-mode", choices=["off", "soft", "repair"], default=None,
                    help="Override CoRD mode from config. 'off'=plain KD, "
                         "'soft'=reliability-weighted KD only, "
                         "'repair'=full CoRD with prototype repair.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Override RNG seed (torch + numpy + python). If unset, "
                         "uses train.seed from config or defaults to non-seeded.")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # ------------- seed (must be set before model + optimizer init) --------------
    import random as _pyrandom
    seed = args.seed if args.seed is not None else cfg.get("train", {}).get("seed")
    if seed is not None:
        seed = int(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        _pyrandom.seed(seed)
        print(f"[seed] using seed={seed} (torch+cuda+numpy+python)", flush=True)
    else:
        print(f"[seed] no seed override; using torch default", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ------------- output dir (resume target) --------------
    tr = cfg["train"]
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        run_name = f"jetfuse_tiny_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir = Path(tr["out_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[out] {out_dir}", flush=True)

    # Save effective config (post-CLI override) for reproducibility
    cfg["_cli"] = {
        "single_domain": args.single_domain,
        "hard_label_only": args.hard_label_only,
        "cord_mode": args.cord_mode,
    }
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    # ------------- early-stop / time-aware controls --------------
    es_cfg = tr.get("early_stop", {})
    es_enable      = bool(es_cfg.get("enable", True))
    es_patience    = int (es_cfg.get("patience", 3))
    es_min_delta   = float(es_cfg.get("min_delta", 0.0005))
    time_limit_h   = float(tr.get("time_limit_h", 47.0))
    time_limit_sec = time_limit_h * 3600.0
    start_wall     = time.time()
    print(f"[ctrl] early_stop={es_enable} patience={es_patience} min_delta={es_min_delta} "
          f"time_limit_h={time_limit_h}", flush=True)

    # ------------- data --------------
    bs, nw = tr["batch_size"], tr["num_workers"]
    in_memory = bool(tr.get("in_memory", False))
    print(f"[data] in_memory={in_memory}  (RAM-resident dataset path)"
          if in_memory else
          f"[data] in_memory=False  (h5-backed dataset path — slower)", flush=True)
    do_a = args.single_domain != "jc"
    do_j = args.single_domain != "atlas"
    ds_a_tr = ds_j_tr = None
    dl_a_tr = dl_j_tr = None
    dl_a_va = dl_j_va = []
    if do_a:
        ds_a_tr, dl_a_tr = make_loader_dispatch(cfg["cache"]["atlas_train"], bs, nw, True,  in_memory)
        _,       dl_a_va = make_loader_dispatch(cfg["cache"]["atlas_val"],   bs, nw, False, in_memory)
        print(f"[data] ATLAS train={len(ds_a_tr):,}  D_t={ds_a_tr.D_t}  C={ds_a_tr.C}", flush=True)
    if do_j:
        ds_j_tr, dl_j_tr = make_loader_dispatch(cfg["cache"]["jc_train"],    bs, nw, True,  in_memory)
        _,       dl_j_va = make_loader_dispatch(cfg["cache"]["jc_val"],      bs, nw, False, in_memory)
        print(f"[data] JC    train={len(ds_j_tr):,}  D_t={ds_j_tr.D_t}  C={ds_j_tr.C}", flush=True)

    # ------------- model (v2: RAI fusion + Class-Conditional Backbone) --
    m_cfg = JetFuseTinyV2Config(**cfg["model"])
    if do_a:
        assert m_cfg.atlas_num_classes == ds_a_tr.C
        assert m_cfg.d_teacher         == ds_a_tr.D_t
    if do_j:
        assert m_cfg.jc_num_classes    == ds_j_tr.C
        assert m_cfg.d_teacher         == ds_j_tr.D_t
    model = JetFuseTinyV2Model(m_cfg).to(device)
    print(f"[model] JetFuse-Tiny v2 (RAI={m_cfg.use_rai}, CCB={m_cfg.use_ccb}, "
          f"residual={getattr(m_cfg, 'use_residual', False)}) "
          f"params: {model.num_parameters()/1e3:.1f}k", flush=True)
    print(f"[model] cfg={m_cfg}", flush=True)

    # ------------- CoRD setup (per-domain) --------------
    cord_cfg_dict = cfg.get("cord", {})
    acord_cfg_dict = cfg.get("adaptive_cord", {})
    cord_mode_cfg = cord_cfg_dict.get("mode", "off")
    cord_mode = args.cord_mode if args.cord_mode is not None else cord_mode_cfg
    cord_a = cord_j = None
    adapter_a = adapter_j = None

    # Check if using Adaptive CoRD
    use_adaptive = (cord_mode == "adaptive" or bool(acord_cfg_dict))
    # If adaptive_cord block is present, override cord_mode so the branch below runs
    if use_adaptive and cord_mode == "off":
        cord_mode = "adaptive"

    if cord_mode != "off":
        if use_adaptive:
            # Adaptive CoRD
            acord_cfg = AdaptiveCoRDConfig(
                mode="adaptive",
                kappa=float(acord_cfg_dict.get("kappa", 5.0)),
                lambda_kd=float(acord_cfg_dict.get("lambda_kd", 1.0)),
                base_beta=float(acord_cfg_dict.get("base_beta", 0.5)),
                T=float(acord_cfg_dict.get("T", 4.0)),
                proto_momentum=float(acord_cfg_dict.get("proto_momentum", 0.99)),
                proto_warmup_steps=int(acord_cfg_dict.get("proto_warmup_steps", 200)),
                use_only_correct_for_proto=bool(acord_cfg_dict.get("use_only_correct_for_proto", True)),
                teacher_acc_scale=float(acord_cfg_dict.get("teacher_acc_scale", 5.0)),
                learn_alpha=bool(acord_cfg_dict.get("learn_alpha", True)),
                init_alpha=float(acord_cfg_dict.get("init_alpha", 0.0)),
                # Plan D — saturation mask: zero β_c on classes the teacher
                # already nails (default 1.01 = disabled).
                saturation_mask_acc=float(acord_cfg_dict.get("saturation_mask_acc", 1.01)),
                # Outer beta scale = base_beta so variants v1/v2 differ meaningfully
                beta=float(acord_cfg_dict.get("base_beta", 0.5)),
            )
            if do_a:
                cord_a = AdaptiveCoRDLoss(num_classes=ds_a_tr.C,
                                          d_teacher=ds_a_tr.D_t,
                                          cfg=acord_cfg).to(device)
                adapter_a = EmbeddingAdapter(m_cfg.d_model, ds_a_tr.D_t).to(device)
            if do_j:
                cord_j = AdaptiveCoRDLoss(num_classes=ds_j_tr.C,
                                          d_teacher=ds_j_tr.D_t,
                                          cfg=acord_cfg).to(device)
                adapter_j = EmbeddingAdapter(m_cfg.d_model, ds_j_tr.D_t).to(device)
            print(f"[adaptive-cord] cfg={acord_cfg}", flush=True)
        else:
            # Original CoRD
            cord_cfg = CoRDConfig(
                mode=cord_mode,
                kappa=float(cord_cfg_dict.get("kappa", 5.0)),
                lambda_kd=float(cord_cfg_dict.get("lambda_kd", 1.0)),
                beta=float(cord_cfg_dict.get("beta", 0.5)),
                T=float(cord_cfg_dict.get("T", 4.0)),
                proto_momentum=float(cord_cfg_dict.get("proto_momentum", 0.99)),
                proto_warmup_steps=int(cord_cfg_dict.get("proto_warmup_steps", 200)),
                use_only_correct_for_proto=bool(cord_cfg_dict.get("use_only_correct_for_proto", True)),
            )
            if do_a:
                cord_a = CoRDLoss(num_classes=ds_a_tr.C,
                                  d_teacher=ds_a_tr.D_t,
                                  cfg=cord_cfg).to(device)
                adapter_a = EmbeddingAdapter(m_cfg.d_model, ds_a_tr.D_t).to(device)
            if do_j:
                cord_j = CoRDLoss(num_classes=ds_j_tr.C,
                                  d_teacher=ds_j_tr.D_t,
                                  cfg=cord_cfg).to(device)
                adapter_j = EmbeddingAdapter(m_cfg.d_model, ds_j_tr.D_t).to(device)
            print(f"[cord] mode={cord_mode} cfg={cord_cfg}", flush=True)
    else:
        print("[cord] mode=off (plain KD)", flush=True)

    # ------------- optim --------------
    # Include adapter / cord params if CoRD is enabled
    # For Adaptive CoRD, also include learnable alpha parameters
    train_params = list(model.parameters())
    if adapter_a is not None: train_params += list(adapter_a.parameters())
    if adapter_j is not None: train_params += list(adapter_j.parameters())
    # alpha params get their own (higher-LR, no-WD) group so they can
    # actually move within early-stop budget
    alpha_params = []
    if use_adaptive:
        for cord_loss in (cord_a, cord_j):
            if cord_loss is None: continue
            for n, p in cord_loss.named_parameters():
                if "alpha" in n:
                    alpha_params.append(p)
                else:
                    train_params.append(p)
    alpha_lr = float(acord_cfg_dict.get("alpha_lr", tr["lr"] * 25.0)) if use_adaptive else 0.0
    param_groups = [{"params": train_params, "lr": tr["lr"],
                     "weight_decay": tr["weight_decay"]}]
    if alpha_params:
        param_groups.append({"params": alpha_params, "lr": alpha_lr,
                             "weight_decay": 0.0})
        print(f"[adaptive-cord] alpha_lr={alpha_lr:.2e} (#alpha params={sum(p.numel() for p in alpha_params)})", flush=True)
    opt = torch.optim.AdamW(param_groups)
    scaler = torch.cuda.amp.GradScaler(enabled=tr["amp"])
    ema = None
    if cfg.get("ema", {}).get("enabled", True):
        ema = ModelEMA(model, decay=cfg["ema"].get("decay", 0.999))
        print(f"[ema] enabled decay={ema.decay}", flush=True)

    # ------------- loss weights (with ablation overrides) --------------
    L = cfg["loss"]
    w_a_ce = float(L.get("atlas", {}).get("a_ce", 1.0))
    w_a_kd = float(L.get("atlas", {}).get("a_kd", 1.0))
    T_a    = float(L.get("atlas", {}).get("T",    4.0))
    w_j_ce = float(L.get("jc",    {}).get("a_ce", 1.0))
    w_j_kd = float(L.get("jc",    {}).get("a_kd", 1.0))
    T_j    = float(L.get("jc",    {}).get("T",    4.0))
    if args.hard_label_only:
        w_a_kd = 0.0; w_j_kd = 0.0
        print("[ablation] hard-label-only: a_kd=0 both domains", flush=True)
    if args.single_domain == "atlas":
        w_j_ce = w_j_kd = 0.0
        print("[ablation] single-domain=atlas: JC weights=0", flush=True)
    elif args.single_domain == "jc":
        w_a_ce = w_a_kd = 0.0
        print("[ablation] single-domain=jc: ATLAS weights=0", flush=True)
    print(f"[loss] ATLAS a_ce={w_a_ce} a_kd={w_a_kd} T={T_a}  |  "
          f"JC a_ce={w_j_ce} a_kd={w_j_kd} T={T_j}", flush=True)

    # ------------- v2 RAI-fusion loss weights ----------
    # The fused output is r·teacher + (1-r)·student. If gate r saturates to 1,
    # the student gets no gradient and the model degenerates into a teacher
    # copy. We add two complementary losses to keep the student path alive
    # AND to anchor the gate to the *training-time* reliability r_i used by
    # A-CoRD (1[ŷ_t==y]·σ(κ·margin)).
    v2_cfg = cfg.get("v2_loss", {})
    w_stu_ce  = float(v2_cfg.get("stu_ce",  0.5))   # CE on student_logits
    w_gate_a  = float(v2_cfg.get("gate_anchor", 0.05))
    # Anchor target uses the same κ as A-CoRD (defaults to 5.0).
    gate_kappa = float(cfg.get("adaptive_cord", {}).get("kappa",
                       cfg.get("cord", {}).get("kappa", 5.0)))
    print(f"[v2_loss] stu_ce={w_stu_ce} gate_anchor={w_gate_a} kappa={gate_kappa}",
          flush=True)
    use_v2 = bool(getattr(model.cfg, "use_rai", False))
    # RCD^2 depth-gate loss
    use_rcd2 = bool(getattr(model.cfg, "use_rcd2", False))
    w_rcd2 = float(v2_cfg.get("rcd2_weight", 0.01))  # light weight — depth is auxiliary
    if use_rcd2:
        print(f"[rcd2] ON  weight={w_rcd2}  threshold={model.cfg.rcd2_threshold}", flush=True)

    # ------------- bg-rejection-aware losses (HND + PWP) -------------------
    # New algorithmic contribution. These two losses operate on the FUSED
    # logits (after RAI mix) and directly target the bg-rej tail metrics:
    #
    #   HND — anti-distillation push on (true-bg) jets the teacher mis-ranks
    #         (D_teacher > threshold), pulling student D BELOW a target.
    #         Directly attacks Hqql@0.99 / Tbl@0.995 / b-vs-c@0.77.
    #
    #   PWP — differentiable soft-quantile surrogate for 1/eps_bg at a set
    #         of TRAINING quantiles ({0.30, 0.50, 0.70, 0.90} by default)
    #         that are deliberately DISJOINT from the working points we
    #         report ({0.77, 0.99, 0.995, 0.5}). This avoids any test-set
    #         threshold leakage while still rewarding the right quantity.
    #
    # Both default OFF. Enable per-config in a top-level `bgrej:` block.
    bgrej_cfg_dict = cfg.get("bgrej", {})
    bgrej_loss = None
    if bgrej_cfg_dict and (bgrej_cfg_dict.get("hnd_enabled", False) or
                           bgrej_cfg_dict.get("pwp_enabled", False)):
        bgrej_cfg = BgRejConfig(
            hnd_enabled=bool(bgrej_cfg_dict.get("hnd_enabled", False)),
            pwp_enabled=bool(bgrej_cfg_dict.get("pwp_enabled", False)),
            hnd_teacher_thresh=float(bgrej_cfg_dict.get("hnd_teacher_thresh", 0.9)),
            hnd_weight        =float(bgrej_cfg_dict.get("hnd_weight",        0.1)),
            hnd_sharpness     =float(bgrej_cfg_dict.get("hnd_sharpness",     8.0)),
            hnd_target        =float(bgrej_cfg_dict.get("hnd_target",        0.4)),
            pwp_train_quantiles=tuple(bgrej_cfg_dict.get("pwp_train_quantiles",
                                                         (0.30, 0.50, 0.70, 0.90))),
            pwp_sharpness     =float(bgrej_cfg_dict.get("pwp_sharpness",     20.0)),
            pwp_weight        =float(bgrej_cfg_dict.get("pwp_weight",        0.05)),
            pwp_min_sig       =int  (bgrej_cfg_dict.get("pwp_min_sig",       8)),
            pwp_min_bg        =int  (bgrej_cfg_dict.get("pwp_min_bg",        8)),
        )
        # Allow per-domain pair overrides; otherwise use sensible defaults.
        if "atlas_pairs" in bgrej_cfg_dict:
            bgrej_cfg.atlas_pairs = tuple(tuple(p) for p in bgrej_cfg_dict["atlas_pairs"])
        if "jc_pairs" in bgrej_cfg_dict:
            bgrej_cfg.jc_pairs = tuple(tuple(p) for p in bgrej_cfg_dict["jc_pairs"])
        if "hnd_atlas_pairs" in bgrej_cfg_dict:
            bgrej_cfg.hnd_atlas_pairs = tuple(tuple(p) for p in bgrej_cfg_dict["hnd_atlas_pairs"])
        if "hnd_jc_pairs" in bgrej_cfg_dict:
            bgrej_cfg.hnd_jc_pairs = tuple(tuple(p) for p in bgrej_cfg_dict["hnd_jc_pairs"])
        bgrej_loss = BgRejLoss(bgrej_cfg).to(device)
        print(f"[bgrej] ON  hnd={bgrej_cfg.hnd_enabled}(w={bgrej_cfg.hnd_weight}) "
              f"pwp={bgrej_cfg.pwp_enabled}(w={bgrej_cfg.pwp_weight}) "
              f"train_q={bgrej_cfg.pwp_train_quantiles}", flush=True)
    else:
        print("[bgrej] OFF (no bgrej block in config, or both flags false)", flush=True)

    # ------------- Advanced KD (WTTM + DKD + LogitStd + ScaleKD) -----------
    # Four recent KD innovations integrated on top of A-CoRD's r_i weighting.
    # See distill/jetfuse/advanced_kd.py for full method descriptions.
    # All default OFF; enable per-method in a top-level `advanced_kd:` block.
    akd_cfg_dict = cfg.get("advanced_kd", {})
    akd_a = akd_j = None
    w_akd = float(akd_cfg_dict.get("weight", 0.0))
    if akd_cfg_dict and w_akd > 0 and any(
        akd_cfg_dict.get(k, False) for k in
        ("wttm_enabled", "logitstd_enabled", "scalekd_enabled", "dkd_enabled")):
        akd_cfg = AdvancedKDConfig(
            wttm_enabled=bool(akd_cfg_dict.get("wttm_enabled", False)),
            logitstd_enabled=bool(akd_cfg_dict.get("logitstd_enabled", False)),
            scalekd_enabled=bool(akd_cfg_dict.get("scalekd_enabled", False)),
            dkd_enabled=bool(akd_cfg_dict.get("dkd_enabled", False)),
            wttm_init_gamma=float(akd_cfg_dict.get("wttm_init_gamma", 1.0)),
            wttm_learn_gamma=bool(akd_cfg_dict.get("wttm_learn_gamma", True)),
            scalekd_bottleneck=int(akd_cfg_dict.get("scalekd_bottleneck", 0)),
            dkd_alpha=float(akd_cfg_dict.get("dkd_alpha", 1.0)),
            dkd_beta=float(akd_cfg_dict.get("dkd_beta", 1.0)),
        )
        if do_a:
            akd_a = AdvancedKDLoss(num_classes=ds_a_tr.C, cfg=akd_cfg).to(device)
        if do_j:
            akd_j = AdvancedKDLoss(num_classes=ds_j_tr.C, cfg=akd_cfg).to(device)
        n_akd_params = sum(p.numel() for p in (list(akd_a.parameters()) +
                                                 list(akd_j.parameters())))
        print(f"[advanced_kd] ON  w={w_akd}  wttm={akd_cfg.wttm_enabled}  "
              f"dkd={akd_cfg.dkd_enabled}  logitstd={akd_cfg.logitstd_enabled}  "
              f"scalekd={akd_cfg.scalekd_enabled}  params={n_akd_params}", flush=True)
        # Add advanced KD params to optimiser
        if akd_a is not None:
            train_params += list(akd_a.parameters())
        if akd_j is not None:
            train_params += list(akd_j.parameters())
    else:
        print("[advanced_kd] OFF", flush=True)

    # ------------- RGC: Reliability-Gated Correction loss weights ----------
    # New algorithmic contribution. When model.cfg.rgc_enabled is True we
    # add three terms on top of CE:
    #   λ_anchor * KL(final||teacher) — keep Δ near zero where teacher OK
    #   λ_rel    * BCE(r, [t_pred==y]) — supervise gate w/ ground-truth t-correctness
    #   λ_reg    * ||Δ||²              — keep nudges small
    # Defaults pulled from cfg["rgc"], all overridable per-CLI later.
    rgc_cfg = cfg.get("rgc", {})
    rgc_on  = bool(getattr(model.cfg, "rgc_enabled", False))
    rgc_lam_anchor = float(rgc_cfg.get("lambda_anchor", 0.5))
    rgc_lam_rel    = float(rgc_cfg.get("lambda_rel",    0.2))
    rgc_lam_reg    = float(rgc_cfg.get("lambda_reg",    1e-3))
    rgc_T          = float(rgc_cfg.get("T",             4.0))
    if rgc_on:
        print(f"[rgc] ON  λ_anchor={rgc_lam_anchor}  λ_rel={rgc_lam_rel}  "
              f"λ_reg={rgc_lam_reg}  T={rgc_T}", flush=True)

    # ------------- schedule --------------
    epochs       = int(tr["epochs"])
    warmup_steps = int(tr.get("warmup_steps", 1000))
    if do_a and do_j:
        steps_per_ep = min(len(dl_a_tr), len(dl_j_tr))
    elif do_a:
        steps_per_ep = len(dl_a_tr)
    else:
        steps_per_ep = len(dl_j_tr)
    total_steps  = epochs * steps_per_ep
    base_lr      = tr["lr"]
    log_every    = int(tr.get("log_every", 200))
    print(f"[sched] epochs={epochs} steps/ep={steps_per_ep} total={total_steps} "
          f"warmup={warmup_steps}", flush=True)

    def lr_at(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # ------------- resume --------------
    start_epoch = 0
    gs = 0
    best_metric = -1.0
    best_epoch  = -1
    patience_counter = 0
    chain_idx = 0
    last_path = out_dir / "last.pt"
    if last_path.exists() and not args.force_restart:
        print(f"[resume] loading {last_path}", flush=True)
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        if ema is not None and ck.get("ema") is not None:
            ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        # CoRD / adapter state (only if present in ckpt AND created this run)
        if adapter_a is not None and ck.get("adapter_a") is not None:
            adapter_a.load_state_dict(ck["adapter_a"])
            print("[resume] adapter_a restored", flush=True)
        if adapter_j is not None and ck.get("adapter_j") is not None:
            adapter_j.load_state_dict(ck["adapter_j"])
            print("[resume] adapter_j restored", flush=True)
        if cord_a is not None and ck.get("cord_a") is not None:
            cord_a.load_state_dict(ck["cord_a"])
            print("[resume] cord_a (prototypes) restored", flush=True)
        if cord_j is not None and ck.get("cord_j") is not None:
            cord_j.load_state_dict(ck["cord_j"])
            print("[resume] cord_j (prototypes) restored", flush=True)
        if akd_a is not None and ck.get("akd_a") is not None:
            akd_a.load_state_dict(ck["akd_a"])
            print("[resume] akd_a restored", flush=True)
        if akd_j is not None and ck.get("akd_j") is not None:
            akd_j.load_state_dict(ck["akd_j"])
            print("[resume] akd_j restored", flush=True)
        torch.set_rng_state(ck["rng_state"]["torch"])
        if torch.cuda.is_available() and ck["rng_state"].get("cuda"):
            try:
                torch.cuda.set_rng_state_all(ck["rng_state"]["cuda"])
            except Exception as e:
                print(f"[resume] cuda RNG restore failed (non-fatal): {e}", flush=True)
        np.random.set_state(ck["rng_state"]["numpy"])
        random.setstate(ck["rng_state"]["python"])
        start_epoch      = ck["epoch"] + 1
        gs               = ck["global_step"]
        best_metric      = ck["best_metric"]
        best_epoch       = ck["best_epoch"]
        patience_counter = ck["patience_counter"]
        chain_idx        = ck.get("chain_idx", 0) + 1
        print(f"[resume] start_epoch={start_epoch} gs={gs} "
              f"best={best_metric:.4f}@ep{best_epoch} patience={patience_counter}/{es_patience} "
              f"chain_idx={chain_idx}", flush=True)
    else:
        if last_path.exists() and args.force_restart:
            print(f"[resume] --force-restart: ignoring existing {last_path}", flush=True)
        else:
            print(f"[resume] no existing ckpt, fresh start", flush=True)

    # ------------- train loop --------------
    history_path = out_dir / "history.jsonl"
    early_stopped = False
    time_quit     = False

    for ep in range(start_epoch, epochs):
        model.train()
        it_a = iter(dl_a_tr) if do_a else None
        it_j = iter(dl_j_tr) if do_j else None
        t0 = time.time()
        loss_sum = 0.0; loss_n = 0

        for step in range(steps_per_ep):
            lr_now = base_lr * lr_at(gs)
            for g in opt.param_groups:
                # First group = main; rest (alpha) keeps its own base lr
                if g is opt.param_groups[0]:
                    g["lr"] = lr_now
                else:
                    g["lr"] = alpha_lr * lr_at(gs)

            opt.zero_grad(set_to_none=True)
            losses = {}
            total = torch.zeros((), device=device)

            with torch.cuda.amp.autocast(enabled=tr["amp"]):
                # ----- ATLAS micro-step -----
                if do_a:
                    b = next(it_a)
                    e = b["e_t"].to(device, non_blocking=True)
                    y = b["y"].to(device, non_blocking=True)
                    tl = b["t_logits"].to(device, non_blocking=True)
                    # v2 always passes t_logits (RAI/CCB consume them)
                    out = model(e, "atlas", t_logits=tl)
                    # v2 split: CE on the *fused* output (drives gate to be useful);
                    #           A-CoRD KD/repair on student_logits (free path)
                    final_logits   = out["logits"]
                    student_logits = out.get("student_logits", final_logits)
                    ce_a = F.cross_entropy(final_logits, y)
                    loss_a = w_a_ce * ce_a
                    losses["ce_a"] = ce_a.detach()
                    if rgc_on:
                        # legacy RGC path — kept for reproducibility, not used in v2 default
                        anch = rgc_anchor_loss(final_logits, tl, T=rgc_T)
                        rel  = rgc_reliability_loss(out["gate_logit"], tl, y)
                        reg  = rgc_residual_reg(out["delta"])
                        loss_a = loss_a + rgc_lam_anchor * anch \
                                       + rgc_lam_rel    * rel  \
                                       + rgc_lam_reg    * reg
                        losses["anch_a"] = anch.detach()
                        losses["rel_a"]  = rel.detach()
                        losses["g_a"]    = out["gate"].mean().detach()
                        losses["d_a"]    = out["delta"].abs().mean().detach()
                    elif cord_a is not None:
                        # CoRD path: KD/repair on student_logits (student must be
                        # competitive on its own, gate then learns when to defer)
                        z_proj_a = adapter_a(out["jet_emb"])
                        L_kd_w, L_repair, info_a = cord_a(
                            student_logits.float(), tl.float(),
                            e.float(), y, z_proj_a.float(), T=T_a)
                        loss_a = loss_a + cord_a.cfg.lambda_kd * L_kd_w + cord_a.cfg.beta * L_repair
                        losses["kdw_a"]    = L_kd_w.detach()
                        losses["rep_a"]    = L_repair.detach()
                        losses["r_a"]      = info_a["r_mean"].detach()
                        losses["tacc_a"]   = info_a["teacher_acc"].detach()
                        # Advanced KD on top of A-CoRD's reliability weighting
                        if akd_a is not None:
                            with torch.no_grad():
                                r_i_a, _ = cord_a.reliability(tl, y)
                            L_akd_a, info_akd_a = akd_a(
                                student_logits.float(), tl.float(), y,
                                r_i_a.detach(), T=T_a)
                            loss_a = loss_a + w_akd * L_akd_a
                            losses["akd_a"] = L_akd_a.detach()
                        # v2 auxiliaries: keep student path alive + anchor gate
                        if use_v2 and "gate_logit" in out:
                            stu_ce_a = F.cross_entropy(student_logits, y)
                            ga_a = v2_gate_anchor(out["gate_logit"], tl, y, kappa=gate_kappa)
                            loss_a = loss_a + w_stu_ce * stu_ce_a + w_gate_a * ga_a
                            losses["sce_a"] = stu_ce_a.detach()
                            losses["ga_a"]  = ga_a.detach()
                            losses["g_a"]   = out["gate"].mean().detach()
                        # RCD² depth-gate BCE: train depth_conf to track r_i
                        if use_rcd2 and "depth_conf" in out:
                            with torch.no_grad():
                                r_i_a, _ = cord_a.reliability(tl, y)
                            with torch.cuda.amp.autocast(enabled=False):
                                dc_a = F.binary_cross_entropy(
                                    out["depth_conf"].squeeze(-1).float(), r_i_a.float().detach())
                            loss_a = loss_a + w_rcd2 * dc_a
                            losses["dc_a"] = dc_a.detach()
                            losses["skip_a"] = out.get("rcd2_skip_frac",
                                                       torch.tensor(0.0, device=device))
                    elif w_a_kd > 0:
                        kd_a = kd_kl(student_logits, tl, T_a)
                        loss_a = loss_a + w_a_kd * kd_a
                        losses["kd_a"] = kd_a.detach()
                    # ----- bg-rejection-aware losses (HND + PWP) on fused logits -----
                    if bgrej_loss is not None:
                        L_bg_a, info_bg_a = bgrej_loss(final_logits, tl, y, "atlas")
                        if L_bg_a.requires_grad:  # guard: skip if no hard negatives this batch
                            loss_a = loss_a + L_bg_a
                        if "hnd" in info_bg_a:
                            losses["hnd_a"] = torch.tensor(info_bg_a["hnd"], device=device)
                        if "pwp" in info_bg_a:
                            losses["pwp_a"] = torch.tensor(info_bg_a["pwp"], device=device)
                    total = total + loss_a

                # ----- JC micro-step -----
                if do_j:
                    b = next(it_j)
                    e = b["e_t"].to(device, non_blocking=True)
                    y = b["y"].to(device, non_blocking=True)
                    tl = b["t_logits"].to(device, non_blocking=True)
                    out = model(e, "jc", t_logits=tl)
                    final_logits   = out["logits"]
                    student_logits = out.get("student_logits", final_logits)
                    ce_j = F.cross_entropy(final_logits, y)
                    loss_j = w_j_ce * ce_j
                    losses["ce_j"] = ce_j.detach()
                    if rgc_on:
                        anch = rgc_anchor_loss(final_logits, tl, T=rgc_T)
                        rel  = rgc_reliability_loss(out["gate_logit"], tl, y)
                        reg  = rgc_residual_reg(out["delta"])
                        loss_j = loss_j + rgc_lam_anchor * anch \
                                       + rgc_lam_rel    * rel  \
                                       + rgc_lam_reg    * reg
                        losses["anch_j"] = anch.detach()
                        losses["rel_j"]  = rel.detach()
                        losses["g_j"]    = out["gate"].mean().detach()
                        losses["d_j"]    = out["delta"].abs().mean().detach()
                    elif cord_j is not None:
                        z_proj_j = adapter_j(out["jet_emb"])
                        L_kd_w, L_repair, info_j = cord_j(
                            student_logits.float(), tl.float(),
                            e.float(), y, z_proj_j.float(), T=T_j)
                        loss_j = loss_j + cord_j.cfg.lambda_kd * L_kd_w + cord_j.cfg.beta * L_repair
                        losses["kdw_j"]    = L_kd_w.detach()
                        losses["rep_j"]    = L_repair.detach()
                        losses["r_j"]      = info_j["r_mean"].detach()
                        losses["tacc_j"]   = info_j["teacher_acc"].detach()
                        # Advanced KD on top of A-CoRD's reliability weighting
                        if akd_j is not None:
                            with torch.no_grad():
                                r_i_j, _ = cord_j.reliability(tl, y)
                            L_akd_j, info_akd_j = akd_j(
                                student_logits.float(), tl.float(), y,
                                r_i_j.detach(), T=T_j)
                            loss_j = loss_j + w_akd * L_akd_j
                            losses["akd_j"] = L_akd_j.detach()
                        if use_v2 and "gate_logit" in out:
                            stu_ce_j = F.cross_entropy(student_logits, y)
                            ga_j = v2_gate_anchor(out["gate_logit"], tl, y, kappa=gate_kappa)
                            loss_j = loss_j + w_stu_ce * stu_ce_j + w_gate_a * ga_j
                            losses["sce_j"] = stu_ce_j.detach()
                            losses["ga_j"]  = ga_j.detach()
                            losses["g_j"]   = out["gate"].mean().detach()
                        # RCD² depth-gate BCE for JC
                        if use_rcd2 and "depth_conf" in out:
                            with torch.no_grad():
                                r_i_j, _ = cord_j.reliability(tl, y)
                            with torch.cuda.amp.autocast(enabled=False):
                                dc_j = F.binary_cross_entropy(
                                    out["depth_conf"].squeeze(-1).float(), r_i_j.float().detach())
                            loss_j = loss_j + w_rcd2 * dc_j
                            losses["dc_j"] = dc_j.detach()
                            losses["skip_j"] = out.get("rcd2_skip_frac",
                                                       torch.tensor(0.0, device=device))
                    elif w_j_kd > 0:
                        kd_j = kd_kl(student_logits, tl, T_j)
                        loss_j = loss_j + w_j_kd * kd_j
                        losses["kd_j"] = kd_j.detach()
                    # ----- bg-rejection-aware losses (HND + PWP) on fused logits -----
                    if bgrej_loss is not None:
                        L_bg_j, info_bg_j = bgrej_loss(final_logits, tl, y, "jc")
                        if L_bg_j.requires_grad:  # guard: skip if no hard negatives this batch
                            loss_j = loss_j + L_bg_j
                        if "hnd" in info_bg_j:
                            losses["hnd_j"] = torch.tensor(info_bg_j["hnd"], device=device)
                        if "pwp" in info_bg_j:
                            losses["pwp_j"] = torch.tensor(info_bg_j["pwp"], device=device)
                    total = total + loss_j

            scaler.scale(total).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_params + alpha_params, max_norm=1.0)
            scaler.step(opt); scaler.update()
            if ema is not None: ema.update(model)

            loss_sum += float(total); loss_n += 1
            gs += 1
            if step % log_every == 0:
                msg = (f"[ep {ep} step {step}/{steps_per_ep} gs {gs}] "
                       f"loss={float(total):.4f}  " +
                       "  ".join(f"{k}={v.item():.3f}" for k, v in losses.items()) +
                       f"  lr={lr_now:.2e}")
                print(msg, flush=True)

        # ---- end-of-epoch eval ----
        val     = evaluate(model,      dl_a_va, dl_j_va, device, do_a, do_j)
        val_ema = evaluate(ema.shadow, dl_a_va, dl_j_va, device, do_a, do_j) if ema else None
        # Model-selection metric: prefer combined acc+bg_rej if configured
        # (recommended for long training; plain ACC saturates after ep0).
        use_combined  = bool(cfg.get("train", {}).get("metric_combined", False))
        bg_w_combined = float(cfg.get("train", {}).get("metric_bg_weight", 0.05))
        if use_combined:
            raw_avg = combined_metric(val,     do_a, do_j, bg_weight=bg_w_combined)
            ema_avg = combined_metric(val_ema, do_a, do_j, bg_weight=bg_w_combined) if val_ema else raw_avg
        else:
            raw_avg = avg_acc(val,     do_a, do_j)
            ema_avg = avg_acc(val_ema, do_a, do_j) if val_ema else raw_avg
        metric  = max(raw_avg, ema_avg)

        ep_time = time.time() - t0
        msg = f"[ep {ep}] "
        if do_a: msg += f"atlas={val['atlas_acc']:.4f}/agree={val['atlas_agree']:.4f}  "
        if do_j: msg += f"jc={val['jc_acc']:.4f}/agree={val['jc_agree']:.4f}"
        if val_ema is not None:
            msg += "  | EMA "
            if do_a: msg += f"atlas={val_ema['atlas_acc']:.4f}/agree={val_ema['atlas_agree']:.4f}  "
            if do_j: msg += f"jc={val_ema['jc_acc']:.4f}/agree={val_ema['jc_agree']:.4f}"
        msg += f"  metric={metric:.4f}  ep_time={ep_time:.1f}s"
        print(msg, flush=True)

        # ---- physics-flavoured bg-rejection (key WPs only, EMA-side) ----
        # Format: bg_rej[student] (teacher) so you can spot the moment
        # student crosses (or fails to cross) the teacher line.
        bg_src = val_ema if val_ema is not None else val
        if do_a and bg_src["atlas_bg_rej"]:
            bg = bg_src["atlas_bg_rej"]
            line = "  ".join(
                f"{k}={bg[k]:.2f}({bg[f'{k}_tch']:.2f})"
                for k, *_ in ATLAS_KEY_BGS)
            print(f"[ep {ep}] ATLAS 1/eps_bg [stu(tch)]: {line}", flush=True)
        if do_j and bg_src["jc_bg_rej"]:
            bg = bg_src["jc_bg_rej"]
            line = "  ".join(
                f"{k}={bg[k]:.2f}({bg[f'{k}_tch']:.2f})"
                for k, *_ in JC_KEY_BGS)
            print(f"[ep {ep}] JC    1/eps_bg [stu(tch)]: {line}", flush=True)

        # ---- early-stop bookkeeping ----
        improved = metric > best_metric + es_min_delta
        if improved:
            best_metric = metric
            best_epoch  = ep
            patience_counter = 0
        else:
            patience_counter += 1
        print(f"[track] best={best_metric:.4f}@ep{best_epoch}  "
              f"patience={patience_counter}/{es_patience}  improved={improved}", flush=True)

        # ---- structured history line ----
        hist = {
            "epoch": ep, "gs": gs, "chain_idx": chain_idx,
            "loss_train_mean": loss_sum / max(1, loss_n),
            "val": val, "val_ema": val_ema,
            "metric": metric, "best_metric": best_metric, "best_epoch": best_epoch,
            "patience_counter": patience_counter, "lr": lr_now,
            "ep_time_sec": ep_time, "wall_elapsed_h": (time.time() - start_wall) / 3600.0,
        }
        with open(history_path, "a") as f:
            f.write(json.dumps(hist) + "\n")

        # ---- save ckpt (state for resume) ----
        ck = {
            "model":  model.state_dict(),
            "ema":    (ema.shadow.state_dict() if ema is not None else None),
            "opt":    opt.state_dict(),
            "scaler": scaler.state_dict(),
            "adapter_a": (adapter_a.state_dict() if adapter_a is not None else None),
            "adapter_j": (adapter_j.state_dict() if adapter_j is not None else None),
            "cord_a":    (cord_a.state_dict()    if cord_a    is not None else None),
            "cord_j":    (cord_j.state_dict()    if cord_j    is not None else None),
            "akd_a":     (akd_a.state_dict()     if akd_a     is not None else None),
            "akd_j":     (akd_j.state_dict()     if akd_j     is not None else None),
            "rng_state": {
                "torch":  torch.get_rng_state(),
                "cuda":   (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                "numpy":  np.random.get_state(),
                "python": random.getstate(),
            },
            "global_step":      gs,
            "epoch":            ep,
            "best_metric":      best_metric,
            "best_epoch":       best_epoch,
            "patience_counter": patience_counter,
            "chain_idx":        chain_idx,
            "cfg":              cfg,
            "val":              val,
            "val_ema":          val_ema,
        }
        atomic_save(ck, out_dir / "last.pt")
        if improved:
            atomic_save(ck, out_dir / "best.pt")
            print(f"[ckpt] new best @ep{ep} metric={metric:.4f} -> best.pt", flush=True)

        # ---- early-stop trigger ----
        if es_enable and patience_counter >= es_patience:
            print(f"[early-stop] converged @ ep{ep} "
                  f"(patience={patience_counter} >= {es_patience}). best={best_metric:.4f}@ep{best_epoch}",
                  flush=True)
            (out_dir / "EARLY_STOPPED").touch()
            early_stopped = True
            break

        # ---- time-aware quit ----
        elapsed = time.time() - start_wall
        if elapsed > time_limit_sec:
            print(f"[time] elapsed {elapsed/3600:.2f}h > {time_limit_h}h, safe quit "
                  f"(will resume in next job).", flush=True)
            time_quit = True
            break

        # ---- user STOP flag ----
        if (out_dir / "STOP").exists():
            print(f"[user] STOP flag detected, saving and exit cleanly.", flush=True)
            (out_dir / "EARLY_STOPPED").touch()
            early_stopped = True
            break

    # ---- finalize ----
    if not early_stopped and not time_quit:
        # natural completion (hit epochs limit)
        print(f"[done] reached max epochs={epochs}. best={best_metric:.4f}@ep{best_epoch}", flush=True)
        (out_dir / "EARLY_STOPPED").touch()
        early_stopped = True

    # Signal slurm chain: exit 0 always, but the EARLY_STOPPED flag tells the
    # slurm script whether to resubmit.
    print(f"[exit] early_stopped={early_stopped} time_quit={time_quit} "
          f"best={best_metric:.4f}@ep{best_epoch}", flush=True)


if __name__ == "__main__":
    main()
