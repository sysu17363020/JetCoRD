#!/usr/bin/env python
"""eval_tiny_test.py — full test-set evaluation for a JetFuseTiny ckpt.

Reports — for both student (raw + EMA) and teacher:
  - overall acc
  - per-class acc
  - ATLAS 1/eps_bg @ 0.60/0.70/0.77/0.85 on (b-vs-u, b-vs-c, c-vs-u, c-vs-b)
  - JC    1/eps_bg @ 0.30/0.50/0.70   on (every Xxx-vs-QCD)

Output:
  - stdout pretty tables
  - JSON file alongside ckpt: <ckpt>.testeval.json  (overwritten)

Usage:
  python tools/eval_tiny_test.py distill/runs/jftiny_main_fast/best.pt
  python tools/eval_tiny_test.py distill/runs/jftiny_*/best.pt
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

# Make jetfuse import work when launched from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distill"))
from jetfuse.tiny_model    import JetFuseTinyModel, JetFuseTinyConfig
try:
    from jetfuse.tiny_model_v2 import JetFuseTinyV2Model, JetFuseTinyV2Config
    _HAS_V2 = True
except Exception:
    _HAS_V2 = False
from jetfuse.tiny_dataset_fast import InMemoryTeacherEmbDataset, collate_passthrough


# GN2 label order verified against pp_output_*.h5: flavour_label 0 → flavour 5
# (b), 1 → flavour 0 (u/light), 2 → flavour 4 (c). NOT [b, c, u]!
ATLAS_CLASSES = ["b", "u", "c"]
JC_CLASSES    = ["QCD","Hbb","Hcc","Hgg","H4q","Hqql","Zqq","Wqq","Tbqq","Tbl"]


# -------- per-domain discriminant functions --------
# ATLAS GN2 (ATL-PHYS-PUB-2023-021, eq.1):
#   D_b = log( p_b / (f_c * p_c + (1 - f_c) * p_u) ),   f_c = 0.20
#   D_c = log( p_c / (f_b * p_b + (1 - f_b) * p_u) ),   f_b = 0.30
# (We don't roll our own here — these are the *official* GN2 discriminants.)
ATLAS_FC = 0.20
ATLAS_FB = 0.30
_EPS = 1e-7

def disc_b(prob):
    """GN2 b-discriminant. prob: (N,3) with cols [b, u, c] (verified order)."""
    return np.log((prob[:, 0] + _EPS) /
                  (ATLAS_FC * prob[:, 2] + (1.0 - ATLAS_FC) * prob[:, 1] + _EPS))

def disc_c(prob):
    """GN2 c-discriminant."""
    return np.log((prob[:, 2] + _EPS) /
                  (ATLAS_FB * prob[:, 0] + (1.0 - ATLAS_FB) * prob[:, 1] + _EPS))

def disc_ovr(sig, bg):
    """ParT-paper / weaver convention OvO discriminant for JC:
    D = P_sig / (P_sig + P_bg).  This is the binary likelihood ratio in
    the softmax limit and matches Qu+ 2022 Table 7.
    """
    def _fn(prob):
        return prob[:, sig] / (prob[:, sig] + prob[:, bg] + 1e-30)
    return _fn


# -------- bg-pair specifications --------
# Each entry: (signal_cls, bg_cls, label, score_fn, eps_sig_tuple)
# ATLAS — GN2 convention (D_b for b-tag, D_c for c-tag; ATLAS WPs).
ATLAS_BG = [
    (0, 1, "b-vs-u",  disc_b,            (0.60, 0.70, 0.77, 0.85)),
    (0, 2, "b-vs-c",  disc_b,            (0.60, 0.70, 0.77, 0.85)),
    (2, 1, "c-vs-u",  disc_c,            (0.20, 0.30, 0.40)),
    (2, 0, "c-vs-b",  disc_c,            (0.20, 0.30, 0.40)),
]

# JC follows ParT (Qu+ 2022, Tab.2). Standard signals @ 0.30 / 0.50;
# the two semi-leptonic clean classes use much higher eps_sig because
# QCD bg is already nearly zero at low eps_sig.
JC_BG = (
    [(c, 0, f"{JC_CLASSES[c]}-vs-QCD", disc_ovr(c, 0), (0.30, 0.50))
     for c in range(1, len(JC_CLASSES))
     if JC_CLASSES[c] not in ("Hqql", "Tbl")]
    + [(5, 0, "Hqql-vs-QCD", disc_ovr(5, 0), (0.99,))]
    + [(9, 0, "Tbl-vs-QCD",  disc_ovr(9, 0), (0.995,))]
)


def bg_rej(y, prob, sig, bg, eff, score_fn):
    """1 / eps_bg at fixed eps_sig.

    score_fn(prob) -> 1D array of per-sample discriminant values.
    For ATLAS this is GN2's D_b / D_c log-likelihood; for JC it's p_sig - p_bg.
    """
    return bg_rej_detail(y, prob, sig, bg, eff, score_fn)[0]


def bg_rej_detail(y, prob, sig, bg, eff, score_fn):
    """As :func:`bg_rej` but also returns the pieces needed for a *paired*
    uncertainty on Delta R = R_stu - R_tch.

    Returns ``(R, eps_bg, pass_mask)`` where ``pass_mask`` is the per-background-jet
    boolean "survives the threshold" indicator, in the ORIGINAL jet order.  Two
    calls with the same ``y, sig, bg, eff`` (student prob vs teacher prob) return
    masks over the SAME jets -> elementwise aligned -> a paired contrast
    (referee #5: this is the correct uncertainty and is far tighter than the
    unpaired quadrature, since the two taggers agree on ~99% of jets).

    Degenerate: <10 sig or bg jets -> ``(nan, nan, None)``.
    """
    mask_s = (y == sig)
    mask_b = (y == bg)
    if mask_s.sum() < 10 or mask_b.sum() < 10:
        return float("nan"), float("nan"), None
    score = score_fn(prob)
    thr = np.quantile(score[mask_s], 1.0 - eff)
    passes = score[mask_b] >= thr
    eb = float(passes.mean())
    R = float("inf") if eb == 0.0 else 1.0 / eb
    return R, eb, passes


@torch.no_grad()
def infer(model, ds, domain, device, batch=4096, no_gate=False):
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0,
                    collate_fn=collate_passthrough)
    ys, sp, tp = [], [], []
    rgc = getattr(getattr(model, "cfg", None), "rgc_enabled", False)
    mc = getattr(model, "cfg", None)
    need_tl = bool(rgc \
                   or getattr(mc, "use_rai", False) \
                   or getattr(mc, "use_ccb", False))
    # referee #4: force the gate to 0 → report the student's own head.
    gate_ov = 0.0 if no_gate else None
    for batch_d in dl:
        e = batch_d["e_t"].to(device, non_blocking=True)
        y = batch_d["y"]
        t = batch_d["t_logits"]
        if need_tl:
            s_logits = model(e, domain,
                             t_logits=t.to(device, non_blocking=True),
                             gate_override=gate_ov)["logits"]
        else:
            s_logits = model(e, domain)["logits"]
        ys.append(y.numpy())
        sp.append(torch.softmax(s_logits.float().cpu(), dim=-1).numpy())
        tp.append(torch.softmax(t.float(), dim=-1).numpy())
    return (np.concatenate(ys), np.concatenate(sp), np.concatenate(tp))


def per_class_acc(y, prob, n_cls):
    pred = prob.argmax(-1)
    out = {}
    for c in range(n_cls):
        m = (y == c)
        out[c] = float((pred[m] == y[m]).mean()) if m.sum() else float("nan")
    return out


def fmt(x, w=8, p=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return f"{'nan':>{w}s}" if (isinstance(x, float) and math.isnan(x)) else f"{'inf':>{w}s}"
    return f"{x:>{w}.{p}f}"


def report(name, y, sp, tp, classes, bg_pairs):
    """bg_pairs entries are (sig, bg, label, score_fn, eps_sig_tuple).
       ATLAS uses GN2's D_b / D_c; JC uses p_sig - p_bg."""
    print(f"\n========== {name}  N={len(y):,} ==========")
    s_pred = sp.argmax(-1); t_pred = tp.argmax(-1)
    print(f"  overall acc:    student={float((s_pred==y).mean()):.4f}  "
          f"teacher={float((t_pred==y).mean()):.4f}  "
          f"student-tch agree={float((s_pred==t_pred).mean()):.4f}")
    print("  per-class acc (student | teacher):")
    pa_s = per_class_acc(y, sp, len(classes))
    pa_t = per_class_acc(y, tp, len(classes))
    # paired (same-jet) standard error of the student-minus-teacher difference:
    #   d_i = 1[stu correct] - 1[tch correct] in {-1,0,1}; SE = std(d)/sqrt(n_c).
    # Referee #5: this is the correct uncertainty for a comparison on the SAME
    # jets and is ~10x tighter than the unpaired quadrature (agreement ~0.99).
    pc_se = {}
    for c in range(len(classes)):
        m = (y == c)
        n_c = int(m.sum())
        if n_c > 1:
            d_i = (s_pred[m] == y[m]).astype(float) - (t_pred[m] == y[m]).astype(float)
            pc_se[c] = float(d_i.std(ddof=1) / math.sqrt(n_c))
        else:
            pc_se[c] = float("nan")
    d_ov = (s_pred == y).astype(float) - (t_pred == y).astype(float)
    overall_paired_se = float(d_ov.std(ddof=1) / math.sqrt(len(y))) if len(y) > 1 else float("nan")
    for c, name_c in enumerate(classes):
        print(f"    {name_c:>6s}: {pa_s[c]:.4f} | {pa_t[c]:.4f}  "
              f"(Δ={pa_s[c]-pa_t[c]:+.4f} ±{pc_se[c]:.4f} paired)")

    print(f"\n  1/eps_bg @ eps_sig (student / teacher  [Δ%]):")
    out_bg = {}
    for sig, bg, lab, score_fn, effs in bg_pairs:
        cells_s, cells_t = [], []
        for e in effs:
            rs, eps_s, ps = bg_rej_detail(y, sp, sig, bg, e, score_fn)
            rt, eps_t, pt = bg_rej_detail(y, tp, sig, bg, e, score_fn)
            cells_s.append((e, rs)); cells_t.append((e, rt))
            # paired joint pass rate over the SAME background jets (referee #5)
            if ps is not None and pt is not None and ps.size == pt.size:
                n_bg = int(ps.size)
                eps_st = float(np.logical_and(ps, pt).mean())
            else:
                n_bg, eps_st = 0, float("nan")
            key = f"{lab}@{e:.3f}".rstrip('0').rstrip('.')
            out_bg[key] = {"stu": rs, "tch": rt, "eps_sig": e,
                           "eps_stu": eps_s, "eps_tch": eps_t,
                           "eps_st": eps_st, "n_bg": n_bg}
        line = []
        for (e, rs), (_, rt) in zip(cells_s, cells_t):
            tag = f"@{e:.3f}".rstrip('0').rstrip('.')
            if math.isnan(rs) or math.isnan(rt):
                line.append(f"{tag} nan")
            else:
                rs_s = "inf" if math.isinf(rs) else f"{rs:.1f}"
                rt_s = "inf" if math.isinf(rt) else f"{rt:.1f}"
                if (not math.isinf(rt)) and rt > 0:
                    if math.isinf(rs):
                        line.append(f"{tag} {rs_s}/{rt_s} [inf%]")
                    else:
                        d = (rs - rt) / rt * 100
                        line.append(f"{tag} {rs_s}/{rt_s} [{d:+.1f}%]")
                else:
                    line.append(f"{tag} {rs_s}/{rt_s}")
        print(f"    {lab:>20s}  " + "  ".join(f"{c:>26s}" for c in line))

    return {
        "n": int(len(y)),
        "overall": {"stu": float((s_pred==y).mean()),
                    "tch": float((t_pred==y).mean()),
                    "agree": float((s_pred==t_pred).mean()),
                    "paired_se": overall_paired_se},
        "per_class": {classes[c]: {"stu": pa_s[c], "tch": pa_t[c],
                                   "n": int((y == c).sum()),
                                   "paired_se": pc_se[c]}
                      for c in range(len(classes))},
        "bg_rej": out_bg,
    }


def eval_json_path(ckpt_path, src, no_gate=False):
    """Raw-JSON path for a ckpt.  Gated vs gate-free outputs never collide.

    Name deliberately avoids the ``test`` prefix: this is a helper, and a
    ``test``-prefixed name imported into a test module makes pytest collect it
    as a test (then error on the un-fixtured ``ckpt_path`` param)."""
    tag = ".nogate" if no_gate else ""
    return Path(str(ckpt_path) + f".testeval.{src}{tag}.json")


def evaluate_ckpt(ckpt_path, atlas_test, jc_test, device, use_ema, no_gate=False):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m_cfg_d = dict(cfg["model"])
    # v2 detection: presence of RAI/CCB-only fields in config
    is_v2 = any(k in m_cfg_d for k in ("use_rai", "use_ccb", "gate_bias_init",
                                        "gate_per_class", "ccb_temperature",
                                        "use_residual"))
    if is_v2:
        if not _HAS_V2:
            raise RuntimeError("checkpoint is v2 but tiny_model_v2 not importable")
        m_cfg = JetFuseTinyV2Config(**m_cfg_d)
        model = JetFuseTinyV2Model(m_cfg).to(device).eval()
    else:
        m_cfg = JetFuseTinyConfig(**m_cfg_d)
        model = JetFuseTinyModel(m_cfg).to(device).eval()
    if use_ema and "ema" in ck and ck["ema"] is not None:
        sd = ck["ema"]; src = "ema"
    else:
        sd = ck["model"]; src = "raw"
    model.load_state_dict(sd)
    has_gate = bool(getattr(m_cfg, "use_rai", False))
    mode = "NO-GATE (g=0, independent head)" if no_gate else "gated"
    if no_gate and not has_gate:
        mode = "NO-GATE requested but model has no gate (no-op)"
    print(f"\n#### ckpt={ckpt_path}  weights={src}  params={sum(p.numel() for p in model.parameters())/1e3:.1f}k"
          f"  mode={mode} ####")

    out = {"ckpt": str(ckpt_path), "weights": src, "no_gate": bool(no_gate),
           "domains": {}}

    if atlas_test:
        ds_a = InMemoryTeacherEmbDataset(atlas_test, return_logits=True)
        y, sp, tp = infer(model, ds_a, "atlas", device, no_gate=no_gate)
        out["domains"]["atlas"] = report("ATLAS test", y, sp, tp,
                                         ATLAS_CLASSES, ATLAS_BG)
        del ds_a, y, sp, tp

    if jc_test:
        ds_j = InMemoryTeacherEmbDataset(jc_test, return_logits=True)
        y, sp, tp = infer(model, ds_j, "jc", device, no_gate=no_gate)
        out["domains"]["jc"] = report("JC test", y, sp, tp,
                                       JC_CLASSES, JC_BG)
        del ds_j, y, sp, tp

    # save — keep gated and gate-free outputs separate (referee #4)
    out_path = eval_json_path(ckpt_path, src, no_gate=no_gate)
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=2, default=str)
    print(f"  [saved] {out_path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--atlas-test", default="distill/cache/teacher_gn2_test.h5")
    ap.add_argument("--jc-test",    default="distill/cache/teacher_part_test.h5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-ema", action="store_true",
                    help="Use EMA shadow weights instead of raw model weights")
    ap.add_argument("--no-gate", action="store_true",
                    help="Force the reliability gate to 0 (g=0) so the report "
                         "shows the student's own head, independent of the "
                         "teacher-trust gate (referee #4). Output gets a "
                         "'.nogate' suffix so the gated result is preserved.")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    for c in args.ckpts:
        evaluate_ckpt(c, args.atlas_test, args.jc_test, device, args.use_ema,
                      no_gate=args.no_gate)


if __name__ == "__main__":
    main()
