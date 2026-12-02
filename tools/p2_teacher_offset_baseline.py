#!/usr/bin/env python3
"""JHEP 第二轮意见 #6 的决定性基线：教师 logits 的逐类（per-class）偏移。

referee 的判据：给教师 logits 加一个逐类常数 b，**一对一拒绝率逐位不变**（因为
score=z_i−z_j 只是整体平移），而**逐类准确率会移动**。若学生的逐类变化模式能被
一个 10 参数的偏移复现，则「按类重新分配精度」不构成方法贡献。

做法：
  · 在 **val**（有标签）上拟合 b（坐标上升，最大化准确率）；
  · 在 **test** 上评估 teacher 与 teacher+b 的逐类准确率、每个 Xxx-vs-QCD 的拒绝率；
  · 与学生的 testeval JSON 逐类差对比（可选）。

用法：
  python mypaper/tools/p2_teacher_offset_baseline.py \
      --val-cache distill/cache/teacher_part_val.h5 \
      --test-cache distill/cache/teacher_part_test.h5 \
      --student-json distill/runs/v2_algo/ACoRD_s1/best.pt.testeval.raw.nogate.json \
      --out distill/runs/p2_teacher_offset_baseline.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CLASSES = ["QCD", "Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Zqq", "Wqq", "Tbqq", "Tbl"]
EFFS = (0.3, 0.5, 0.7)


def _load(h5path: str, key: str, n_max: int | None = None):
    import h5py
    with h5py.File(h5path, "r") as f:
        z = np.asarray(f[key][:n_max] if n_max else f[key][:], np.float32)
    return z


def fit_offsets(z: np.ndarray, y: np.ndarray, grid=np.arange(-2.0, 2.01, 0.1),
                passes: int = 2) -> np.ndarray:
    """坐标上升：逐类尝试偏移，最大化准确率（无正则；标签只在拟合集使用）。"""
    b = np.zeros(z.shape[1], np.float32)

    def acc(bb):
        return float((np.argmax(z + bb, 1) == y).mean())

    best = acc(b)
    for _ in range(passes):
        improved = False
        for k in range(len(b)):
            cur = b[k]
            for g in grid:
                b[k] = g
                a = acc(b)
                if a > best + 1e-6:
                    best = a
                    cur = g
                    improved = True
            b[k] = cur
        if not improved:
            break
    return b


def per_class_acc(z, y, b=None):
    zz = z if b is None else z + b
    pred = zz.argmax(1)
    return {CLASSES[k]: float((pred[y == k] == k).mean()) for k in range(len(CLASSES))}


def oo_rejections(z, y, b=None):
    """每个信号类 vs QCD：在 ε_s=0.3/0.5/0.7 下的 1/ε_b。"""
    zz = z if b is None else z + b
    q = zz[:, CLASSES.index("QCD")]
    out = {}
    for k, name in enumerate(CLASSES):
        if name == "QCD":
            continue
        s = zz[:, k] - q
        m_sig, m_bg = y == k, y == 0
        thr = {e: np.quantile(s[m_sig], 1 - e) for e in EFFS}
        out[name] = {f"R@{int(e*100)}": float(1.0 / max(np.mean(s[m_bg] >= thr[e]), 1e-12))
                     for e in EFFS}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--fit-rows", type=int, default=2_000_000)
    ap.add_argument("--test-rows", type=int, default=5_000_000)
    ap.add_argument("--student-json", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    zv = _load(a.val_cache, "teacher_logits", a.fit_rows)
    yv = _load(a.val_cache, "label", a.fit_rows).astype(np.int64)
    zt = _load(a.test_cache, "teacher_logits", a.test_rows)
    yt = _load(a.test_cache, "label", a.test_rows).astype(np.int64)

    b = fit_offsets(zv, yv)
    pc_t = per_class_acc(zt, yt)
    pc_o = per_class_acc(zt, yt, b)
    rej_t = oo_rejections(zt, yt)
    rej_o = oo_rejections(zt, yt, b)

    deltas = {k: pc_o[k] - pc_t[k] for k in CLASSES}
    rej_delta = {k: {e: rej_o[k][e] - rej_t[k][e] for e in rej_t[k]} for k in rej_t}
    max_rej_shift = max(abs(v) for k in rej_delta for v in rej_delta[k].values()) / \
        max(1.0, max(v for k in rej_t for v in rej_t[k].values()))

    out = {"n_val_fit": int(len(yv)), "n_test": int(len(yt)),
           "offsets": {c: float(x) for c, x in zip(CLASSES, b)},
           "acc_teacher": float((zt.argmax(1) == yt).mean()),
           "acc_offset": float(((zt + b).argmax(1) == yt).mean()),
           "per_class_teacher": pc_t, "per_class_offset": pc_o,
           "per_class_delta": deltas,
           "oo_teacher": rej_t, "oo_offset": rej_o,
           "oo_max_relative_shift": float(max_rej_shift)}

    if a.student_json:
        sd = json.loads(Path(a.student_json).read_text())["domains"]["jc"]["per_class"]
        stu = {k: float(sd[k]["stu"]) for k in CLASSES}
        tch = {k: float(sd[k]["tch"]) for k in CLASSES}
        ds = {k: stu[k] - tch[k] for k in CLASSES}
        out["student_json"] = a.student_json
        out["student_per_class_delta"] = ds
        out["delta_agreement"] = {
            "corr": float(np.corrcoef([ds[k] for k in CLASSES],
                                      [deltas[k] for k in CLASSES])[0, 1]),
            "max_abs_gap": float(max(abs(ds[k] - deltas[k]) for k in CLASSES)),
            "mean_abs_gap": float(np.mean([abs(ds[k] - deltas[k]) for k in CLASSES])),
        }

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("acc_teacher", "acc_offset", "per_class_delta",
                                          "oo_max_relative_shift")}, indent=1))
    if "delta_agreement" in out:
        print("delta_agreement:", json.dumps(out["delta_agreement"], indent=1))
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
