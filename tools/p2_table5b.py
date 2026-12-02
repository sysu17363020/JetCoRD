#!/usr/bin/env python3
"""Table 5b 的数字唯一来源：PCG 十 seed 逐类变化 vs 十参数逐类偏移基线。

输入（都是已落盘的 eval JSON，不重跑模型）：
  · student: distill/runs/v2_algo/PCG_s{1..10}/best.pt.testeval.raw.json
    —— 部署口径（含 RAI 门；不是 .nogate），与 build_p2_tables.py 一致；
  · offset : distill/runs/p2_teacher_offset_baseline.json
    —— 在 val 上拟合十参数逐类偏移、在 test 上评估的结果。

输出 distill/runs/p2_table5b.json：
  student_delta_pp / se / z、offset_delta_pp、residual_pp、r、mean/max |residual|、同号数。

用法：python mypaper/tools/p2_table5b.py [--out PATH]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]          # Studentmodel/
RUNS = REPO / "distill" / "runs"
STUDENT_GLOB = str(RUNS / "v2_algo" / "PCG_s*" / "best.pt.testeval.raw.json")
OFFSET_JSON = RUNS / "p2_teacher_offset_baseline.json"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-glob", default=STUDENT_GLOB)
    ap.add_argument("--offset-json", default=str(OFFSET_JSON))
    ap.add_argument("--out", default=str(RUNS / "p2_table5b.json"))
    a = ap.parse_args()

    paths = sorted(Path(p) for p in glob.glob(a.student_glob))
    if len(paths) != 10:
        raise SystemExit(f"[FATAL] 期望 10 个 PCG seed，实际 {len(paths)}: {paths}")

    deltas, classes = [], None
    for p in paths:
        d = json.loads(p.read_text())["domains"]["jc"]["per_class"]
        classes = list(d.keys())
        deltas.append([d[c]["stu"] - d[c]["tch"] for c in classes])
    V = np.asarray(deltas, np.float64) * 100.0          # pp
    mean = V.mean(axis=0)
    se = V.std(axis=0, ddof=1) / np.sqrt(len(V))

    off = json.loads(Path(a.offset_json).read_text())["per_class_delta"]
    offset = np.asarray([off[c] for c in classes], np.float64) * 100.0
    resid = mean - offset

    out = {
        "classes": classes,
        "n_seeds": len(paths),
        "student_runs": [{"path": str(p.relative_to(REPO)), "sha256_16": _sha(p)}
                         for p in paths],
        "offset_source": str(Path(a.offset_json).relative_to(REPO)),
        "offset_source_sha256_16": _sha(Path(a.offset_json)),
        "student_delta_pp": {c: float(x) for c, x in zip(classes, mean)},
        "student_se_pp": {c: float(x) for c, x in zip(classes, se)},
        "student_z": {c: float(x) for c, x in zip(classes, mean / np.where(se > 0, se, 1.0))},
        "offset_delta_pp": {c: float(x) for c, x in zip(classes, offset)},
        "residual_pp": {c: float(x) for c, x in zip(classes, resid)},
        "pearson_r": float(np.corrcoef(mean, offset)[0, 1]),
        "mean_abs_residual_pp": float(np.abs(resid).mean()),
        "max_abs_residual_pp": float(np.abs(resid).max()),
        "same_sign": int((np.sign(mean) == np.sign(offset)).sum()),
        "n_classes": len(classes),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in
                      ("pearson_r", "mean_abs_residual_pp", "max_abs_residual_pp",
                       "same_sign", "n_classes")}, indent=1))
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
