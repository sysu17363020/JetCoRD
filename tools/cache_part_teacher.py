"""Cache ParT (weaver) teacher outputs on JetClass.

Uses weaver's own SimpleIterDataset + DataConfig to apply identical
preprocessing as during ParT training. We do plain PyTorch inference and
hook the final FC's pre-input to capture the CLS embedding (128-d).

Output schema (matches student/dataset.py expectations):
    inputs         (N, 128, 17)  float32   -- pf_features transposed to (K, F)
    mask           (N, 128)      uint8     -- 1 = real particle
    label          (N,)          int64     -- class index 0..9
    teacher_logits (N, 10)       float32
    teacher_jet    (N, 128)      float32

Usage:
    python distill/cache/cache_part_teacher.py \
        --ckpt   ParT/models/ParT_full.pt \
        --data-config ParT/data/JetClass/JetClass_full.yaml \
        --files  '/aifs/.../JetClass/Pythia/val_5M/*.root' \
        --out    distill/cache/teacher_part_val.h5 \
        --max-jets 2000000
"""
from __future__ import annotations
import argparse
import glob
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm


def _load_part_model(data_config_path, ckpt_path, device):
    from weaver.utils.data.config import DataConfig
    net_path = Path(__file__).resolve().parents[2] / "ParT" / "networks" / "example_ParticleTransformer.py"
    spec = importlib.util.spec_from_file_location("part_net", net_path)
    part_net = importlib.util.module_from_spec(spec); spec.loader.exec_module(part_net)

    data_cfg = DataConfig.load(data_config_path)
    # for_inference=False so model returns raw logits (not softmax)
    model, model_info = part_net.get_model(data_cfg, for_inference=False)
    state = torch.load(ckpt_path, map_location="cpu")
    sd = state if isinstance(state, dict) and "state_dict" not in state else state.get("state_dict", state)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:    print(f"[warn] missing: {len(missing)}")
    if unexpected: print(f"[warn] unexpected: {len(unexpected)}")
    model.eval().to(device)
    return model, data_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-config", required=True)
    ap.add_argument("--files", nargs="+", required=True,
                    help="ROOT-file globs (any number of globs concatenated)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-jets", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[cache_part] device={device}")
    # NOTE: we route each ROOT file through its own file_dict key (one key per
    # file) so we can control the read order at file granularity. weaver's
    # multi-worker split divides files within each key, which fails if any key
    # has fewer files than there are workers. So we force num_workers <= 1.
    if args.num_workers > 1:
        print(f"[cache_part] forcing num_workers 1 (was {args.num_workers}) "
              f"because per-file file_dict keys are incompatible with multi-worker split")
        args.num_workers = 1
    model, data_cfg = _load_part_model(args.data_config, args.ckpt, device)

    # ------------------------------------------------------------------
    # Build a channel-interleaved file list so that when weaver reads files
    # sequentially (the default for `for_training=False`) the cache contains
    # roughly equal portions of all classes even with --max-jets capping.
    # weaver internally does:   worker_filelist = sum(file_dict.values(), [])
    # i.e. flattens the dict by key, so we control the read order by passing
    # one channel-prefixed key per file AND ordering those keys in a
    # round-robin pattern across channels.
    # ------------------------------------------------------------------
    per_channel = {}
    for pat in args.files:
        for fp in sorted(glob.glob(pat)):
            ch = Path(fp).stem.split("_")[0]   # HToBB_001 -> HToBB
            per_channel.setdefault(ch, []).append(fp)
    assert per_channel, f"no files matched: {args.files}"
    channels = sorted(per_channel.keys())
    max_per = max(len(v) for v in per_channel.values())
    interleaved = []
    for i in range(max_per):
        for ch in channels:
            if i < len(per_channel[ch]):
                interleaved.append(per_channel[ch][i])
    # Each file gets its OWN key so the sum-flatten preserves our order.
    file_dict = {f"f{i:05d}": [fp] for i, fp in enumerate(interleaved)}
    total_files = len(interleaved)
    print(f"[cache_part] {total_files} input files across {len(channels)} channels:")
    for ch in channels:
        print(f"  {ch:>12s}: {len(per_channel[ch])} files")
    print(f"[cache_part] read order (first 12): {[Path(f).name for f in interleaved[:12]]}")

    from weaver.utils.dataset import SimpleIterDataset
    from torch.utils.data import DataLoader

    ds = SimpleIterDataset(
        file_dict,
        args.data_config,
        for_training=False,
        load_range_and_fraction=((0, 1), 1.0),
        fetch_by_files=True,        # read one ROOT file at a time -> stable
        fetch_step=1,
        infinity_mode=False,
        in_memory=False,
        async_load=False,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                    drop_last=False, pin_memory=True)

    # capture CLS embedding (input to .mod.fc)
    holder = {}
    def pre_fc(_m, inp):
        holder["emb"] = inp[0].detach()
    hook = model.mod.fc.register_forward_pre_hook(pre_fc)

    label_names = list(data_cfg.label_value)   # one-hot dims
    C = len(label_names)
    K = data_cfg.input_shapes["pf_features"][-1]
    F_dim = data_cfg.input_shapes["pf_features"][1]
    print(f"[cache_part] C={C}  K={K}  F={F_dim}")

    # We may not know the total ahead -- create growable datasets.
    out = h5py.File(args.out, "w")
    out.create_dataset("inputs", (0, K, F_dim), maxshape=(None, K, F_dim),
                       dtype="float32", chunks=(256, K, F_dim))
    out.create_dataset("mask",   (0, K),       maxshape=(None, K),
                       dtype="uint8",   chunks=(2048, K))
    out.create_dataset("label",  (0,),         maxshape=(None,),
                       dtype="int64",   chunks=(8192,))
    out.create_dataset("teacher_logits", (0, C), maxshape=(None, C),
                       dtype="float32", chunks=(2048, C))
    # we'll create teacher_jet after probing D_t
    teacher_jet_ds = None

    written = 0
    total_to_get = args.max_jets if args.max_jets > 0 else None
    pbar = tqdm(total=total_to_get, desc="cache_part")

    try:
        for batch_X, batch_y, _ in dl:
            pf_points  = batch_X["pf_points"].to(device, non_blocking=True)
            pf_feats   = batch_X["pf_features"].to(device, non_blocking=True)
            pf_vec     = batch_X["pf_vectors"].to(device, non_blocking=True)
            pf_mask    = batch_X["pf_mask"].to(device, non_blocking=True)
            with torch.no_grad():
                logits = model(pf_points, pf_feats, pf_vec, pf_mask)
            emb = holder["emb"]                  # (B, D_t)
            B = logits.shape[0]

            # (B, F, K) -> (B, K, F)
            x_np = pf_feats.detach().cpu().numpy().transpose(0, 2, 1)
            # pf_mask is (B, 1, K) -> (B, K)
            m_np = pf_mask.detach().cpu().numpy().reshape(B, -1).astype(np.uint8)
            # In weaver, batch_y["_label_"] is a 1-D LongTensor of class indices.
            if "_label_" in batch_y:
                y_arr = batch_y["_label_"].numpy()
                if y_arr.ndim == 2:                                   # robustness
                    y_arr = np.argmax(y_arr, axis=-1)
                y_np = y_arr.astype(np.int64)
            else:
                stacks = [batch_y[k].numpy() for k in label_names]
                y_np = np.argmax(np.stack(stacks, axis=-1), axis=-1).astype(np.int64)
            log_np = logits.detach().cpu().float().numpy()
            emb_np = emb.detach().cpu().float().numpy()

            if teacher_jet_ds is None:
                D_t = emb_np.shape[-1]
                teacher_jet_ds = out.create_dataset(
                    "teacher_jet", (0, D_t), maxshape=(None, D_t),
                    dtype="float32", chunks=(2048, D_t))
                print(f"[probe] D_t = {D_t}")

            if total_to_get is not None:
                take = min(B, total_to_get - written)
            else:
                take = B
            if take <= 0:
                break

            # append
            for name, arr in [("inputs", x_np[:take]),
                              ("mask", m_np[:take]),
                              ("label", y_np[:take]),
                              ("teacher_logits", log_np[:take]),
                              ("teacher_jet", emb_np[:take])]:
                old = out[name].shape[0]
                out[name].resize(old + take, axis=0)
                out[name][old:old + take] = arr
            written += take
            pbar.update(take)
            if total_to_get is not None and written >= total_to_get:
                break
    finally:
        hook.remove()
        out.close()
        pbar.close()
    print(f"[done] wrote {args.out}  N={written}")

    # ---- post-write sanity check: class distribution + teacher accuracy ----
    import h5py as _h5
    with _h5.File(args.out, "r") as h:
        y = h["label"][:]
        log = h["teacher_logits"][:]
    pred = log.argmax(axis=-1)
    acc = (pred == y).mean()
    u, c = np.unique(y, return_counts=True)
    CLASSES = ["QCD","Hbb","Hcc","Hgg","H4q","Hqql","Zqq","Wqq","Tbqq","Tbl"]
    print(f"[sanity] N={len(y)}  teacher top-1 acc = {acc*100:.3f}%")
    print(f"[sanity] class distribution:")
    for ui, ci in zip(u, c):
        nm = CLASSES[ui] if 0 <= ui < len(CLASSES) else f"?{ui}"
        ma = (pred[y==ui] == ui).mean() if ci > 0 else 0
        print(f"  class {ui:2d} ({nm:>5s}): {ci:>8d} ({ci/len(y)*100:5.2f}%)  per-class acc={ma*100:6.3f}%")


if __name__ == "__main__":
    main()
