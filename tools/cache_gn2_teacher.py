"""Cache GN2 (Salt) teacher outputs to an h5 file ready for the student.

Approach: bypass salt's CLI entirely. We
  1. read the Salt run's config.yaml,
  2. recursively instantiate the {class_path, init_args} tree into real Python
     objects (converting any list-valued `weight` / `pos_weight` losses into
     tensors first, which is what jsonargparse silently fails on),
  3. wrap the resulting SaltModel in a ModelWrapper,
  4. load the checkpoint state_dict (strict),
  5. drive a SaltDataModule in test-mode to get exactly the same
     normalised/padded batches the model was trained on,
  6. dump per-jet outputs in the schema the student trainer expects.

Output schema:
    inputs         (N, K, F)   float32  -- *normalised* track features as seen
                                           by the encoder (i.e. after InputNorm)
    mask           (N, K)      uint8    -- 1 = real constituent, 0 = pad
    label          (N,)        int64    -- flavour_label (0,1,2 per class_dict)
    teacher_logits (N, C)      float32  -- jets_classification logits
    teacher_jet    (N, D_t)    float32  -- pooled jet embedding (global_rep)

Usage:
    python distill/cache/cache_gn2_teacher.py \
        --config GN2/logs/<run>/config.yaml \
        --ckpt   GN2/logs/<run>/ckpts/<best>.ckpt \
        --src    GN2/datasets/pp_output_train.h5 \
        --out    distill/cache/teacher_gn2_train.h5 \
        --batch-size 1024
"""
from __future__ import annotations
import argparse
import importlib
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from tqdm import tqdm


_LOSS_CPS = {"torch.nn.CrossEntropyLoss", "torch.nn.BCEWithLogitsLoss"}


def _resolve(path: str):
    mod, cls = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls)


def _build(node):
    """Recursive bottom-up instantiation of {class_path, init_args} dicts."""
    if isinstance(node, dict):
        if "class_path" in node:
            cls = _resolve(node["class_path"])
            ia  = node.get("init_args", {}) or {}
            if node["class_path"] in _LOSS_CPS:
                for k in ("weight", "pos_weight"):
                    if isinstance(ia.get(k), list):
                        ia[k] = torch.tensor(ia[k], dtype=torch.float32)
            return cls(**{k: _build(v) for k, v in ia.items()})
        return {k: _build(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_build(v) for v in node]
    return node


class _DummyTrainer:
    is_global_zero = True
    world_size = 1
    global_rank = 0


def build_wrapper(cfg_path: str, ckpt_path: str, device: torch.device):
    from salt.modelwrapper import ModelWrapper
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    salt_model = _build(cfg["model"]["model"])
    wrapper = ModelWrapper(
        model         = salt_model,
        lrs_config    = cfg["model"]["lrs_config"],
        global_object = cfg["data"]["global_object"],
        norm_config   = cfg["model"]["norm_config"],
        name          = cfg.get("name", "GN2"),
        mup_config    = cfg["model"].get("mup_config"),
        loss_mode     = cfg["model"].get("loss_mode", "wsum"),
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing, unexpected = wrapper.load_state_dict(ck["state_dict"], strict=False)
    if missing:    print(f"[warn] {len(missing)} missing keys, e.g. {missing[:3]}")
    if unexpected: print(f"[warn] {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
    wrapper.eval().to(device)
    return wrapper, cfg


def build_loader(cfg: dict, src_h5: str, batch_size: int, num_workers: int = 0):
    from salt.data.datamodules import SaltDataModule
    dm_kwargs = dict(cfg["data"])
    dm_kwargs.update(
        batch_size = batch_size,
        num_workers = num_workers,
        # We only use the test dataloader; bypass train/val
        num_train = 1,  num_val = 1,
        num_test = -1,  # use full file
        test_file = src_h5,
        test_vds_path = None,
        persistent_workers = False,
    )
    dm = SaltDataModule(**dm_kwargs)
    dm.trainer = _DummyTrainer()
    dm.setup("test")
    return dm.test_dataloader(), len(dm.test_dset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt",   required=True)
    ap.add_argument("--src",    required=True)
    ap.add_argument("--out",    required=True)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[cache_gn2] device={device}")

    wrapper, cfg = build_wrapper(args.config, args.ckpt, device)
    loader, N = build_loader(cfg, args.src, args.batch_size, args.num_workers)
    print(f"[cache_gn2] N={N}  src={args.src}")

    # Probe shapes by running one batch
    it = iter(loader)
    inputs, masks, labels = next(it)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    masks  = {k: v.to(device) for k, v in masks.items()}
    with torch.no_grad():
        preds, _ = wrapper(inputs, masks, {k:{kk:vv.to(device) for kk,vv in d.items()}
                                            for k,d in labels.items()})

    K  = inputs["tracks"].shape[1]
    F_ = inputs["tracks"].shape[2]
    C  = preds["jets"]["jets_classification"].shape[1]
    D_t = preds["global_rep"].shape[1]
    print(f"[probe] K={K}  F={F_}  C={C}  D_t={D_t}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out = h5py.File(args.out, "w")
    out.create_dataset("inputs",          shape=(N, K, F_), dtype="float32",
                       chunks=(min(N,1024), K, F_), compression="lzf")
    out.create_dataset("mask",            shape=(N, K),     dtype="uint8",
                       chunks=(min(N,4096), K))
    out.create_dataset("label",           shape=(N,),       dtype="int64")
    out.create_dataset("teacher_logits",  shape=(N, C),     dtype="float32")
    out.create_dataset("teacher_jet",     shape=(N, D_t),   dtype="float32")

    # Find the label key for jet classification (one of `labels["jets"]`)
    label_key = None
    for k in labels["jets"]:
        if k in ("flavour_label", "label", "jets_classification"):
            label_key = k; break
    if label_key is None:
        label_key = list(labels["jets"].keys())[0]
    print(f"[label] using labels['jets']['{label_key}']")

    # write the first batch we already have, then continue
    write_at = 0
    def _write(inputs, masks, labels, preds):
        nonlocal write_at
        B = inputs["tracks"].shape[0]
        sl = slice(write_at, write_at + B)
        out["inputs"][sl]         = inputs["tracks"].cpu().numpy().astype(np.float32)
        # salt mask convention: True = padded -> invert to "1=valid"
        valid = (~masks["tracks"]).cpu().numpy().astype(np.uint8)
        out["mask"][sl]           = valid
        out["label"][sl]          = labels["jets"][label_key].cpu().numpy().astype(np.int64)
        out["teacher_logits"][sl] = preds["jets"]["jets_classification"].float().cpu().numpy()
        out["teacher_jet"][sl]    = preds["global_rep"].float().cpu().numpy()
        write_at += B

    _write(inputs, masks, labels, preds)
    pbar = tqdm(total=N, desc="cache_gn2", initial=write_at)
    pbar.update(0)
    for inputs, masks, labels in it:
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        masks  = {k: v.to(device, non_blocking=True) for k, v in masks.items()}
        labels_d = {k: {kk: vv.to(device, non_blocking=True) for kk, vv in d.items()}
                    for k, d in labels.items()}
        with torch.no_grad():
            preds, _ = wrapper(inputs, masks, labels_d)
        _write(inputs, masks, labels, preds)
        pbar.update(inputs["tracks"].shape[0])
    pbar.close()
    out.close()
    print(f"[done] wrote {args.out}  N={write_at}")


if __name__ == "__main__":
    main()
