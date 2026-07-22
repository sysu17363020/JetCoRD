"""In-RAM, batch-indexed dataset for JetFuse-Tiny.

Why this exists
---------------
The original `tiny_dataset.py` does one h5 random-element read per sample.
Profiling on aigpu001 (Lustre /aifs) showed:
  - per step time ≈ 874 ms  (4096 batch_size, train loop)
  - GPU util ≈ 0 %         (615 MB / 46 GB; 76 W / 300 W)
  - theoretical L40 compute for our 77k model: < 5 ms / step
  - so we are I/O bound by ~175x — every step is 12,288 single-element
    h5 random reads against a network filesystem.

JetFuse-Tiny only ever touches three fields:
    teacher_jet:    (N, 128)   float32
    teacher_logits: (N, C)     float32
    label:          (N,)       int64
which add up to ~14 GB for ATLAS+JC train+val combined. That fits
comfortably in the 48 GB SLURM allocation we use, so we can just hold
them all in RAM as contiguous torch tensors.

This module:
  - reads the 3 needed columns from h5 once at __init__ time
  - exposes a __getitems__ (PyTorch 2.0+) so the DataLoader fetches an
    entire batch with a single fancy-index op (no per-sample Python)
  - keeps the same dict API as the slow dataset so the trainer doesn't
    care which one it has

Drop-in usage in tiny_train.py::make_loader:
    if cfg["train"].get("in_memory", True):
        ds, dl = make_fast_loader(...)
    else:
        ds, dl = make_loader(...)   # old, h5-backed
"""
from __future__ import annotations
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# --------------------------------------------------------------------------- #
class InMemoryTeacherEmbDataset(Dataset):
    """Loads (teacher_jet, teacher_logits, label) entirely into RAM as
    contiguous torch tensors. Supports per-sample and per-batch indexing.

    Args:
        h5_path:        path to a teacher_<model>_<split>.h5 file
        return_logits:  whether to include teacher logits in returned items
                        (always True in normal training; smoke can skip)
        chunk:          chunk size in rows for the initial h5 -> numpy copy
                        (h5 reads in large contiguous chunks are fast even
                        on Lustre; ~256k rows = ~128 MB seems optimal)
    """

    def __init__(self, h5_path: str, return_logits: bool = True,
                 chunk: int = 262_144, verbose: bool = True):
        self.path = Path(h5_path)
        self.return_logits = return_logits

        t0 = time.time()
        with h5py.File(self.path, "r") as f:
            N            = f["label"].shape[0]
            D_t          = f["teacher_jet"].shape[1]
            C            = f["teacher_logits"].shape[1]

            # Allocate first (single contiguous block per field)
            jet_np    = np.empty((N, D_t), dtype=np.float32)
            logits_np = np.empty((N, C),   dtype=np.float32) if return_logits else None
            label_np  = np.empty((N,),     dtype=np.int64)

            # Chunked sequential read = huge speedup over random per-row read
            for start in range(0, N, chunk):
                end = min(N, start + chunk)
                jet_np[start:end]    = f["teacher_jet"][start:end]
                label_np[start:end]  = f["label"][start:end]
                if return_logits:
                    logits_np[start:end] = f["teacher_logits"][start:end]

        # Wrap as torch tensors so __getitem(s)__ just does fancy indexing.
        # from_numpy shares memory — no extra copy.
        self.teacher_jet    = torch.from_numpy(jet_np)
        self.label          = torch.from_numpy(label_np)
        self.teacher_logits = torch.from_numpy(logits_np) if logits_np is not None else None

        self.n   = N
        self.D_t = D_t
        self.C   = C

        if verbose:
            mb = (jet_np.nbytes
                  + label_np.nbytes
                  + (logits_np.nbytes if logits_np is not None else 0)) / (1024 ** 2)
            dt = time.time() - t0
            print(f"  [InMemoryTeacherEmb] {self.path.name}: "
                  f"N={N:,}  D_t={D_t}  C={C}  "
                  f"RAM={mb:,.0f} MB  load={dt:.1f}s  "
                  f"({mb / dt:.0f} MB/s)", flush=True)

    def __len__(self):
        return self.n

    # ---- single-sample path (used by smoke / single-worker default) ----
    def __getitem__(self, idx):
        out = {
            "e_t": self.teacher_jet[idx],
            "y":   self.label[idx],
        }
        if self.teacher_logits is not None:
            out["t_logits"] = self.teacher_logits[idx]
        return out

    # ---- PyTorch 2.0+ batch path: DataLoader calls this when present, ----
    # skipping Python-level per-sample loops & the default collate.
    def __getitems__(self, indices):
        idx = torch.as_tensor(indices, dtype=torch.long)
        out = {
            "e_t": self.teacher_jet.index_select(0, idx),
            "y":   self.label.index_select(0, idx),
        }
        if self.teacher_logits is not None:
            out["t_logits"] = self.teacher_logits.index_select(0, idx)
        return out


def collate_passthrough(batch):
    """When __getitems__ returns a single pre-batched dict, the default
    collate would re-wrap it in a list. Use this instead."""
    if isinstance(batch, dict):
        return batch
    # Fallback: treat as list of dicts (single-sample __getitem__ path)
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in batch[0]}


# --------------------------------------------------------------------------- #
def make_fast_loader(h5_path, batch_size, num_workers, shuffle,
                     return_logits=True, verbose=True):
    """Build (dataset, dataloader) using the in-RAM fast dataset.

    NB: num_workers is *intentionally* set to 0 by default for this path.
    When the data lives in RAM as a torch tensor, fancy-indexing is
    bottlenecked by memory bandwidth (~10 GB/s), not CPU; spawning
    workers would just duplicate the tensor in fork()ed processes and
    cost more than it saves.
    """
    ds = InMemoryTeacherEmbDataset(h5_path, return_logits=return_logits, verbose=verbose)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,                  # see docstring
        collate_fn=collate_passthrough,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=False,
    )
    return ds, dl


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="Only smoke-test on val sets (much faster).")
    args = ap.parse_args()

    print("== InMemoryTeacherEmbDataset smoke ==")
    paths = ([
        ("distill/cache/teacher_gn2_val.h5",  "GN2/ATLAS  val"),
        ("distill/cache/teacher_part_val.h5", "ParT/JC    val"),
    ] if args.quick else [
        ("distill/cache/teacher_gn2_train.h5",  "GN2/ATLAS  train"),
        ("distill/cache/teacher_gn2_val.h5",    "GN2/ATLAS  val"),
        ("distill/cache/teacher_part_train.h5", "ParT/JC    train"),
        ("distill/cache/teacher_part_val.h5",   "ParT/JC    val"),
    ])

    for p, name in paths:
        print(f"\n[{name}]")
        ds, dl = make_fast_loader(p, batch_size=4096, num_workers=0, shuffle=True)
        # bench: time 50 batches
        it = iter(dl)
        first = next(it)
        for k, v in first.items():
            print(f"    first batch  {k:>9s}: {tuple(v.shape)} {v.dtype}")
        t0 = time.time()
        n_batches = 0
        n_samples = 0
        for batch in it:
            n_batches += 1
            n_samples += batch["e_t"].shape[0]
            if n_batches >= 50:
                break
        dt = time.time() - t0
        print(f"    {n_batches} batches × {batch['e_t'].shape[0]} = "
              f"{n_samples:,} samples  in {dt:.2f}s  "
              f"= {n_samples / dt:,.0f} samples/s  "
              f"({dt / n_batches * 1000:.1f} ms/batch)")
    print("\nSMOKE OK")
