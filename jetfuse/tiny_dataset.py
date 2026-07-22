"""Single-teacher dataset for JetFuse-Tiny.

Compared to the old DuplicateTeacherWrapper (which tried to fake a dual
teacher by zero-padding the missing side), this dataset embraces the
single-teacher-per-domain reality:

  Each item returns just (e_t, y[, t_logits]).
  The domain identity is conveyed by the loader bucket (ATLAS vs JC),
  not by the sample itself.
"""
from __future__ import annotations
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class TeacherEmbOnlyDataset(Dataset):
    """Loads only teacher jet embeddings + label + (optional) teacher logits.

    The dataset is *domain-blind*; the trainer is the one who tells the
    model which head/domain-token to use. This keeps the dataset code
    simple and lets us mix/match caches freely.
    """

    def __init__(self, h5_path: str, return_logits: bool = True):
        self.path = Path(h5_path)
        self.return_logits = return_logits
        with h5py.File(self.path, "r") as f:
            self.n   = f["label"].shape[0]
            self.D_t = f["teacher_jet"].shape[1]
            self.C   = f["teacher_logits"].shape[1]
        self._f = None

    def _ensure_open(self):
        if self._f is None:
            self._f = h5py.File(self.path, "r", swmr=True)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        self._ensure_open()
        f = self._f
        item = {
            "e_t": torch.from_numpy(
                np.asarray(f["teacher_jet"][idx], dtype=np.float32)),
            "y":   torch.tensor(int(f["label"][idx]), dtype=torch.long),
        }
        if self.return_logits:
            item["t_logits"] = torch.from_numpy(
                np.asarray(f["teacher_logits"][idx], dtype=np.float32))
        return item


def collate(batch):
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in batch[0]}


if __name__ == "__main__":
    print("== TeacherEmbOnlyDataset smoke ==")
    for path, name in [
        ("distill/cache/teacher_gn2_train.h5",  "GN2/ATLAS"),
        ("distill/cache/teacher_part_train.h5", "ParT/JC"),
    ]:
        ds = TeacherEmbOnlyDataset(path, return_logits=True)
        s = ds[0]
        print(f"  [{name}] N={len(ds):,}  D_t={ds.D_t}  C={ds.C}")
        print(f"            sample keys={list(s.keys())} "
              f"shapes={ {k: tuple(v.shape) for k, v in s.items()} }")
