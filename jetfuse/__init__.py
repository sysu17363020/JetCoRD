"""JetFuse — heterogeneous teacher embedding stacking (new main line).

Pipeline:
  GN2 jet_emb (128)  ──┐
                       ├──→  align/project  ──→  fuse  ──→  classify
  ParT jet_emb (128) ──┘

The "alignment + fusion" block is the locus of paper novelty (Sec 3.2-3.3).
Day-1 build = naive 2 × Linear baseline + concat + MLP. Replaces A1 of the
old main line entirely (no raw constituent input needed).
"""
