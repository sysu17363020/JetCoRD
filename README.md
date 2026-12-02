# JetCoRD: Reliability-Gated Correction of Jet Taggers over Two Frozen Teachers

Official code release for the paper.

## Overview

JetCoRD distills two large teacher models (GN2 for ATLAS b/c-tagging, ParT for JetClass 10-class tagging) into a single tiny student (~82k parameters) that serves both domains simultaneously. The student sees only the teacher's frozen 128-d jet embedding + logits — not the raw constituent data — making it ~45× smaller than the combined teachers (~3.69M = 1.55M GN2 + 2.14M ParT → 82k trainable params).

### Key architectural innovations

- **A-CoRD (Adaptive CoRD)**: Sample-wise reliability weighting. A lightweight prototype module estimates teacher correctness per sample, up-weighting reliable samples.
- **RAI (Reliability-Aware Inference fusion)**: At inference, a learned gate predicts teacher reliability per sample. Output = r×teacher + (1−r)×student.
- **PCG (Per-Class Gate)**: Class-conditional gate that learns per-class teacher trust patterns.
- **CCB (Class-Conditional Backbone)**: Soft class hint from teacher logits injected into the backbone.

## Installation

```bash
conda create -n jetcord python=3.10
conda activate jetcord
pip install torch numpy h5py pyyaml scipy scikit-learn tqdm
```

Requires a GPU with ≥8 GB VRAM for training (L40 recommended).

## Dataset Preparation

### 1. Generate teacher cache files

```bash
# GN2 teacher (ATLAS)
python tools/cache_gn2_teacher.py \
    --config GN2/logs/<run>/config.yaml \
    --ckpt   GN2/logs/<run>/ckpts/<best>.ckpt \
    --src    GN2/datasets/pp_output_train.h5 \
    --out    distill/cache/teacher_gn2_train.h5

# ParT teacher (JetClass)
python tools/cache_part_teacher.py \
    --config ParT/data/JetClass/JetClass_full.yaml \
    --ckpt   ParT/training/<run>/<best>.pt \
    --out    distill/cache/teacher_part_train.h5
```

Repeat for val/test splits.

### 2. Update cache paths in config

Edit `configs/main_pcg_acord.yaml` to point to your cache files.

## Training

```bash
python -m jetfuse.tiny_train_v2 \
    --config configs/main_pcg_acord.yaml \
    --seed 1 --out-dir runs/run01 --device cuda
```

Or via SLURM:
```bash
sbatch scripts/run_jetcord_full.sbatch
```

Key training features:
- Mixed-precision (AMP) enabled by default
- EMA with decay=0.999 tracked separately
- Combined metric: ACC + 0.02×log(1+r_stu)/log(1+r_tch) over 5 headline WPs

## Evaluation

```bash
python tools/eval_tiny_test.py runs/run01/best.pt \
    --atlas-test distill/cache/teacher_gn2_test.h5 \
    --jc-test    distill/cache/teacher_part_test.h5
```

## Referee control: per-class offset baseline

The second revision adds a ten-parameter per-class offset to the teacher logits,
fitted on the validation split (labels used only there) and evaluated on the test
split. By construction it leaves every one-vs-one working point exactly unchanged.

```bash
python tools/p2_teacher_offset_baseline.py \
    --val-cache  distill/cache/teacher_part_val.h5 \
    --test-cache distill/cache/teacher_part_test.h5 \
    --out        results/p2_teacher_offset_fit.json
python tools/p2_table5b.py      # ten-seed student deltas vs the offset
```

Result (JetClass, 5M test jets): all 19 one-vs-one working points are unchanged;
the offset reproduces the student's per-class pattern with r = 0.82, a mean
absolute residual of 0.22 pp (max 0.39 pp), and the same sign on 7 of 10 classes.
`results/p2_table5b.json` is the single numeric source for Table 5b.

## Configs

| Config | Description |
|---|---|
| `main_pcg_acord.yaml` | **Headline**: PCG + A-CoRD (all components on) |
| `V2_ALG_ACoRD.yaml` | A-CoRD vs CoRD vs KD ablation (loss only) |
| `V2_AB_RAIonly.yaml` | RAI-only ablation (no CCB, no PCG) |
| `V2_AB_CCBonly.yaml` | CCB-only ablation |
| `V2_AB_base.yaml` | Base v2 minus both RAI and CCB |

## Model checkpoints

Trained student checkpoints (the JetCoRD deliverables, ~82k trainable parameters each) are hosted on the [Releases page](https://github.com/sysu17363020/JetCoRD/releases/latest):

- `jetcord_pcg_headline.pt` — headline PCG student, matching `configs/main_pcg_acord.yaml` (the model behind Tables 1–2).
- `jetcord_ablation_seeds.zip` — the KD / CoRD / A-CoRD / PCG arms, 10 seeds each (the runs behind Table 4).

Load a checkpoint with the model class in `jetfuse/tiny_model.py`; each file stores the model `state_dict` and the config it was trained with.

The two teachers are **not** redistributed here: the ParT classifier is the public upstream model, and the GN2-type ATLAS flavour tagger is a locally-trained Salt model (see A.2 of the response letter for its exact provenance).

## Model Architecture

```
Teacher_embed (128-d) ──→ Proj(64-d) ──→ [Domain Token] ──→ [CCB: soft class hint]
                                                            │
                                                            ▼
                                              ResMLP × 2 (shared backbone)
                                                            │
                                              ┌─────────────┴──────────────┐
                                              ▼                             ▼
                                         ATLAS Head (3-class)        JC Head (10-class)
                                              │                             │
                                         ┌────┴────┐                 ┌────┴────┐
                                         ▼         ▼                 ▼         ▼
                                      student    gate              student    gate
                                      logits   (per-class)         logits   (per-class)
                                         │         │                 │         │
                                         └────┬────┘                 └────┬────┘
                                              ▼                             ▼
                                    final = r×t + (1−r)×s          final = r×t + (1−r)×s
```

## Citation

```bibtex
@article{jetcord2025,
  title={JetCoRD: Reliability-Gated Correction of Jet Taggers over Two Frozen Teachers},
  author={...},
  journal={...},
  year={2025}
}
```

## License

MIT
