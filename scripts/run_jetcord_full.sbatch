#!/bin/bash
#SBATCH --job-name=jetcord
#SBATCH --partition=gpu
#SBATCH --qos=gpunormal
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=1-1
#SBATCH --output=scripts/slurm/logs/jetcord_s%a_%j.out
#SBATCH --error=scripts/slurm/logs/jetcord_s%a_%j.err

# JetCoRD — PCG + RCD² + WTTM + DKD + LogitStd + ScaleKD + HND-v2 — 5 seeds.
set -euo pipefail
cd /aifs/user/home/gaoliulong/mywork/Studentmodel
set +u
source /cvmfs/slurm.ihep.ac.cn/alma9/anaconda3/etc/profile.d/conda.sh
conda activate GN2
set -u

SEED=${SLURM_ARRAY_TASK_ID}
CONFIG=distill/jetfuse/algo_ablation/JetCoRD_full.yaml
OUT=distill/runs/jetcord_full/jetcord_s${SEED}

echo "==== $(date) ====" ; echo "[node] $(hostname)"
echo "[seed] ${SEED}  [config] ${CONFIG}  [out] ${OUT}"
mkdir -p "$(dirname ${OUT})"

python -m distill.jetfuse.tiny_train_v2 --config "${CONFIG}" --seed "${SEED}" --out-dir "${OUT}" --device cuda

python tools/eval_tiny_test.py "${OUT}/best.pt" \
    --atlas-test distill/cache/teacher_gn2_test.h5 \
    --jc-test    /aifs/user/data/gaoliulong/datasets/jetfuse/teacher_part_test_full.h5

echo "==== done $(date) ===="
