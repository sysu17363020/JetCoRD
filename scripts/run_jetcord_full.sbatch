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

# JetCoRD — PCG + WTTM + DKD + HND, headline config; the paper's headline row is
# the single run `jetcord_s1` (--array=1-1).  (The earlier "5 seeds" comment was
# stale — no 5-seed headline sweep was ever run; the algorithm table's seed counts
# live in the V2_ALG_* / V2_PCG runs under distill/runs/v2_algo/.)
#
# CONFIG is the main-repo copy of the headline config, rebuilt 2026-10-05 to match
# the authoritative run config `distill/runs/jetcord_full/jetcord_s1/config.yaml`
# byte-for-byte in content (see PAPER2_REVISION_ARCHIVE.md §9).  The equivalent
# submit-package copy is configs/main_pcg_acord.yaml (identical content).
#
# The two jc-test paths below are the SAME file: distill/cache/teacher_part_test.h5
# is a symlink to /aifs/.../jetfuse/teacher_part_test_full.h5 (187 GB, 20M jets),
# so the paper's JC numbers are reproducible from this script.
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
