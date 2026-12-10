#!/usr/bin/env bash
# Grounded SAM 2 최소 검증: KITTI-MOTS val 전체, 학습 없음, 인과성 검사 포함. 환경은 jobs/env_gsam2.sh.
set -eu
[ -s "$MOT_ROOT/state/gsam2_ckpt" ] || { echo "env not ready (G1_env_gsam2)"; exit 75; }
CONDA_BIN=${CONDA_EXE:-$(dirname "$(dirname "$(dirname "$(dirname "$(command -v python)")")")")/bin/conda}   # .../miniconda3/bin/conda
RH=$(getent passwd "$(id -un)" | cut -d: -f6)                     # conda reads its settings (channel ToS) from the real home
conda_(){ HOME=$RH "$CONDA_BIN" "$@"; }
P=$(conda_ env list | awk '$1=="mot_gsam2"{print $NF}')/bin/python
"$P" tools/mot/run_grounded_sam2.py --repo "$MOT_ROOT/code/ref/Grounded-SAM-2" --sam2-ckpt "$(cat "$MOT_ROOT/state/gsam2_ckpt")" --causal "$@"
