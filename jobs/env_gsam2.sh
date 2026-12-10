#!/usr/bin/env bash
# Grounded SAM 2 환경: conda 환경 mot_gsam2 + Grounded-SAM-2 (commit b7a9c29) + SAM 2.1 large / Grounding DINO tiny 가중치(Hugging Face).
# 다시 실행해도 안전 (된 단계는 건너뜀). 끝나면 $MOT_ROOT/state/gsam2_ckpt 에 SAM 2 가중치 경로를 남김.
set -eu
CONDA_BIN=${CONDA_EXE:-$(dirname "$(dirname "$(dirname "$(dirname "$(command -v python)")")")")/bin/conda}   # .../miniconda3/bin/conda
RH=$(getent passwd "$(id -un)" | cut -d: -f6)                     # conda reads its settings (channel ToS) from the real home
conda_(){ HOME=$RH "$CONDA_BIN" "$@"; }
E=mot_gsam2
G=$MOT_ROOT/code/ref/Grounded-SAM-2
conda_ env list | awk '{print $1}' | grep -qx $E || conda_ create -y -q -n $E python=3.10 \
  || conda_ create -y -q -n $E --override-channels -c conda-forge python=3.10
P=$(conda_ env list | awk -v e=$E '$1==e{print $NF}')/bin/python
conda_ env config vars set -n $E PYTHONNOUSERSITE=1 >/dev/null
[ -d "$G/.git" ] || git clone -q https://github.com/IDEA-Research/Grounded-SAM-2.git "$G"
git -C "$G" checkout -q b7a9c29f196e
"$P" -c "import torch" 2>/dev/null || "$P" -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
"$P" -m pip install -q transformers==4.51.3 huggingface_hub numpy opencv-python-headless pillow scipy \
  "git+https://github.com/JonathonLuiten/TrackEval.git@12c8791b303e0a0b50f753af204249e622d0281a"
"$P" -c "import sam2" 2>/dev/null || (cd "$G" && SAM2_BUILD_CUDA=0 "$P" -m pip install -q --no-build-isolation -e .)
"$P" - <<'PY' > "$MOT_ROOT/state/gsam2_ckpt"
from huggingface_hub import hf_hub_download
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny")
print(hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"))
PY
"$P" -c "import torch, sam2, transformers; print('gsam2 env OK: torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
echo "ckpt: $(cat "$MOT_ROOT/state/gsam2_ckpt")"
