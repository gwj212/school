#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output=$(realpath -m -- "${1:-$root/outputs/test30_mvgen_vggt}")
manifests=$root/config/test30_mvgen
base=$root/candidates/MVGenMaster/check_points/sd2-community-stable-diffusion-2-1
recon=/root/miniconda3/envs/vggt/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
train_args=()
if [[ -n ${FEATURE_SMOKE_SCENE:-} ]]; then
  scenes=("$FEATURE_SMOKE_SCENE")
  train_args=(--steps 1 --smoke-scene "$FEATURE_SMOKE_SCENE")
else
  mapfile -t scenes < <(PYTHONPATH="$root/bridge" "$recon" -c \
    'from train_mvgen_vggt_feature_fusion import TRAIN, VAL; print(*TRAIN, *VAL, sep="\n")')
fi
"$root/env/bin/python" "$root/bridge/cache_mvgen_vggt_fusion_features.py" \
  --manifests "$manifests" --generated "$output/mvgen" --base-model "$base" \
  --output "$output/latents" --scenes "${scenes[@]}"
"$recon" "$root/bridge/train_mvgen_vggt_feature_fusion.py" \
  --manifests "$manifests" --generated "$output/mvgen" --latents "$output/latents" \
  --output "$output/feature" --render-size "${FUSION_RENDER_SIZE:-224}" "${train_args[@]}"
