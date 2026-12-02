#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output=$(realpath -m -- "${1:-$root/outputs/test30_mvgen_vggt}")
if (( $# )); then shift; fi
scene_args=()
if (( $# )); then scene_args=(--scenes "$@"); fi
repo=$root/candidates/MVGenMaster
manifests=$root/config/test30_mvgen
base=$repo/check_points/sd2-community-stable-diffusion-2-1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$root/env/bin/python" "$root/candidates/run_mvgen_test30.py" \
  --repo "$repo" --manifests "$manifests" --base-model "$base" --output "$output/mvgen" \
  --steps "${MVGEN_STEPS:-50}" "${scene_args[@]}"
/root/miniconda3/envs/vggt/bin/python "$root/candidates/run_vggt_test30.py" \
  --manifests "$manifests" --mvgen-root "$output/mvgen" --output "$output/reconstruction" \
  --max-side "${VGGT_MAX_SIDE:-518}" "${scene_args[@]}"

"$root/env/bin/python" - "$manifests/selection_protocol.json" "$output" "$@" <<'PY'
import json
import sys
from pathlib import Path

protocol, root = map(Path, sys.argv[1:3])
scenes = sys.argv[3:] or json.loads(protocol.read_text())["scenes"]
missing = []
for scene in scenes:
    views = root / "mvgen" / scene / "images"
    for slot in range(1, 8):
        if not (views / f"view_{slot:02d}_generated.png").is_file():
            missing.append(f"{scene}/generated-{slot}")
    for branch in ("real8", "mvgen_1real7gen"):
        if not (root / "reconstruction" / "scenes" / scene / branch / "metrics.json").is_file():
            missing.append(f"{scene}/{branch}")
if missing:
    sys.exit("Incomplete scene outputs: " + ", ".join(missing))
print(f"Verified image generation and both reconstruction branches for {len(scenes)} scenes")
PY
