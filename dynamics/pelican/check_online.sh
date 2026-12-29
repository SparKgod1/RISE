#!/usr/bin/env bash
# Inference only. Use pre-existing local Docker images and a private one-shot socket.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
upstream="${PELICAN_ROOT:-$root/../models/Pelican-Sim1.0}"
weights="${WORLD_DIR:-/mnt/nas_48T/RSI/world_sim}/checkpoints"
ema="${PELICAN_EMA:-$weights/Pelican-Sim-1.0/model_ema_bf16.pt}"
vae="${WAN_VAE:-$weights/Wan2.1_VAE.pth}"
for path in "${G2_RIG:?set G2_RIG}" "${PALIGEMMA_TOKENIZER:?set PALIGEMMA_TOKENIZER}" "$ema" "$vae"; do
    [[ -f "$path" ]] || { echo "Missing file $path" >&2; exit 1; }
done
for path in "${RISE_G2_DATASET:?set RISE_G2_DATASET}" "${RISE_G2_ASSETS:?set RISE_G2_ASSETS}" "$upstream"; do
    [[ -d "$path" ]] || { echo "Missing directory $path" >&2; exit 1; }
done
extra=()
if [[ -n "${OPENPI_EXTRA:-}" ]]; then
    [[ -d "$OPENPI_EXTRA" ]] || { echo "Missing directory $OPENPI_EXTRA" >&2; exit 1; }
    extra=(-v "$OPENPI_EXTRA:/extra:ro")
fi
ipc="$(mktemp -d)"
worker=""
cleanup() {
    if [[ -n "$worker" ]]; then
        docker stop --time 3 "$worker" >/dev/null 2>&1 || true
    fi
    if [[ -S "$ipc/pelican.sock" ]]; then unlink "$ipc/pelican.sock"; fi
    rmdir "$ipc"
}
trap cleanup EXIT
common=(--rm --pull never --init --network none --cpus 1 --pids-limit 128
    -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e HF_HUB_OFFLINE=1
    -e TORCH_COMPILE_DISABLE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
    -v "$ipc:/ipc" -v "$root/dynamics:/dynamics:ro" --entrypoint python)
worker="$(docker run -d "${common[@]}" --memory 5g --memory-swap 5g --shm-size 256m \
    -v "$upstream:/w:ro" -w /w -v "$G2_RIG:/rig.json:ro" \
    -v "$ema:/weights.pt:ro" -v "$vae:/vae.pth:ro" \
    -e PYTHONPATH=/dynamics:/wm/flash:/w:/w/packages/cosmos-oss:/w/packages/cosmos-cuda:/w/packages/cosmos-gradio \
    "${PELICAN_IMAGE:-local/rsi-world:2}" -B -m pelican.serve \
    --socket /ipc/pelican.sock --rig /rig.json --checkpoint /weights.pt --vae /vae.pth --cpu-probe --once)"
for ((i=0; i<300; i++)); do
    if [[ -S "$ipc/pelican.sock" ]]; then break; fi
    if ! docker inspect "$worker" >/dev/null 2>&1; then
        echo "Pelican exited before opening its socket" >&2
        exit 1
    fi
    sleep 1
done
[[ -S "$ipc/pelican.sock" ]] || { docker logs "$worker"; exit 1; }

docker run "${common[@]}" --memory 3g --memory-swap 3g \
    -e JAX_PLATFORMS=cpu -e HF_DATASETS_OFFLINE=1 -e TORCHDYNAMO_DISABLE=1 \
    -e RISE_G2_DATASET=/sample -e RISE_G2_ASSETS=/norm \
    -e PYTHONPATH=/check/src:/check/mini_lerobot/src:/extra:/online:/dynamics \
    -v "$root/policy_and_value/policy_offline_and_value:/check:ro" -w /check \
    -v "$root/policy_and_value/policy_online:/online:ro" \
    -v "$RISE_G2_DATASET:/sample:ro" -v "$RISE_G2_ASSETS:/norm:ro" \
    -v "$PALIGEMMA_TOKENIZER:/root/.cache/openpi/big_vision/paligemma_tokenizer.model:ro" \
    "${extra[@]}" "${OPENPI_IMAGE:-local/openpi-train:pi05-bowl}" \
    -B /online/examples/embodiment/infer_g2_pelican.py --cpu-probe --socket /ipc/pelican.sock
