#!/usr/bin/env bash
# Evaluate a trained FlowDice adapter. Pass comma-separated seeds with --seeds.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRACK="${TRACK:?Set TRACK=fewstep or TRACK=multistep}"
CKPT="${CKPT:?Set CKPT to the FlowDice checkpoint .pt file}"
REWARD_CKPTS="${REWARD_CKPTS:?Set REWARD_CKPTS to the reward checkpoints directory}"
MODEL_PATH="${MODEL_PATH:-stabilityai/stable-diffusion-3.5-medium}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_out/${TRACK}_drawbench}"

EXTRA_ARGS=()
if [[ "${TRACK}" == "fewstep" ]]; then
  COLD_START_LORA="${COLD_START_LORA:?Set COLD_START_LORA for TRACK=fewstep}"
  EXTRA_ARGS+=(--cold-start-lora "${COLD_START_LORA}")
else
  if [[ -n "${TEXT_CACHE:-}" ]]; then
    EXTRA_ARGS+=(--text-cache "${TEXT_CACHE}")
  fi
fi

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
  "${REPO_ROOT}/flowdice/eval_drawbench.py" \
  --track "${TRACK}" \
  --ckpt "${CKPT}" \
  --model "${MODEL_PATH}" \
  --reward-ckpts "${REWARD_CKPTS}" \
  --output "${OUTPUT_DIR}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
