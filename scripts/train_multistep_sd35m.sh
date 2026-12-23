#!/usr/bin/env bash
# Train the multi-step FlowDice adapter. Pass --max-steps to set the schedule.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NODE_RANK="${NODE_RANK:-0}"
SYNC_WORLD="${SYNC_WORLD:-3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

MODEL_PATH="${MODEL_PATH:-stabilityai/stable-diffusion-3.5-medium}"
REWARD_CKPTS="${REWARD_CKPTS:?Set REWARD_CKPTS to the directory containing HPSv2.1, PickScore, and CLIP weights}"
TRAIN_PROMPTS="${TRAIN_PROMPTS:?Set TRAIN_PROMPTS to a filtered training prompt file}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/multistep_sd35m}"
TEXT_CACHE="${TEXT_CACHE:-${OUTPUT_ROOT}/node${NODE_RANK}/text-cache}"
SYNC_DIR="${SYNC_DIR:-${OUTPUT_ROOT}/sync-barriers}"

SVF_TARGETS="attn.to_q,attn.to_k,attn.to_v,attn.to_out.0,attn.add_q_proj,attn.add_k_proj,attn.add_v_proj,attn.to_add_out,ff.net.0.proj,ff.net.2,ff_context.net.0.proj,ff_context.net.2,norm1.linear,norm1_context.linear"

SYNC_ARGS=()
if [[ "${SYNC_WORLD}" -gt 1 ]]; then
  SYNC_ARGS=(
    --sync-dir "${SYNC_DIR}"
    --sync-world "${SYNC_WORLD}"
    --sync-rank "${NODE_RANK}"
    --sync-every 48
    --sync-line-search
  )
else
  SYNC_ARGS=(
    --lookahead-every 48
  )
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
  "${REPO_ROOT}/flowdice/train_multistep.py" \
  --model "${MODEL_PATH}" \
  --text-cache "${TEXT_CACHE}" \
  --reward-ckpts "${REWARD_CKPTS}" \
  --train-prompts "${TRAIN_PROMPTS}" \
  --output "${OUTPUT_ROOT}/node${NODE_RANK}" \
  "${SYNC_ARGS[@]}" \
  --compile-transformer \
  --model-dtype bfloat16 \
  --time-bins 1 \
  --clean-tail-taper 0.15,0.55 \
  --svf-rank 256 \
  --svf-mix-rank 24 \
  --svf-targets "${SVF_TARGETS}" \
  --block-cycle 3 \
  --prompts-per-step 24 \
  --n-panels 1 \
  --directions 24 \
  --rollout-batch-size 48 \
  --sigma 0.150 \
  --min-sigma 0.060 \
  --update-rms 0.036 \
  --min-update-rms 0.014 \
  --max-update-growth 1.50 \
  --velocity-mean-budget 0.0078 \
  --velocity-max-budget 0.0300 \
  --min-drift-budget 0.0020 \
  --momentum-beta 0.35 \
  --weight-decay 0.0012 \
  --ref-kl-beta 0.12 \
  --ref-mse-ceil 0.95 \
  --ref-pix-tv-beta 0.90 \
  --ref-pix-tv-step-beta 0.35 \
  --ref-pix-tv-ceil 2.15 \
  --ref-pix-tv-step-ceil 2.55 \
  --ref-hf-batch-mean \
  --rollout-steps 12 \
  --jac-steps 12 \
  --rollout-switch-step 289 \
  --rollout-steps-phase2 16 \
  --eb-ema-beta 0.90 \
  --eb-min-weight 0.35 \
  --hps-weight 1.05 \
  --pick-weight 1.40 \
  --clip-weight 1.30 \
  --clip-pcgrad \
  --snr-step-gate \
  --ls-rule lcb025 \
  --ls-steps 40 \
  --ls-prompts 256 \
  --ls-unweighted \
  --ls-clip-floor -0.0030 \
  --ls-alphas 0.0,0.35,0.7,1.0,1.35,1.75 \
  --cosine-min-scale 0.75 \
  --swa-window 5 \
  --save-every 48 \
  --seed "$((${TRAIN_SEED:-0} + 1000 * NODE_RANK))" \
  "$@"
