#!/usr/bin/env bash
# Train the four-step FlowDice adapter. Pass --max-steps to set the schedule.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NODE_RANK="${NODE_RANK:-0}"
SYNC_WORLD="${SYNC_WORLD:-3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

MODEL_PATH="${MODEL_PATH:-stabilityai/stable-diffusion-3.5-medium}"
COLD_START_LORA="${COLD_START_LORA:?Set COLD_START_LORA to the AC-DMD cold-start generator_ema.pt path}"
REWARD_CKPTS="${REWARD_CKPTS:?Set REWARD_CKPTS to the directory containing HPSv2.1, PickScore, and CLIP weights}"
TRAIN_PROMPTS="${TRAIN_PROMPTS:?Set TRAIN_PROMPTS to a filtered training prompt file}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/fewstep_sd35m}"
SYNC_DIR="${SYNC_DIR:-${OUTPUT_ROOT}/sync-barriers}"

SVF_TARGETS="attn.to_q,attn.to_k,attn.to_v,attn.to_out.0,attn.add_q_proj,attn.add_k_proj,attn.add_v_proj,attn.to_add_out,ff.net.0.proj,ff.net.2,ff_context.net.0.proj,ff_context.net.2,context_embedder"

SYNC_ARGS=()
if [[ "${SYNC_WORLD}" -gt 1 ]]; then
  SYNC_ARGS=(
    --sync-dir "${SYNC_DIR}"
    --sync-world "${SYNC_WORLD}"
    --sync-rank "${NODE_RANK}"
    --sync-every 27
    --sync-line-search
  )
else
  SYNC_ARGS=(
    --lookahead-every 27
  )
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
  "${REPO_ROOT}/flowdice/train_fewstep.py" \
  --model "${MODEL_PATH}" \
  --cold-start-lora "${COLD_START_LORA}" \
  --reward-ckpts "${REWARD_CKPTS}" \
  --train-prompts "${TRAIN_PROMPTS}" \
  --output "${OUTPUT_ROOT}/node${NODE_RANK}" \
  "${SYNC_ARGS[@]}" \
  --compile-transformer \
  --time-bins 1 \
  --clean-tail-taper 0.15,0.55 \
  --svf-rank 256 \
  --svf-mix-rank 48 \
  --svf-targets "${SVF_TARGETS}" \
  --block-cycle 3 \
  --prompts-per-step 64 \
  --n-panels 1 \
  --directions 32 \
  --rollout-batch-size 64 \
  --sigma 0.080 \
  --min-sigma 0.025 \
  --update-rms 0.018 \
  --min-update-rms 0.004 \
  --max-update-growth 1.35 \
  --velocity-mean-budget 0.0040 \
  --velocity-max-budget 0.0160 \
  --min-drift-budget 0.0005 \
  --momentum-beta 0.35 \
  --weight-decay 0.0025 \
  --ref-kl-beta 0.15 \
  --ref-mse-ceil 0.80 \
  --ref-hf-beta 4.0 \
  --ref-hf-floor 0.975 \
  --ref-hf-ceil 1.07 \
  --ref-hf-batch-mean \
  --eb-ema-beta 0.90 \
  --eb-min-weight 0.35 \
  --hps-weight 1.00 \
  --pick-weight 1.30 \
  --clip-weight 1.25 \
  --clip-pcgrad \
  --snr-step-gate \
  --ls-rule lcb05 \
  --ls-prompts 384 \
  --ls-unweighted \
  --ls-clip-floor -0.0015 \
  --ls-alphas 0.0,0.35,0.65,1.0,1.35 \
  --cosine-min-scale 0.35 \
  --swa-window 6 \
  --save-every 27 \
  --seed "$((${TRAIN_SEED:-0} + 1000 * NODE_RANK))" \
  "$@"
