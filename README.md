# FlowDice

**Rolling the Dice in Parameter Space: Backpropagation-Free Alignment of Flow Models**

Ruoyu Wang<sup>1,&#42;</sup>, Hao Zhong<sup>2,&#42;</sup>, Yanming Yang<sup>1</sup>, Jiahao Tian<sup>1</sup>, Chunhua Shen<sup>2</sup>, Chi Zhang<sup>1,†</sup><br>
<sup>1</sup> AGI Lab, Westlake University · <sup>2</sup> Zhejiang University<br>
<sub>&#42; Equal contribution · † Corresponding author</sub>

[**arXiv:2612.38514**](https://arxiv.org/abs/2612.38514) · [Method](#method) · [Results](#drawbench-results) · [Setup](#setup) · [Training](#training) · [Evaluation](#evaluation) · [Acknowledgements](#acknowledgements) · [Citation](#citation)

FlowDice aligns a text-to-image flow model **using forward passes alone**. Given the same prompt and initial noise, it generates two images with opposite weight perturbations. The difference in their rewards tells the model which way to move. Searching along pretrained singular vectors makes this practical with a few dozen probe pairs per update.

![Four-step DrawBench samples for six prompts, with AC-DMD, RTDMD and FlowDice in successive rows.](assets/drawbench-four-step.jpg)

*Four-step SD3.5-Medium on DrawBench. Each column shows the same prompt and initial noise across methods.*

This repository contains the **four-step distilled** and **multi-step base** SD3.5-Medium trainers, DrawBench prompts and an evaluator. The FLUX.3 experiments are reported in the paper only. Model weights, trained FlowDice adapters and training prompts are not bundled.

## Method

![FlowDice probes the adapter in opposite directions, scores paired images, checks velocity drift and updates the adapter.](assets/flowdice-method.png)

1. **Choose the search space.** Freeze the generator. For each adapted projection, learn a scale for each of its top 256 singular modes and a small matrix that mixes the leading modes. Both start at zero, so the initial output is unchanged.
2. **Probe in pairs.** Cycle through groups of transformer blocks. For each orthogonal direction, run the sampler with positive and negative perturbations on the same prompts and noise. Tensors that affect flow velocity more strongly receive smaller perturbations.
3. **Turn scores into an update.** Weight each scorer by how consistently it ranks the pairs across two halves of the prompt batch. Combine the votes, remove conflicts with CLIP and normalize the proposed step by its root mean square.
4. **Check the step.** Limit the mean and maximum change in predicted velocity at cached states. At synchronization, average worker displacements and select a step length on fresh training prompts. A zero step keeps the previous adapter.

<details>
<summary>Why use the pretrained basis?</summary>

The paper measures the fraction of squared reward-gradient norm captured by a subspace at initialization. Both comparisons match the dimension of the random basis to the pretrained one.

| Diagnostic | Pretrained | Random | Ratio |
|:---|---:|---:|---:|
| Controlled MMDiT, width 128, target-arc reward | 15.62% | 0.223% | 70× |
| Distilled SD3.5-Medium, four prompt pairs, CLIP reward | 0.472% | 0.0668% | 7.1× |

The controlled experiment uses a fixed random basis. The SD3.5-Medium comparison uses the expected capture of random bases. Absolute capture on SD3.5-Medium remains below 1%. These diagnostics use backpropagation to measure gradient energy. The ratios do not measure training speed or update signal-to-noise ratio.

</details>

## DrawBench results

The paper evaluates each method on 200 prompts with four seeds per prompt at 512 x 512 resolution.

**Combined** = HPSv2.1 + PickScore / 26 + CLIP logit / 100. The tables show raw PickScore and the already scaled CLIP value. Bold marks the highest score within each setting.

### Base SD3.5-Medium · 40 Euler steps, guidance 4.5

| Method | HPSv2.1 | PickScore | CLIP / 100 | Combined |
|:---|---:|---:|---:|---:|
| Base SD3.5-Medium | 0.2794 | 22.3768 | 0.2845 | 1.4245 |
| FlowGRPO Fast | 0.3373 | 23.4864 | 0.2851 | 1.5257 |
| GRPO-Guard | 0.3350 | 23.5461 | 0.2846 | 1.5252 |
| DiffusionNFT | 0.3372 | **23.5658** | 0.2837 | 1.5273 |
| **FlowDice** | **0.3392** | 23.3422 | **0.2937** | **1.5306** |

Relative to DiffusionNFT, the gain in CLIP / 100 (+0.0100) offsets a lower PickScore / 26 (−0.0086). FlowDice leads on DeQA, while DiffusionNFT leads on HPSv3++ and ImageReward.

### Distilled SD3.5-Medium · Four steps

| Method | HPSv2.1 | PickScore | CLIP / 100 | Combined |
|:---|---:|---:|---:|---:|
| AC-DMD cold start | 0.2949 | 22.5115 | 0.2824 | 1.4431 |
| AnyFlow cold start | 0.2972 | 22.4130 | **0.2880** | 1.4472 |
| R<sub>dm</sub> | 0.3126 | 22.6634 | 0.2818 | 1.4660 |
| RTDMD | 0.3327 | 23.2619 | 0.2760 | 1.5034 |
| MeanFlowNFT | 0.3281 | 23.2821 | 0.2818 | 1.5054 |
| **FlowDice** | **0.3338** | **23.3238** | 0.2766 | **1.5074** |

<details>
<summary>Five held-out metrics for both SD3.5-Medium settings</summary>

Training and line search exclude HPSv3++, DeQA-Score-Mix3, UnifiedReward-2.0 (UR2), ImageReward and LAION Aesthetic.

| 40 steps | HPSv3++ | DeQA | UR2 | ImageReward | Aesthetic |
|:---|---:|---:|---:|---:|---:|
| Base SD3.5-Medium | 7.156 | 4.055 | 3.208 | 0.859 | 5.367 |
| FlowGRPO Fast | 9.711 | 3.946 | 3.438 | 1.407 | **6.100** |
| GRPO-Guard | 10.936 | 4.169 | **3.587** | 1.397 | 6.008 |
| DiffusionNFT | **11.327** | 4.162 | 3.465 | **1.440** | 6.021 |
| **FlowDice** | 10.967 | **4.220** | 3.486 | 1.351 | 5.948 |

| Four steps | HPSv3++ | DeQA | UR2 | ImageReward | Aesthetic |
|:---|---:|---:|---:|---:|---:|
| AC-DMD cold start | 9.106 | 4.158 | 3.289 | 0.992 | 5.495 |
| AnyFlow cold start | 8.681 | 4.073 | 3.352 | 1.150 | 5.349 |
| R<sub>dm</sub> | 9.946 | 4.153 | 3.421 | 1.174 | 5.561 |
| RTDMD | 10.769 | 4.264 | 3.375 | 1.302 | 6.087 |
| MeanFlowNFT | 10.968 | 4.237 | 3.425 | **1.374** | 6.033 |
| **FlowDice** | **11.108** | **4.269** | **3.434** | 1.301 | **6.194** |

</details>

<details>
<summary>Transfer to FLUX.3 (paper only)</summary>

On base FLUX.3 (5.6B), FlowDice optimizes HPSv3++ alone. On 200 DrawBench images with 20 Euler steps and guidance 4, HPSv3++ rises from 3.344 to 9.817. Seven of the eight held-out metrics improve. CLIP / 100 falls from 0.2859 to 0.2634.

</details>

## Setup

Run the commands below from the repository root in a Linux environment with Bash, Python 3.10+ and a CUDA-enabled PyTorch installation. The launchers use `torchrun`, NCCL and eight GPUs per node by default.

```bash
git clone https://github.com/Westlake-AGI-Lab/FlowDice.git
cd FlowDice
python -m pip install -r requirements.txt
python flowdice/eval_drawbench.py --help
```

### Model and reward weights

Both trainers load the generator **offline**. Accept the [SD3.5-Medium access terms](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and download the Diffusers snapshot, including the text encoders, before launching. Set these paths on each node.

```bash
export MODEL_PATH=/models/stable-diffusion-3.5-medium
export REWARD_CKPTS=/models/reward_ckpts
```

For the **four-step** track, also download [the AC-DMD cold-start LoRA](https://huggingface.co/Harahan/SD35M-RTDMD/tree/main/cold_start). Use the same file for training and evaluation. To verify the file before merging it, pass its SHA-256 to the trainer with `--expected-cold-sha256`.

```bash
export COLD_START_LORA=/models/SD35M-RTDMD/cold_start/generator_ema.pt
```

Place the following files and directories under `$REWARD_CKPTS`. The two HPS files go directly in the root.

| Relative path | Contents |
|:---|:---|
| `open_clip_pytorch_model.bin` | [OpenCLIP ViT-H/14 weights](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) |
| `HPS_v2.1_compressed.pt` | [HPSv2.1 weights](https://huggingface.co/xswu/HPSv2) |
| `laion/CLIP-ViT-H-14-laion2B-s32B-b79K/` | [PickScore processor and tokenizer](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) |
| `yuvalkirstain/PickScore_v1/` | [PickScore model](https://huggingface.co/yuvalkirstain/PickScore_v1) |
| `openai/clip-vit-large-patch14/` | [CLIP ViT-L/14 model and processor](https://huggingface.co/openai/clip-vit-large-patch14) |

### Training prompts

Export unique Pick-a-Pic training prompts to a UTF-8 file, one per line. The [filter](scripts/prepare_pickapic_prompts.py) removes exact DrawBench matches after trimming whitespace and prints the output SHA-256. It preserves duplicates, which the trainers reject.

```bash
export TRAIN_PROMPTS="$PWD/dataset/pickscore-train-no-drawbench.txt"
python scripts/prepare_pickapic_prompts.py \
  --input /data/pickscore_train.txt \
  --drawbench dataset/drawbench/test.txt \
  --output "$TRAIN_PROMPTS"
```

Use the same filtered file on every worker. The [DrawBench prompts](dataset/drawbench/) are included for evaluation.

## Training

Set `--max-steps` to the number of updates. The launchers use cosine decay over this many updates, adjusting the perturbation scale, update size and velocity limits at each line search. Set `TRAIN_SEED` to control prompt sampling, initial noise and search directions. The launchers offset this seed by worker rank.

The multi-step launcher switches from 12 to 16 rollout steps at update 289 and uses 40 steps for line search.

| Setting | [Four-step](scripts/train_fewstep_sd35m.sh) | [Multi-step](scripts/train_multistep_sd35m.sh) |
|:---|---:|---:|
| Starting point | AC-DMD | Base SD3.5-Medium |
| Evaluation steps / guidance | 4 / 1 | 40 / 4.5 |
| Mixed singular modes | 48 | 24 |
| Probe pairs × prompts per worker | 32 × 64 | 24 × 24 |
| Paired rollout images per worker per update | 4,096 | 1,152 |
| Local updates per synchronization | 27 | 48 |
| Line search prompts | 384 | 256 |
| Paper checkpoint (update) | 513 | 432 |

### Single-node trial

Set `SYNC_WORLD=1` for local lookahead. Each example runs one update on eight GPUs and saves the adapter.

```bash
SYNC_WORLD=1 OUTPUT_ROOT=outputs/trial-four \
  bash scripts/train_fewstep_sd35m.sh --max-steps 1 --save-every 1
```

```bash
SYNC_WORLD=1 OUTPUT_ROOT=outputs/trial-multi \
  bash scripts/train_multistep_sd35m.sh --max-steps 1 --save-every 1
```

### Three-node training

The paper uses three workers with eight GPUs each. Run the same block once per node. Set `NODE_RANK` to **0, 1 or 2** and use a fresh shared output directory for each run. All nodes must see the same `SYNC_DIR`. Keep the multi-step text cache separate per node so workers can build it concurrently.

```bash
export NODE_RANK=0
export SYNC_WORLD=3
export TRACK=multistep
export OUTPUT_ROOT="/shared/flowdice/$TRACK/run-01"
export SYNC_DIR="$OUTPUT_ROOT/sync-barriers"
export TEXT_CACHE="$OUTPUT_ROOT/node$NODE_RANK/text-cache"

bash "scripts/train_${TRACK}_sd35m.sh" --max-steps 432
```

For four-step training, set `TRACK=fewstep` before defining `OUTPUT_ROOT` and use `--max-steps 513`. Set the same step count on every node. Workers synchronize at the final update even if the last block is shorter than the synchronization interval.

Each `$OUTPUT_ROOT/node<N>/` contains `config.json`, `metrics.jsonl`, periodic `center-step-XXXXXX.pt` files and `final-center.pt`. The line search decisions are in `sync.jsonl` for multiple workers or `lookahead.jsonl` for a single worker.

## Evaluation

Run the [DrawBench evaluator](flowdice/eval_drawbench.py) with a trained adapter and a comma-separated list of seeds. The [launcher](scripts/eval_drawbench.sh) generates one image per prompt and seed. For a one-update trial, point `CKPT` to `node0/final-center.pt` in the trial directory.

```bash
TRACK=multistep \
CKPT=/shared/flowdice/multistep/run-01/node0/final-center.pt \
OUTPUT_DIR=eval_out/multi \
bash scripts/eval_drawbench.sh --seeds 0,1
```

```bash
TRACK=fewstep \
CKPT=/shared/flowdice/fewstep/run-01/node0/final-center.pt \
OUTPUT_DIR=eval_out/four \
bash scripts/eval_drawbench.sh --seeds 0,1
```

The output directory contains PNGs in `images/`, per-image scores in `scores/rank*.json` and aggregate metrics in `summary.json`. Under `means`, `pickscore_raw` matches the paper's PickScore column, `pickscore` is divided by 26 and `clipscore` is divided by 100.

## Code guide

| Task | Source |
|:---|:---|
| Training | [Four-step](flowdice/train_fewstep.py) · [Multi-step](flowdice/train_multistep.py) |
| Optimization | [Updates and synchronization](flowdice/training.py) · [Line search](flowdice/line_search.py) |
| Spectral adapters | [Four-step](flowdice/fewstep_steering.py) · [Multi-step](flowdice/steering_modules.py) |
| Sampling and velocity checks | [Four-step](flowdice/fewstep_rollout.py) · [Multi-step](flowdice/rollout_engine.py) |
| Probe generation and reward voting | [ES estimators](flowdice/es_engines.py) · [Rewards](flowdice/rewards.py) · [Batched scoring](flowdice/fast_reward.py) |
| CPU checks | [Core tests](tests/test_flowdice_core.py) · `python tests/test_flowdice_core.py` |

## Acknowledgements

We thank the authors and contributors who shared the code, models and data that made FlowDice possible.

- **Model initialization.** Stability AI released [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium). We initialize the four-step model with the AC-DMD checkpoint from [RTDMD](https://github.com/Harahan/RTDMD).
- **Prompts and benchmarks.** We train on prompts from [Pick-a-Pic](https://github.com/yuvalkirstain/PickScore) and evaluate on [DrawBench](https://imagen.research.google/), introduced by the Imagen team.
- **Reward models and evaluation.** We adapted the reward scorers from [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT). We train with [HPSv2.1](https://github.com/tgxs002/HPSv2), [PickScore](https://github.com/yuvalkirstain/PickScore) and [CLIP](https://github.com/openai/CLIP).

## Citation

If you use FlowDice in your research, please cite [our paper](https://arxiv.org/abs/2612.38514).

```bibtex
@misc{wang2026rollingdiceparameterspace,
  title={Rolling the Dice in Parameter Space: Backpropagation-Free Alignment of Flow Models},
  author={Ruoyu Wang and Hao Zhong and Yanming Yang and Jiahao Tian and Chunhua Shen and Chi Zhang},
  year={2026},
  eprint={2612.38514},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.38514}
}
```

## License

We release the original FlowDice code under the [Apache License 2.0](LICENSE). Third-party code, model weights and datasets remain subject to their respective licenses.
