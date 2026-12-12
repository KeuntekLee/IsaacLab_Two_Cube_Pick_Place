#!/usr/bin/env bash
# RLDX-1.1-PT LoRA fine-tune on the paired red/green two-cube dataset (10 Hz GR00T layout), one 24 GB GPU.
# LLM frozen, action-model (MSAT) LoRA rank 16 / alpha 32, batch 8 without gradient accumulation
# (accumulation > 1 runs out of memory on 24 GB with ZeRO-2). Peak ~18.5 GiB, ~0.8 s/step.
#
# Usage: RLDX_REPO=... RLDX_BASE=... DATASET=... OUT=... ./scripts/rldx/train_lora.sh [max_steps] [save_steps]
#   RLDX_REPO  RLDX-1 checkout (v1.1.0) with its uv environment
#   RLDX_BASE  RLDX-1.1-PT weights (huggingface.co/RLWRLD/RLDX-1.1-PT)
#   DATASET    converted dataset, e.g. huggingface.co/datasets/HAEILx/isaaclab_two_cube_counterfactual_gr00t
#   OUT        output directory; checkpoints go to $OUT/so101_two_cube_lora/checkpoint-<step>
# The released checkpoint (huggingface.co/HAEILx/RLDX-1.1-FT-SO101-TwoCube-LoRA) is step 8000 of a 12000-step run.
set -u
: "${RLDX_REPO:?set RLDX_REPO to the RLDX-1 checkout}"
: "${RLDX_BASE:?set RLDX_BASE to the RLDX-1.1-PT weights}"
: "${DATASET:?set DATASET to the 10 Hz two-cube dataset (GR00T layout)}"
: "${OUT:?set OUT to the output directory}"
MAX_STEPS=${1:-12000}
SAVE_STEPS=${2:-4000}
CONFIG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/so101_two_cube_config.py

cd "$RLDX_REPO" || exit 3
# --save-only-model keeps checkpoints at ~13 GB instead of ~38 GB, but such checkpoints cannot be resumed.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1 \
uv run torchrun --nproc_per_node=1 rldx/experiment/launch_train.py \
  --num-gpus 1 --base-model-path "$RLDX_BASE" \
  data:paths --data.paths "$DATASET" \
  --data.embodiment-tag GENERAL_EMBODIMENT \
  --modality-config-path "$CONFIG" \
  --video-length 4 --n-cog-tokens 64 --tune-top-llm-layers 0 \
  --global-batch-size 8 --gradient-accumulation-steps 1 --learning-rate 1e-4 \
  --max-steps "$MAX_STEPS" --save-steps "$SAVE_STEPS" --save-total-limit 3 --save-only-model --no-resume-from-checkpoint \
  --dataloader-num-workers 4 \
  --output-dir "$OUT" --experiment-name so101_two_cube_lora \
  action-model-lora:on --action-model-lora.rank 16 --action-model-lora.alpha 32
