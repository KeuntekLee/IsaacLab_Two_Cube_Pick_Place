#!/usr/bin/env bash
# Record RLDX rollouts with the same layouts/prompts and camera as scripts/residual_rl/record_comparison.sh
# (layout seed 7), so episode N can be put next to GR00T's episode N with scripts/tools/compose_comparison_video.py.
# Usage (from $ISAACLAB_ROOT):
#   RLDX_REPO=... ISAACSIM_PREFIX=... CKPT=/path/to/RLDX-1.1-FT-SO101-TwoCube-LoRA NUM_EPISODES=24 \
#     ./scripts/rldx/record_videos.sh
# Output: $OUT/epNNN_layoutL_<color>_<result>.mp4 and inference.log
set -u
: "${RLDX_REPO:?set RLDX_REPO to the RLDX-1 checkout}"
: "${CKPT:?set CKPT to the RLDX checkpoint directory}"
ISAACLAB_ROOT=${ISAACLAB_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
OUT=${OUT:-$ISAACLAB_ROOT/residual_rl/videos/rldx_lora}
PORT=${RLDX_PORT:-5557}
NUM_EPISODES=${NUM_EPISODES:-24}
MAX_STEPS=${MAX_STEPS:-2400}
LAYOUT_SEED=${LAYOUT_SEED:-7}
LABEL=${LABEL:-RLDX-1.1 LoRA}
if [ -n "${ISAACSIM_PREFIX:-}" ]; then
  export CONDA_PREFIX=$ISAACSIM_PREFIX
  export PATH="$CONDA_PREFIX/bin:$PATH"
fi
mkdir -p "$OUT"

(cd "$RLDX_REPO" && PYTHONUNBUFFERED=1 NO_ALBUMENTATIONS_UPDATE=1 exec uv run python rldx/eval/run_rldx_server.py \
  --model-path "$CKPT" --embodiment-tag GENERAL_EMBODIMENT --port "$PORT" --runtime-profile eager) \
  > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
stop_server() {
  for pid in $(ss -ltnp | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2); do kill "$pid"; done
  kill "$SERVER_PID" 2>/dev/null
}
trap stop_server EXIT
for _ in $(seq 1 120); do
  ss -ltn | grep -q ":$PORT " && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "[record] server died"; tail -30 "$OUT/server.log"; exit 3; }
  sleep 5
done

cd "$ISAACLAB_ROOT" || exit 3
./isaaclab.sh -p scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_rldx_inference.py \
  --headless --enable_cameras --num_episodes "$NUM_EPISODES" --task-sampling alternate \
  --max_episode_steps "$MAX_STEPS" --layout-mode training --layout-seed "$LAYOUT_SEED" --policy-port "$PORT" \
  --video-dir "$OUT" --video-label "$LABEL" > "$OUT/inference.log" 2>&1
echo "[record] exit=$?"
grep -h "^\[Summary\]" "$OUT/inference.log"
