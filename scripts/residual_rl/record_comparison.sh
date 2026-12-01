#!/usr/bin/env bash
# Record GR00T-only and GR00T + residual RL videos on identical layouts/prompts (same layout seed), in parallel
# against one GR00T server. One MP4 per episode: $OUT/{gr00t_only,residual_rl}/epNNN_layoutL_<color>_<result>.mp4
# Usage: GR00T_REPO=... GR00T_CKPT=... NUM_EPISODES=24 ./scripts/residual_rl/record_comparison.sh
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../tools/gr00t_server_env.sh"
OUT=${OUT:-$ISAACLAB_ROOT/residual_rl/videos}
NUM_EPISODES=${NUM_EPISODES:-24}
MAX_STEPS=${MAX_STEPS:-2400}
LAYOUT_SEED=${LAYOUT_SEED:-7}
POLICY=${POLICY:-$ISAACLAB_ROOT/residual_rl/policy/policy.pt}
mkdir -p "$OUT"

start_gr00t_server "$OUT/server.log"
echo "[record] $(date -Is) server listening; episodes=$NUM_EPISODES seed=$LAYOUT_SEED"

run_client() {  # $1 = output name, $2 = caption, rest = extra inference args
  local name=$1 label=$2
  shift 2
  mkdir -p "$OUT/$name"
  ./isaaclab.sh -p scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py \
    --headless --enable_cameras --num_episodes "$NUM_EPISODES" --task-sampling alternate \
    --max_episode_steps "$MAX_STEPS" --layout-mode training --layout-seed "$LAYOUT_SEED" --policy-port "$GR00T_PORT" \
    --video-dir "$OUT/$name" --video-label "$label" "$@" > "$OUT/$name/inference.log" 2>&1
}
run_client gr00t_only "GR00T-N1.5 only" --residual-mode off &
pid_base=$!
sleep 20
run_client residual_rl "GR00T-N1.5 + residual RL" --residual-mode policy --residual-policy "$POLICY" &
pid_res=$!
wait $pid_base
echo "[record] $(date -Is) gr00t_only exit=$?"
wait $pid_res
echo "[record] $(date -Is) residual_rl exit=$?"
grep -h "^\[Summary\]" "$OUT"/*/inference.log
echo "[record] $(date -Is) done"
