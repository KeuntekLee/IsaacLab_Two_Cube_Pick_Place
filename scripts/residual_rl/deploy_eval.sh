#!/usr/bin/env bash
# Paired GR00T eval with a residual grasp window: one GR00T server, one Isaac Lab client per residual mode,
# all on the same layout seed.
# Usage: GR00T_REPO=... GR00T_CKPT=... POLICY=residual_rl/policy/policy.pt NUM_EPISODES=80 \
#          ./scripts/residual_rl/deploy_eval.sh zero scripted policy
# Output: $OUT/<mode>/inference.log and analyze.out (JSON summary from scripts/tools/analyze_paired_log.py)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../tools/gr00t_server_env.sh"
OUT=${OUT:-$ISAACLAB_ROOT/residual_rl/deploy_eval}
NUM_EPISODES=${NUM_EPISODES:-80}
MAX_STEPS=${MAX_STEPS:-3600}
LAYOUT_SEED=${LAYOUT_SEED:-7}
POLICY=${POLICY:-$ISAACLAB_ROOT/residual_rl/policy/policy.pt}
mkdir -p "$OUT"

start_gr00t_server "$OUT/server.log"
echo "[deploy] $(date -Is) server listening; modes=$* episodes=$NUM_EPISODES seed=$LAYOUT_SEED"

pids=()
for mode in "$@"; do
  extra=()
  [ "$mode" = "policy" ] && extra=(--residual-policy "$POLICY")
  mkdir -p "$OUT/$mode"
  ./isaaclab.sh -p scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py \
    --headless --enable_cameras --num_episodes "$NUM_EPISODES" --task-sampling alternate \
    --max_episode_steps "$MAX_STEPS" --layout-mode training --layout-seed "$LAYOUT_SEED" --policy-port "$GR00T_PORT" \
    --residual-mode "$mode" "${extra[@]}" > "$OUT/$mode/inference.log" 2>&1 &
  pids+=($!)
  sleep 20
done
for pid in "${pids[@]}"; do wait "$pid"; echo "[deploy] $(date -Is) client pid=$pid exit=$?"; done
for mode in "$@"; do
  grep -E "^\[Summary\]" "$OUT/$mode/inference.log" | sed "s/^/[$mode] /"
  python3 scripts/tools/analyze_paired_log.py "$OUT/$mode/inference.log" > "$OUT/$mode/analyze.out" 2>&1
done
echo "[deploy] $(date -Is) done"
