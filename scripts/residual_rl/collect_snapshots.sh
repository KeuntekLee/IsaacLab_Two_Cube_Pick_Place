#!/usr/bin/env bash
# Record pre-grasp snapshots from GR00T rollouts: one GR00T server, one Isaac Lab client per layout seed.
# Usage: GR00T_REPO=... GR00T_CKPT=... NUM_EPISODES=80 SEEDS="101 102 103" ./scripts/residual_rl/collect_snapshots.sh
# Output: residual_rl/snapshots/<layout mode>_seed<seed>.npz (+ .log)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../tools/gr00t_server_env.sh"
OUT=${OUT:-$ISAACLAB_ROOT/residual_rl/snapshots}
NUM_EPISODES=${NUM_EPISODES:-80}
MAX_STEPS=${MAX_STEPS:-3000}
SEEDS=${SEEDS:-"101 102 103"}
LAYOUT_MODE=${LAYOUT_MODE:-training}
mkdir -p "$OUT"

start_gr00t_server "$OUT/server.log"
echo "[collect] $(date -Is) server listening; seeds=$SEEDS episodes=$NUM_EPISODES mode=$LAYOUT_MODE"

pids=()
for seed in $SEEDS; do
  ./isaaclab.sh -p scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py \
    --headless --enable_cameras --num_episodes "$NUM_EPISODES" --task-sampling alternate \
    --max_episode_steps "$MAX_STEPS" --layout-mode "$LAYOUT_MODE" --layout-seed "$seed" --policy-port "$GR00T_PORT" \
    --snapshot-out "$OUT/${LAYOUT_MODE}_seed${seed}.npz" \
    > "$OUT/${LAYOUT_MODE}_seed${seed}.log" 2>&1 &
  pids+=($!)
  sleep 20
done
for pid in "${pids[@]}"; do wait "$pid"; echo "[collect] $(date -Is) client pid=$pid exit=$?"; done
grep -h "^\[Summary\]\|^\[Snapshot\]" "$OUT"/*.log
echo "[collect] $(date -Is) done"
