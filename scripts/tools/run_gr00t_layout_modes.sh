#!/usr/bin/env bash
# GR00T-only paired eval per layout mode (training / close / offgrid), run one after another against one server.
# Usage: GR00T_REPO=... GR00T_CKPT=... NUM_EPISODES=80 ./scripts/tools/run_gr00t_layout_modes.sh training close offgrid
# Extra inference flags (e.g. "--layout-seed 7") go in EXTRA_ARGS; SUFFIX is appended to each output dir name.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/gr00t_server_env.sh"
OUT=${OUT:-$ISAACLAB_ROOT/gr00t_eval}
NUM_EPISODES=${NUM_EPISODES:-80}
MAX_STEPS=${MAX_STEPS:-3600}
SUFFIX=${SUFFIX:-}
mkdir -p "$OUT"

start_gr00t_server "$OUT/server.log"
echo "[runner] $(date -Is) server listening; modes=$* episodes=$NUM_EPISODES max_steps=$MAX_STEPS"

for mode in "$@"; do
  out="$OUT/${mode}${SUFFIX}"
  mkdir -p "$out"
  echo "[runner] $(date -Is) mode=$mode start"
  # shellcheck disable=SC2086
  ./isaaclab.sh -p scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_gr00t_n15_inference.py \
    --headless --enable_cameras --num_episodes "$NUM_EPISODES" --task-sampling alternate \
    --max_episode_steps "$MAX_STEPS" --layout-mode "$mode" --policy-port "$GR00T_PORT" ${EXTRA_ARGS:-} \
    > "$out/inference.log" 2>&1
  echo "[runner] $(date -Is) mode=$mode inference exit=$?"
  grep -E "^\[Summary\]|^\[FATAL\]|Traceback" "$out/inference.log" | tail -3
  python3 scripts/tools/analyze_paired_log.py "$out/inference.log" > "$out/analyze.out" 2>&1
done
echo "[runner] $(date -Is) all done"
