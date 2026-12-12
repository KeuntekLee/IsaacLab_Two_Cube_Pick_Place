#!/usr/bin/env bash
# Paired evaluation of RLDX checkpoints: for each checkpoint start an RLDX server, run the 80-episode paired
# red/green eval on the same layouts as the GR00T baseline (training layouts, layout seed 7), analyze, stop the server.
#
# Usage (from $ISAACLAB_ROOT):
#   RLDX_REPO=... ISAACSIM_PREFIX=... ./scripts/rldx/eval_ckpts.sh /path/to/ckpt_a [/path/to/ckpt_b ...]
# Output: $OUT/<checkpoint dir name>/{server.log,inference.log,analyze.out}
set -u
: "${RLDX_REPO:?set RLDX_REPO to the RLDX-1 checkout}"
ISAACLAB_ROOT=${ISAACLAB_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
OUT=${OUT:-$ISAACLAB_ROOT/rldx_eval}
PORT=${RLDX_PORT:-5557}
NUM_EPISODES=${NUM_EPISODES:-80}
MAX_STEPS=${MAX_STEPS:-3600}
LAYOUT_SEED=${LAYOUT_SEED:-7}
if [ -n "${ISAACSIM_PREFIX:-}" ]; then
  export CONDA_PREFIX=$ISAACSIM_PREFIX
  export PATH="$CONDA_PREFIX/bin:$PATH"
fi

stop_server() {
  # uv starts python as a child process: stop whatever listens on the port, then the uv parent.
  for pid in $(ss -ltnp | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2); do kill "$pid"; done
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null
  for _ in $(seq 1 60); do ss -ltn | grep -q ":$PORT " || break; sleep 2; done
}
trap stop_server EXIT

for ckpt in "$@"; do
  out="$OUT/$(basename "$ckpt")"
  mkdir -p "$out"
  echo "[rldx] $(date -Is) $ckpt: start server"
  (cd "$RLDX_REPO" && PYTHONUNBUFFERED=1 NO_ALBUMENTATIONS_UPDATE=1 exec uv run python rldx/eval/run_rldx_server.py \
    --model-path "$ckpt" --embodiment-tag GENERAL_EMBODIMENT --port "$PORT" --runtime-profile eager) \
    > "$out/server.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 120); do
    ss -ltn | grep -q ":$PORT " && break
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "[rldx] server died"; tail -30 "$out/server.log"; exit 3; }
    sleep 5
  done
  cd "$ISAACLAB_ROOT" || exit 3
  ./isaaclab.sh -p scripts/environments/state_machine/pick_and_place_so101_two_cube_choice_rldx_inference.py \
    --headless --enable_cameras --num_episodes "$NUM_EPISODES" --task-sampling alternate \
    --max_episode_steps "$MAX_STEPS" --layout-mode training --layout-seed "$LAYOUT_SEED" --policy-port "$PORT" \
    > "$out/inference.log" 2>&1
  echo "[rldx] $(date -Is) $ckpt: eval exit=$?"
  grep -E "^\[Summary\]" "$out/inference.log" | tail -1
  python3 scripts/tools/analyze_paired_log.py "$out/inference.log" > "$out/analyze.out" 2>&1
  stop_server
  SERVER_PID=
  sleep 5
done
echo "[rldx] $(date -Is) done"
