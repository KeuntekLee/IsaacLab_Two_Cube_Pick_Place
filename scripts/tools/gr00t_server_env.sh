# Shared settings for scripts that start one GR00T-N1.5 ZMQ server and run Isaac Lab clients against it.
# Source this file; do not execute it.
#
# Required:
#   GR00T_REPO      Isaac-GR00T checkout (contains scripts/inference_service.py)
#   GR00T_CKPT      fine-tuned GR00T-N1.5 checkpoint directory
# Optional:
#   GR00T_PYTHON    python of the GR00T environment (default: python)
#   GR00T_PORT      ZMQ port (default: 5555)
#   ISAACSIM_PREFIX conda prefix of the Isaac Sim environment; isaaclab.sh resolves python from CONDA_PREFIX and
#                   background shells do not activate conda.
#   ISAACLAB_ROOT   Isaac Lab checkout (default: two levels above this file)

ISAACLAB_ROOT=${ISAACLAB_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
: "${GR00T_REPO:?set GR00T_REPO to the Isaac-GR00T checkout}"
: "${GR00T_CKPT:?set GR00T_CKPT to the fine-tuned GR00T-N1.5 checkpoint directory}"
GR00T_PYTHON=${GR00T_PYTHON:-python}
GR00T_PORT=${GR00T_PORT:-5555}
if [ -n "${ISAACSIM_PREFIX:-}" ]; then
  export CONDA_PREFIX=$ISAACSIM_PREFIX
  export PATH="$CONDA_PREFIX/bin:$PATH"
fi

# Start the server in the background, wait until it listens, and kill it when the calling script exits.
# $1: server log file
start_gr00t_server() {
  cd "$GR00T_REPO" || exit 3
  "$GR00T_PYTHON" scripts/inference_service.py --server \
    --model_path "$GR00T_CKPT" --embodiment_tag new_embodiment --data_config so100_dualcam \
    --denoising_steps 4 --port "$GR00T_PORT" > "$1" 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null' EXIT
  cd "$ISAACLAB_ROOT" || exit 3
  for _ in $(seq 1 120); do
    ss -ltn | grep -q ":$GR00T_PORT " && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "[gr00t] server died"; tail -30 "$1"; exit 3; }
    sleep 5
  done
  echo "[gr00t] server did not start listening on port $GR00T_PORT"
  exit 3
}
