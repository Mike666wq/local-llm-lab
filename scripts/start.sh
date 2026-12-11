#!/usr/bin/env bash
# SlenderEngine launcher for Linux.
# Mirrors scripts/slender_server.bat (Windows).
#
# Edit the paths below, then: ./start.sh
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/Golden-Qwen4-8GB}"
ENGINE_DIR="${ENGINE_DIR:-$MODEL_DIR/SlenderEngine}"
CUDA_DIR="${CUDA_DIR:-/usr/local/cuda}"
PRESET="${PRESET:-$HOME/.cache/golden-qwen4-8gb/presets/golden_qwen4_8gb_port8090.json}"
PORT="${PORT:-8090}"
LOGFILE="${LOGFILE:-$MODEL_DIR/slender_srv.log}"

# ---------- already running? ----------
if curl -sf --max-time 3 "http://127.0.0.1:$PORT/v1/status" >/dev/null 2>&1; then
  echo "[OK] Server already running at http://127.0.0.1:$PORT/v1"
  exit 0
fi

# ---------- port taken? ----------
if command -v ss >/dev/null 2>&1; then
  if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    echo "[ERROR] Port $PORT is already in use:"
    ss -ltnp "sport = :$PORT" || true
    exit 1
  fi
fi

if [[ ! -d "$ENGINE_DIR" ]]; then
  echo "[ERROR] Engine not found: $ENGINE_DIR"
  echo "        Set ENGINE_DIR or edit this script."
  exit 1
fi

echo "============================================================"
echo "  SlenderEngine - Qwen4-35B-A3B"
echo "  Model : $MODEL_DIR"
echo "  Port  : $PORT"
echo "  Log   : $LOGFILE (mirrored to stdout)"
echo "============================================================"
echo "Loading model ... (first run builds the pack, ~60s)"
echo

cd "$ENGINE_DIR"
export PATH="$CUDA_DIR/bin:$PATH"
export CUDAToolkit_ROOT="$CUDA_DIR"
export PYTHONPATH="$ENGINE_DIR"
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1

if [[ -f "$PRESET" ]]; then
  python -m server \
    --host 0.0.0.0 --port "$PORT" \
    --bin-dir "$ENGINE_DIR/build" \
    --park ram \
    --presets-file "$PRESET" \
    --preset golden_qwen4_8gb 2>&1 | tee -a "$LOGFILE"
else
  echo "[WARN] preset not found: $PRESET"
  echo "       using plain CLI args"
  echo
  python -m server \
    --host 0.0.0.0 --port "$PORT" \
    --bin-dir "$ENGINE_DIR/build" \
    --model "$MODEL_DIR/Golden-Qwen4-35B-A3B-8GB-Q4.gguf" \
    --ple "$MODEL_DIR/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" \
    --park ram --max-context 262144 --kv nvfp4 --kv-resident 4096 \
    --extra-arg=--vram-reserve-mib --extra-arg=1408 2>&1 | tee -a "$LOGFILE"
fi

echo
echo "[EXIT] server stopped (code $?)"
echo "Last 15 log lines:"
tail -n 15 "$LOGFILE" 2>/dev/null || true
