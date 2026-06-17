#!/usr/bin/env bash
set -euo pipefail

cd /app

LISTEN_HOST="${HOST:-0.0.0.0}"
LISTEN_PORT="${PORT:-8000}"

echo "Starting qwen3-asr-openAI (Qwen3-ASR OpenAI API gateway)"
echo "  Model:  ${ASR_MODEL:-Qwen/Qwen3-ASR-1.7B}"
echo "  Listen: ${LISTEN_HOST}:${LISTEN_PORT}"
echo "  Endpoints:"
echo "    POST /v1/audio/transcriptions"
echo "    POST /v1/audio/translations"
echo "    WS   /v1/realtime"
echo "    WS   /v1/realtime/translations"

exec python app.py
