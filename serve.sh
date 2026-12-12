#!/usr/bin/env bash
set -euo pipefail

exec vllm serve outputs/final-model \
  --served-model-name support-chatbot \
  --host 127.0.0.1 --port 8000 \
  --dtype half --max-model-len 2048 \
  --gpu-memory-utilization 0.8 \
  --generation-config vllm \
  --disable-prefix-caching
