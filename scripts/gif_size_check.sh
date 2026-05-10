#!/usr/bin/env bash
# gif_size_check.sh — assert that a GIF is at or under the 5MB README cap.
#
# Usage:  scripts/gif_size_check.sh out/final.gif
# Exit:   0 if size <= 5242880 bytes; 1 otherwise (with bytes/limit/over%).
#
# Implements the GIF half of OUTPUT-03 / ROADMAP Phase 4 SC#2.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <path-to-gif>" >&2
  exit 2
fi

GIF_PATH="$1"
if [[ ! -f "$GIF_PATH" ]]; then
  echo "FAIL: file not found: $GIF_PATH" >&2
  exit 1
fi

LIMIT=5242880  # 5 * 1024 * 1024
BYTES=$(wc -c < "$GIF_PATH" | tr -d ' ')

if [[ "$BYTES" -le "$LIMIT" ]]; then
  echo "OK gif size: ${BYTES}B (under 5MB cap, limit=${LIMIT}B)"
  exit 0
fi

OVER=$(awk -v b="$BYTES" -v l="$LIMIT" 'BEGIN { printf "%.1f", (b - l) * 100.0 / l }')
echo "FAIL gif size: ${BYTES}B exceeds limit ${LIMIT}B (${OVER}% over)" >&2
exit 1
