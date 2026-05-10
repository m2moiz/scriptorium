#!/usr/bin/env bash
# build_concat_list.sh — emit an ffmpeg concat-demuxer-compatible list to stdout.
#
# Usage:
#     bash scripts/build_concat_list.sh [main_dir] [endcard_dir] > out/concat.txt
#
# Defaults: main_dir=out/frames, endcard_dir=out/endcard-frames.
# Each line is `file '<absolute-path>'`. The concat demuxer requires absolute
# paths (or paths relative to the list file's directory), and `-safe 0` lifts
# the safe-mode restriction on absolute paths.
#
# Phase 5 plan 03 (CINEMA-05).
set -euo pipefail

MAIN_DIR="${1:-out/frames}"
ENDCARD_DIR="${2:-out/endcard-frames}"

if [[ ! -d "$MAIN_DIR" ]]; then
  echo "ERROR: main_dir not found: $MAIN_DIR" >&2
  exit 1
fi
if [[ ! -d "$ENDCARD_DIR" ]]; then
  echo "ERROR: endcard_dir not found: $ENDCARD_DIR" >&2
  exit 1
fi

# Main animation frames (frame_NNNN.png).
shopt -s nullglob
mains=("$MAIN_DIR"/frame_*.png)
ends=("$ENDCARD_DIR"/endcard_*.png)
if [[ ${#mains[@]} -eq 0 ]]; then
  echo "ERROR: no frame_*.png found in $MAIN_DIR" >&2
  exit 1
fi
if [[ ${#ends[@]} -eq 0 ]]; then
  echo "ERROR: no endcard_*.png found in $ENDCARD_DIR" >&2
  exit 1
fi

# The concat demuxer with image inputs requires per-file `duration` lines —
# without them, ffmpeg can't infer per-frame timing from a stream of PNGs and
# emits one drop per file. We hardcode 30fps (1/30 = 0.03333…s/frame). The
# last file's duration must also be repeated as a final `file` line per
# ffmpeg docs.
DUR="0.033333333"
for f in "${mains[@]}"; do
  printf "file '%s'\nduration %s\n" "$(realpath "$f")" "$DUR"
done
for f in "${ends[@]}"; do
  printf "file '%s'\nduration %s\n" "$(realpath "$f")" "$DUR"
done
# Required final repetition of the last entry per ffmpeg concat-demuxer spec.
printf "file '%s'\n" "$(realpath "${ends[-1]}")"
