#!/usr/bin/env bash
# ffprobe_assert.sh — assert that an MP4 conforms to the locked Fourier-Drawing
# ship profile (h264 / yuv420p / 1080×1080 / 30–45s).
#
# Usage:  scripts/ffprobe_assert.sh out/final.mp4
# Exit:   0 on full pass, 1 on first failed field (with expected vs. observed).
#
# Implements OUTPUT-05.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <path-to-mp4>" >&2
  exit 2
fi

MP4_PATH="$1"
if [[ ! -f "$MP4_PATH" ]]; then
  echo "FAIL: file not found: $MP4_PATH" >&2
  exit 1
fi

# Capture ffprobe JSON describing video stream + container format.
PROBE_JSON=$(ffprobe -v quiet -print_format json -show_streams -show_format "$MP4_PATH")

# Parse with jq if available, else fall back to a uv-run python one-liner.
parse() {
  local query="$1"
  if command -v jq >/dev/null 2>&1; then
    printf '%s' "$PROBE_JSON" | jq -r "$query"
  else
    # Map a tiny set of jq queries to Python equivalents.
    printf '%s' "$PROBE_JSON" | uv run python -c "
import json, sys
d = json.load(sys.stdin)
q = '''$query'''
# Supported queries:
#   .streams[] | select(.codec_type==\"video\") | .codec_name
#   .streams[] | select(.codec_type==\"video\") | .pix_fmt
#   .streams[] | select(.codec_type==\"video\") | .width
#   .streams[] | select(.codec_type==\"video\") | .height
#   .format.duration
v = next((s for s in d.get('streams', []) if s.get('codec_type') == 'video'), {})
if q.endswith('.codec_name'):  print(v.get('codec_name', ''))
elif q.endswith('.pix_fmt'):   print(v.get('pix_fmt', ''))
elif q.endswith('.width'):     print(v.get('width', ''))
elif q.endswith('.height'):    print(v.get('height', ''))
elif q == '.format.duration':  print(d.get('format', {}).get('duration', ''))
else:                          sys.exit('unsupported query: ' + q)
"
  fi
}

CODEC=$(parse '.streams[] | select(.codec_type=="video") | .codec_name')
PIX_FMT=$(parse '.streams[] | select(.codec_type=="video") | .pix_fmt')
WIDTH=$(parse '.streams[] | select(.codec_type=="video") | .width')
HEIGHT=$(parse '.streams[] | select(.codec_type=="video") | .height')
DURATION=$(parse '.format.duration')

fail() {
  echo "FAIL ($MP4_PATH): $1" >&2
  exit 1
}

[[ "$CODEC"   == "h264"     ]] || fail "codec_name expected 'h264', got '$CODEC'"
[[ "$PIX_FMT" == "yuv420p"  ]] || fail "pix_fmt expected 'yuv420p', got '$PIX_FMT'"
[[ "$WIDTH"   == "1080"     ]] || fail "width expected 1080, got '$WIDTH'"
[[ "$HEIGHT"  == "1080"     ]] || fail "height expected 1080, got '$HEIGHT'"

# Float comparison via awk: assert 30.0 <= duration <= 45.0.
DUR_OK=$(awk -v d="$DURATION" 'BEGIN { print (d >= 30.0 && d <= 45.0) ? "1" : "0" }')
[[ "$DUR_OK" == "1" ]] || fail "duration expected in [30.0, 45.0]s, got '${DURATION}s'"

echo "OK ffprobe assertions pass: $MP4_PATH (h264/yuv420p/${WIDTH}x${HEIGHT}/${DURATION}s)"
exit 0
