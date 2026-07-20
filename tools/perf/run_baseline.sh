#!/usr/bin/env bash
set -euo pipefail

root="${1:-/workspace/data/perf/real-home-outside}"
results="${2:-/workspace/data/perf/results}"
binary="${PJSK_VIEWER_NATIVE_RENDERER:-/workspace/native-renderer/target/perf/pjsk-mysekai-raster}"
render_size="${PERF_RENDER_SIZE:-720}"
output_size="${PERF_OUTPUT_SIZE:-720}"
fps="${PERF_FPS:-25}"
duration_ms="${PERF_DURATION_MS:-6000}"
tilt_deg="${PERF_TILT_DEG:-50}"

mkdir -p "$results"

scene="${PERF_SCENE:-$root/native_scene.json}"
outer_scene="${PERF_OUTER_SCENE:-$root/outer/native_scene.json}"
if [[ ! -f "$scene" || ! -f "$outer_scene" ]]; then
  printf 'prepare the sanitized real fixture first and set PERF_SCENE/PERF_OUTER_SCENE\n' >&2
  exit 2
fi

common=(
  --scene "$scene"
  --render-size "$render_size"
  --output-size "$output_size"
  --fps "$fps"
  --duration-ms "$duration_ms"
  --tilt-deg "$tilt_deg"
  --two-frame-pipeline true
  --outer-scene "$outer_scene"
  --outer-cache-dir "$root/outer-cache-${render_size}-${fps}-${duration_ms}"
)

"$binary" \
  "${common[@]}" \
  --output "$results/prewarm-unused.gif" \
  --prewarm-outer

/usr/bin/time -v -o "$results/time.txt" \
  "$binary" \
  "${common[@]}" \
  --output "$results/baseline.gif" \
  --telemetry-json "$results/telemetry.json"

sha256sum "$results/baseline.gif" > "$results/output.sha256"

events="task-clock,cycles,instructions,branches,branch-misses,cache-references,cache-misses"
set +e
perf stat -x, -e "$events" -o "$results/perf-stat.csv" -- \
  "$binary" \
  "${common[@]}" \
  --output "$results/perf.gif" \
  --telemetry-json "$results/perf-telemetry.json"
perf_status=$?
set -e

if [[ $perf_status -eq 0 ]]; then
  sha256sum "$results/perf.gif" >> "$results/output.sha256"
  cmp "$results/baseline.gif" "$results/perf.gif"
else
  printf 'perf stat unavailable (exit %d); use Callgrind or run with PERFMON access\n' \
    "$perf_status" > "$results/perf-unavailable.txt"
fi

printf 'results=%s\n' "$results"
