#!/usr/bin/env bash
# Load test of the service container limited to the pilot VM size (2 vCPU, 4 GB).
# Mock LLM, so no provider quota is spent. Results go to loadtest/out/vm2_*.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE=feedback-assistant:0.2.0
PORT=8131
OUT=loadtest/out
PY=${PY:-.venv/bin/python}

docker build -q -t "$IMAGE" . >/dev/null

start() {  # start WORKERS QUEUE_MAX
  docker rm -f fa_load >/dev/null 2>&1 || true
  docker run -d --name fa_load --cpus 2 --memory 4g -p 127.0.0.1:$PORT:8000 \
    -e LLM_BACKEND=mock -e WORKERS="$1" -e QUEUE_MAX="$2" "$IMAGE" >/dev/null
  for _ in $(seq 30); do curl -sf "http://127.0.0.1:$PORT/ready" >/dev/null && return; sleep 1; done
  echo "service did not start" >&2; exit 1
}

URL=http://127.0.0.1:$PORT

start 8 200
: > "$OUT/vm2_health_ab.txt"
for c in 10 50 100; do
  ab -q -n 8000 -c "$c" "$URL/health" >> "$OUT/vm2_health_ab.txt"
  sleep 30  # macOS: let ephemeral ports free up between runs
done
$PY loadtest/run_load.py --url $URL --scenario closed --levels 1,4,8,16,32,64 --duration 30 \
  --note "docker --cpus 2 --memory 4g, mock LLM, 8 workers" --out "$OUT/vm2_closed_w8.json"

start 8 200
$PY loadtest/run_load.py --url $URL --scenario open --levels 0.5,1,2,3,4 --duration 30 \
  --note "docker --cpus 2 --memory 4g, mock LLM, 8 workers" --out "$OUT/vm2_open_w8.json"

start 16 200
$PY loadtest/run_load.py --url $URL --scenario open --levels 0.5,1,2,3,4 --duration 30 \
  --note "docker --cpus 2 --memory 4g, mock LLM, 16 workers" --out "$OUT/vm2_open_w16.json"

start 8 20
$PY loadtest/run_load.py --url $URL --scenario open --levels 4 --duration 30 \
  --note "docker --cpus 2 --memory 4g, mock LLM, 8 workers, queue 20: backpressure" \
  --out "$OUT/vm2_open_w8_q20.json"

docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' fa_load
docker rm -f fa_load >/dev/null
