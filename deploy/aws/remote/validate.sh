#!/bin/bash
# Runs on the GPU host. Phases let the operator's machine run the reference
# check through an SSH tunnel between "up" and "down".
set -euo pipefail
phase=$1
rev=$2
image="cuda-db:$rev"
cd "/srv/cuda-db/releases/$rev"
export CUDA_DB_MODELS_DIR=/srv/cuda-db/models
compose() { docker compose -p cuda-db-validate -f docker/docker-compose.yml "$@" </dev/null; }

must_fail() {
  local label=$1 log status=0
  shift
  log=$(mktemp)
  timeout --kill-after=10 120 docker run --rm --name cuda-db-must-fail "$@" </dev/null >"$log" 2>&1 || status=$?
  docker rm -f cuda-db-must-fail >/dev/null 2>&1 || true
  tail -n 3 "$log"
  rm -f "$log"
  # 124/137: still running at the limit. 125-127: Docker itself failed.
  case $status in
    0|124|125|126|127|137) echo "FAIL: $label (exit $status)" >&2; exit 1 ;;
    *) echo "PASS: $label refused to start (exit $status)" ;;
  esac
}

case $phase in
  static)
    must_fail 'missing model' --gpus all "$image"
    must_fail 'no GPU access' --runtime runc -v /srv/cuda-db/models:/models:ro "$image"
    docker run --rm --gpus all --entrypoint sh \
      -v /srv/cuda-db/models:/models:ro -v "$PWD/tests:/tests:ro" "$image" -c '
        python -m pip install -q --no-cache-dir --constraint /opt/cuda-db/requirements-runtime.txt \
          --target /tmp/test-deps pytest==8.3.5 pytest-asyncio==0.26.0 httpx==0.28.1 &&
        PYTHONPATH=/tmp/test-deps python -m pytest --asyncio-mode=auto -p no:cacheprovider \
          -q -rs /tests/integration/test_onnx_model.py' </dev/null | tee /tmp/cuda-db-model-tests.log
    if grep -q 'skipped' /tmp/cuda-db-model-tests.log; then
      echo 'FAIL: GPU model tests were skipped' >&2; exit 1
    fi
    ;;
  up)
    docker tag "$image" cuda-db:gpu-local
    export CUDA_DB_MAX_BATCH_SIZE=$3 CUDA_DB_MAX_WAIT_MS=$4
    compose up -d --no-build --force-recreate --wait --wait-timeout 180 \
      || { compose logs --tail 60; exit 1; }
    ;;
  gpu) nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv ;;
  down) compose down ;;
  pass) date -u +%FT%TZ > .validated ;;
  *) echo "unknown phase $phase" >&2; exit 2 ;;
esac
