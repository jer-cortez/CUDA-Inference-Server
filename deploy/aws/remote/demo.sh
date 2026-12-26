#!/bin/bash
# Runs on the GPU host: turn the public demo of the live release on or off.
set -euo pipefail
origin=$1
[ "$origin" != off ] || origin=
cd /srv/cuda-db/app 2>/dev/null && [ -f docker/.env ] || { echo 'not launched yet; run: deploy.sh launch DOMAIN EMAIL' >&2; exit 1; }
grep -q CUDA_DB_DEMO_ORIGINS docker/docker-compose.deploy.yml \
  || { echo 'the live release has no demo; ship, validate and launch a newer one' >&2; exit 1; }
compose() { docker compose -f docker/docker-compose.deploy.yml "$@" </dev/null; }
cp docker/.env docker/.env.previous
{ grep -v '^CUDA_DB_DEMO_ORIGINS=' docker/.env.previous; echo "CUDA_DB_DEMO_ORIGINS=$origin"; } > docker/.env
# The server refuses to start a demo for a model without labels. That must not
# take the API down with it.
if ! compose up -d --no-build --wait --wait-timeout 180; then
  compose logs --tail 40 inference || true
  mv docker/.env.previous docker/.env
  compose up -d --no-build --wait --wait-timeout 180 \
    || { echo 'the server did not come back; see: deploy.sh logs' >&2; exit 1; }
  echo 'the server did not start with that demo setting; the previous one is back' >&2
  exit 1
fi
rm docker/.env.previous
