#!/bin/bash
# Runs on the GPU host: check prerequisites, then build one release's image.
set -euo pipefail
rev=$1
cd "/srv/cuda-db/releases/$rev"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
docker compose version
runtimes=$(docker info --format '{{json .Runtimes}}')
[[ $runtimes == *nvidia* ]] || { echo 'NVIDIA Container Toolkit is not configured in Docker' >&2; exit 1; }
docker build --platform linux/amd64 -f docker/Dockerfile \
  --label "org.opencontainers.image.revision=$rev" -t "cuda-db:$rev" . </dev/null
docker image inspect --format 'image {{.Id}}' "cuda-db:$rev"
# "candidate" is the newest build; launch.sh points "app" at what is live.
ln -sfn "releases/$rev" /srv/cuda-db/candidate
