#!/bin/bash
# Runs on the GPU host: start the public HTTPS deployment of the current release.
set -euo pipefail
domain=$1
email=$2
release=$(readlink /srv/cuda-db/candidate) || { echo 'nothing is built yet; run: deploy.sh ship' >&2; exit 1; }
rev=$(basename "$release")
cd "/srv/cuda-db/releases/$rev"
[ -f .validated ] || { echo "release $rev has not passed validation; run: deploy.sh validate" >&2; exit 1; }
sudo test -s /srv/cuda-db/secrets/api_keys.json || { echo 'no API key exists; run: deploy.sh key generate ID' >&2; exit 1; }
# The live release may be this one, so read its demo setting before overwriting.
demo=$(sed -n 's/^CUDA_DB_DEMO_ORIGINS=//p' /srv/cuda-db/app/docker/.env 2>/dev/null || true)
cat > docker/.env <<ENV
CUDA_DB_IMAGE=cuda-db:$rev
CUDA_DB_HOSTNAME=$domain
CUDA_DB_TLS_EMAIL=$email
CUDA_DB_API_KEYS_HOST_FILE=/srv/cuda-db/secrets/api_keys.json
CUDA_DB_MODELS_DIR=/srv/cuda-db/models
CUDA_DB_DEMO_ORIGINS=$demo
ENV
compose() { docker compose -f docker/docker-compose.deploy.yml "$@" </dev/null; }
compose config --quiet
ln -sfn "releases/$rev" /srv/cuda-db/app
compose up -d --no-build || { compose logs --tail 60 inference; exit 1; }
compose ps
