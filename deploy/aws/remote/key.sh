#!/bin/bash
# Runs on the GPU host. For "generate", stdout carries only the one-time token.
set -euo pipefail
action=$1
key_id=$2
store=/srv/cuda-db/secrets/api_keys.json
release=$(readlink /srv/cuda-db/app || readlink /srv/cuda-db/candidate) \
  || { echo 'nothing is built yet; run: deploy.sh ship' >&2; exit 1; }
image="cuda-db:$(basename "$release")"
if [ "$action" = revoke ]; then
  count=$(sudo python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["keys"]))' "$store")
  [ "$count" -gt 1 ] || { echo 'refusing to revoke the last key; generate a replacement first' >&2; exit 1; }
fi
docker run --rm --network none --read-only --user 10001:10001 \
  --cap-drop ALL --security-opt no-new-privileges --entrypoint python \
  --mount type=bind,source=/srv/cuda-db/secrets,target=/keys \
  "$image" -m cuda_db.security.keys "$action" --key-id "$key_id" --store /keys/api_keys.json </dev/null
sudo chmod 0400 "$store"
# Keys load once at startup and the store inode changed, so recreate the service.
[ -e /srv/cuda-db/app ] || exit 0
cd -P /srv/cuda-db/app
if [ -n "$(docker compose -f docker/docker-compose.deploy.yml ps -q inference </dev/null)" ]; then
  docker compose -f docker/docker-compose.deploy.yml up -d --no-deps --no-build \
    --force-recreate --wait --wait-timeout 180 inference </dev/null >&2
fi
