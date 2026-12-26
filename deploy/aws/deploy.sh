#!/bin/bash
# Provision and operate the single-host GPU API on AWS. See README.md.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
export AWS_PROFILE=${AWS_PROFILE:-cuda-db} AWS_REGION=${AWS_REGION:-us-east-1} AWS_PAGER=""
stack=${CUDA_DB_STACK:-cuda-db}
instance_type=${CUDA_DB_INSTANCE_TYPE:-g4dn.xlarge}
ssh_key=${CUDA_DB_SSH_KEY:-$HOME/.ssh/id_ed25519}
python=${CUDA_DB_PYTHON:-$repo/.venv/bin/python}
state=${CUDA_DB_STATE_DIR:-$HOME/.config/cuda-db}
ami_parameter=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id

usage() {
  cat <<'TEXT'
Usage: deploy/aws/deploy.sh COMMAND

  check                     Show sign-in, GPU quota and price; changes nothing
  up [--yes]                Create or update the server (STARTS BILLING)
  status                    Show server state and address
  ship                      Upload committed code and model, build the image
  validate                  Run the GPU correctness checks
  key generate|revoke ID    Manage API keys; new tokens are saved, not printed
  launch DOMAIN EMAIL       Start public HTTPS, then verify it
  demo ORIGIN|off           Let one website use the keyless demo, or stop it
  verify                    Check the live API from this machine
  autostop HOURS|off        Change the automatic power-off (1-24, or off)
  logs                      Show recent service logs
  stop | start              Stop or start the server (disk and IP still bill)
  destroy                   Permanently delete the server and its disk

Environment: AWS_PROFILE, AWS_REGION, CUDA_DB_STACK, CUDA_DB_INSTANCE_TYPE,
CUDA_DB_AZ, CUDA_DB_SSH_KEY, CUDA_DB_PYTHON, CUDA_DB_STATE_DIR
TEXT
}
die() { echo "error: $*" >&2; exit 1; }
say() { echo "==> $*"; }

signed_in() {
  aws sts get-caller-identity --query Arn --output text 2>/dev/null \
    || die "not signed in to AWS; run: aws login --profile $AWS_PROFILE --region $AWS_REGION"
}
# Only "does not exist" means absent; any other failure must not look like it.
stack_exists() {
  local result
  if result=$(aws cloudformation describe-stacks --stack-name "$stack" 2>&1); then return 0; fi
  case $result in *"does not exist"*) return 1 ;; *) die "could not query AWS: $result" ;; esac
}
output() {
  aws cloudformation describe-stacks --stack-name "$stack" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}
quota() {
  aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
    --query Quota.Value --output text
}
hourly_price() {
  aws pricing get-products --region us-east-1 --service-code AmazonEC2 --output json --filters \
    "Type=TERM_MATCH,Field=instanceType,Value=$instance_type" \
    "Type=TERM_MATCH,Field=regionCode,Value=$AWS_REGION" \
    Type=TERM_MATCH,Field=operatingSystem,Value=Linux \
    Type=TERM_MATCH,Field=tenancy,Value=Shared \
    Type=TERM_MATCH,Field=preInstalledSw,Value=NA \
    Type=TERM_MATCH,Field=capacitystatus,Value=Used 2>/dev/null | python3 -c '
import json, sys
prices = {float(d["pricePerUnit"]["USD"])
          for item in json.load(sys.stdin)["PriceList"]
          for term in json.loads(item)["terms"]["OnDemand"].values()
          for d in term["priceDimensions"].values()}
prices.discard(0.0)
if len(prices) != 1: sys.exit(1)
print(f"{prices.pop():.4f}")' 2>/dev/null || echo unknown
}

connect() {
  signed_in >/dev/null
  stack_exists || die "no server exists; run: deploy.sh up"
  instance=$(output InstanceId)
  address=$(output PublicIp)
  known_hosts=$state/$instance.known_hosts
  mkdir -p "$state"; chmod 700 "$state"
  if [ ! -s "$known_hosts" ]; then
    say "Reading SSH host keys from the AWS console log (can take a few minutes)"
    local tries=0 keys="" key
    while [ -z "$keys" ]; do
      keys=$(aws ec2 get-console-output --instance-id "$instance" --latest --output text --query Output 2>/dev/null \
        | sed -n '/BEGIN SSH HOST KEY KEYS/,/END SSH HOST KEY KEYS/p' \
        | grep -oE '(ssh-ed25519|ecdsa-sha2-nistp256) [A-Za-z0-9+/=]+' | sort -u || true)
      [ -n "$keys" ] && break
      tries=$((tries + 1))
      [ "$tries" -lt 40 ] || die "host keys never appeared in the console log; not connecting unverified"
      sleep 10
    done
    # Keyed by instance ID, so a replaced server can never inherit old trust.
    while read -r key; do echo "$instance $key"; done <<< "$keys" > "$known_hosts"
  fi
  ssh_options=(-i "$ssh_key" -o BatchMode=yes -o StrictHostKeyChecking=yes
    -o "UserKnownHostsFile=$known_hosts" -o "HostKeyAlias=$instance"
    -o ConnectTimeout=10 -o ServerAliveInterval=30)
}
# shellcheck disable=SC2029  # client-side expansion is intended
on_host() { ssh "${ssh_options[@]}" "ubuntu@$address" "$@"; }
# Arguments are restricted to simple validated words, so they survive ssh's re-parsing.
run_remote() { local script=$1; shift; on_host bash -s -- "$@" < "$here/remote/$script.sh"; }
wait_for_ssh() {
  local tries=0
  until on_host true 2>/dev/null; do
    tries=$((tries + 1))
    [ "$tries" -lt 30 ] || die "SSH is unreachable; if your IP changed, rerun: deploy.sh up"
    sleep 10
  done
}
candidate_release() {
  local rev
  rev=$(on_host readlink /srv/cuda-db/candidate) || die "nothing is built yet; run: deploy.sh ship"
  basename "$rev"
}

cmd_check() {
  local limit identity
  identity=$(signed_in)
  say "Signed in as $identity"
  limit=$(quota) || die "could not read the GPU quota"
  echo "G/VT On-Demand quota: $limit vCPUs ($instance_type needs 4)"
  echo "$instance_type in $AWS_REGION: \$$(hourly_price)/hour, plus disk and public IP"
  if stack_exists; then echo "Server: exists"; else echo "Server: none"; fi
  awk -v q="$limit" 'BEGIN { exit !(q >= 4) }' || die "GPU quota is too low; request an increase in Service Quotas"
}

cmd_up() {
  local ip zone ami price answer
  signed_in >/dev/null
  [ -f "$ssh_key.pub" ] || die "missing SSH public key $ssh_key.pub"
  ip=$(curl -fsS --max-time 10 https://checkip.amazonaws.com) || die "could not determine this machine's IP"
  local parameters=("AdminCidr=$ip/32")
  if stack_exists; then
    case $(aws cloudformation describe-stacks --stack-name "$stack" --query 'Stacks[0].StackStatus' --output text) in
      ROLLBACK_COMPLETE|ROLLBACK_FAILED|DELETE_FAILED) die "an earlier create failed; run deploy.sh destroy, then up" ;;
    esac
    say "Updating SSH access for $ip (server size and image are left unchanged)"
  else
    cmd_check
    zone=${CUDA_DB_AZ:-$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
      --filters "Name=instance-type,Values=$instance_type" \
      --query 'sort(InstanceTypeOfferings[].Location)[0]' --output text)}
    [ -n "$zone" ] && [ "$zone" != None ] || die "$instance_type is not offered in $AWS_REGION"
    ami=$(aws ssm get-parameter --name "$ami_parameter" --query Parameter.Value --output text)
    price=$(hourly_price)
    echo "About to create: $instance_type in $zone, 120 GiB disk, public IP, image $ami"
    echo "Compute cost while running: \$$price/hour. It powers off 4 hours after each boot until you change that."
    if [ "${1:-}" != --yes ]; then
      read -r -p "Type 'create' to start billing: " answer
      [ "$answer" = create ] || die "cancelled"
    fi
    parameters+=("InstanceType=$instance_type" "AmiId=$ami" "AvailabilityZone=$zone"
      "SshPublicKey=$(cut -d' ' -f1,2 "$ssh_key.pub")")
  fi
  aws cloudformation deploy --stack-name "$stack" --template-file "$here/stack.yaml" \
    --no-fail-on-empty-changeset --tags Project=cuda-db --parameter-overrides "${parameters[@]}"
  connect
  wait_for_ssh
  say "Server ready at $address. Point your domain's A record there, with no AAAA record."
}

cmd_status() {
  signed_in >/dev/null
  if ! stack_exists; then echo "No server exists."; return; fi
  echo "Address: $(output PublicIp)"
  aws ec2 describe-instances --instance-ids "$(output InstanceId)" --output table \
    --query 'Reservations[0].Instances[0].{State:State.Name,Type:InstanceType,Launched:LaunchTime,Zone:Placement.AvailabilityZone}'
}

cmd_ship() {
  local rev files="resnet50.onnx resnet50.manifest.json resnet50.reference.npz" sums
  cd "$repo"
  rev=$(git rev-parse --short=12 HEAD)
  [ -z "$(git status --porcelain -- CMakeLists.txt pyproject.toml cmake cpp python docker tests)" ] \
    || echo "warning: uncommitted changes are NOT included; shipping commit $rev" >&2
  # shellcheck disable=SC2086
  sums=$(cd models && shasum -a 256 $files) || die "model files are missing; see models/README.md"
  connect; wait_for_ssh
  # Non-zero can mean a harmless warning; build.sh checks what matters.
  on_host cloud-init status --wait || true
  say "Uploading commit $rev"
  git archive HEAD CMakeLists.txt pyproject.toml README.md .dockerignore cmake cpp python docker tests \
    | on_host "mkdir -p /srv/cuda-db/releases/$rev && tar -xf - -C /srv/cuda-db/releases/$rev"
  if echo "$sums" | on_host 'cd /srv/cuda-db/models && sha256sum --check --status' 2>/dev/null; then
    say "Model already present and matching"
  else
    say "Uploading model"
    # shellcheck disable=SC2086
    COPYFILE_DISABLE=1 tar -cf - -C models $files \
      | on_host 'tar -xf - --no-same-owner -C /srv/cuda-db/models && chmod 0644 /srv/cuda-db/models/*'
    echo "$sums" | on_host 'cd /srv/cuda-db/models && sha256sum --check'
  fi
  say "Building the image on the server"
  run_remote build "$rev"
}

cmd_validate() {
  local evidence port=18000 batch wait_ms
  # Global because the EXIT trap runs after this function has returned.
  tunnel="" rev=""
  connect; wait_for_ssh
  rev=$(candidate_release)
  evidence=$repo/benchmarks/results/gpu-validation-$rev-$(date -u +%Y%m%dT%H%M%SZ).log
  # shellcheck disable=SC2329  # invoked by the trap
  cleanup() { [ -z "$tunnel" ] || kill "$tunnel" 2>/dev/null || true; run_remote validate down "$rev" >/dev/null 2>&1 || true; }
  trap cleanup EXIT
  say "Failure-mode and installed-wheel tests"
  run_remote validate static "$rev" 2>&1 | tee "$evidence"
  ssh -n "${ssh_options[@]}" -o ExitOnForwardFailure=yes -N -L "127.0.0.1:$port:127.0.0.1:8000" "ubuntu@$address" &
  tunnel=$!
  for batch in 1 4 8; do
    wait_ms=5; [ "$batch" != 1 ] || wait_ms=0
    say "Reference check at batch size $batch"
    {
      run_remote validate up "$rev" "$batch" "$wait_ms"
      kill -0 "$tunnel" || die "SSH tunnel failed; is local port $port in use?"
      "$python" -B "$repo/docker/smoke_test.py" --models "$repo/models" --url "http://127.0.0.1:$port"
      run_remote validate gpu "$rev"
    } 2>&1 | tee -a "$evidence"
  done
  run_remote validate pass "$rev"
  say "PASS. Evidence: $evidence"
}

cmd_key() {
  local action=${1:-} id=${2:-} token_file
  case $action in generate|revoke) ;; *) die "use: key generate|revoke ID" ;; esac
  [[ $id =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die "key ID must be letters, digits, - or _"
  connect
  token_file=$state/$id.token
  if [ "$action" = revoke ]; then
    run_remote key revoke "$id"
    rm -f "$token_file"
    say "Revoked $id"
    return
  fi
  [ ! -e "$token_file" ] || die "$token_file already exists"
  if ! (umask 077; run_remote key generate "$id" > "$token_file"); then
    # A failure after generation (such as a restart) must not lose the token.
    [ -s "$token_file" ] || rm -f "$token_file"
    die "key generation did not finish cleanly; check: deploy.sh logs"
  fi
  say "Token saved to $token_file (readable only by you). Copy it to a password manager."
}

cmd_launch() {
  local domain=${1:-} email=${2:-}
  [[ $domain =~ ^([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$ ]] || die "use: launch DOMAIN EMAIL"
  [[ $email =~ ^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$ ]] || die "use: launch DOMAIN EMAIL"
  connect
  # Repeated certificate attempts against wrong DNS can hit issuance rate limits.
  [ "$(dig +short A "$domain" | grep -E '^[0-9.]+$' | sort -u)" = "$address" ] \
    || die "$domain does not resolve to exactly $address yet"
  [ -z "$(dig +short AAAA "$domain" | grep : || true)" ] || die "remove the AAAA record for $domain"
  run_remote launch "$domain" "$email"
  cmd_verify
}

cmd_demo() {
  local origin=${1:-}
  [ "$origin" = off ] || [[ $origin =~ ^https://([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$ ]] \
    || die "use: demo https://example.com|off (no path or trailing slash)"
  connect
  say "Restarting the API with the new demo setting (interrupts it briefly)"
  run_remote demo "$origin"
  cmd_verify
}

http_status() { curl -s -o /dev/null --max-time 15 -w '%{http_code}' "$@" || true; }
expect() {
  [ "$2" = "$3" ] || die "$1: expected $2, got $3"
  echo "PASS: $1 ($3)"
}
cmd_verify() {
  local domain url demo token_file="" file tries=0 command_file ca port
  connect
  domain=$(on_host "sed -n 's/^CUDA_DB_HOSTNAME=//p' /srv/cuda-db/app/docker/.env") || die "not launched yet"
  url=https://$domain
  say "Waiting for HTTPS at $url"
  until [ "$(http_status "$url/healthz")" = 404 ]; do
    tries=$((tries + 1))
    [ "$tries" -lt 24 ] || die "HTTPS did not come up; see: deploy.sh logs"
    sleep 5
  done
  expect "health is private" 404 "$(http_status "$url/healthz")"
  expect "docs are private" 404 "$(http_status "$url/docs")"
  expect "missing key is rejected" 401 "$(http_status -X POST --data-binary x "$url/predict/raw")"
  expect "wrong key is rejected" 401 "$(http_status -X POST -H 'Authorization: Bearer nobody.invalid' --data-binary x "$url/predict/raw")"
  demo=$(on_host "sed -n 's/^CUDA_DB_DEMO_ORIGINS=//p' /srv/cuda-db/app/docker/.env")
  if [ -n "$demo" ]; then
    expect "demo is on for $demo" 200 "$(http_status -H "Origin: $demo" "$url/demo/status")"
    expect "demo refuses other websites" 403 "$(http_status -H 'Origin: https://other.invalid' "$url/demo/status")"
  else
    expect "demo is off" 404 "$(http_status "$url/demo/status")"
  fi
  for port in 80 8000; do
    if nc -z -G 5 "$address" "$port" >/dev/null 2>&1; then die "port $port is publicly reachable"; fi
    echo "PASS: port $port is closed"
  done
  for file in "$state"/*.token; do [ ! -s "$file" ] || token_file=$file; done
  [ -n "$token_file" ] || die "no saved token to test with; run: deploy.sh key generate ID"
  command_file=$(mktemp)
  python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' ssh "${ssh_options[@]}" "ubuntu@$address" \
    python3 /srv/cuda-db/app/docker/private_diagnostics.py > "$command_file"
  # python.org builds on macOS may have no default CA bundle.
  ca=$("$python" -c 'import certifi; print(certifi.where())')
  "$python" -B "$repo/docker/smoke_test.py" --models "$repo/models" --url "$url" \
    --token-file "$token_file" --ca-file "$ca" --diagnostics-command-file "$command_file" \
    || { rm -f "$command_file"; die "live reference check failed"; }
  rm -f "$command_file"
  say "API is live at $url"
}

cmd_autostop() {
  local hours=${1:-}
  if [ "$hours" = off ]; then
    connect
    on_host sudo systemctl disable --now cuda-db-autostop.timer
    say "Automatic power-off disabled. The server now bills until you stop it."
    return
  fi
  [[ $hours =~ ^([1-9]|1[0-9]|2[0-4])$ ]] || die "use: autostop HOURS|off (1-24)"
  connect
  on_host "sudo sed -i 's/^OnBootSec=.*/OnBootSec=${hours}h/' /etc/systemd/system/cuda-db-autostop.timer && sudo systemctl daemon-reload && sudo systemctl enable cuda-db-autostop.timer && sudo systemctl restart cuda-db-autostop.timer"
  say "Powers off $hours hours after each boot (immediately if already past that)."
}

cmd_logs() {
  connect
  on_host 'cd /srv/cuda-db/app && docker compose -f docker/docker-compose.deploy.yml logs --tail 100 inference caddy'
}

cmd_power() {
  local id
  signed_in >/dev/null
  stack_exists || die "no server exists"
  id=$(output InstanceId)
  if [ "$1" = stop ]; then
    aws ec2 stop-instances --instance-ids "$id" >/dev/null
    aws ec2 wait instance-stopped --instance-ids "$id"
    say "Stopped. Disk and public IP still bill; use destroy to end all charges."
  else
    aws ec2 start-instances --instance-ids "$id" >/dev/null
    aws ec2 wait instance-status-ok --instance-ids "$id"
    say "Started. A launched API comes back by itself; confirm with: deploy.sh verify"
  fi
}

cmd_destroy() {
  local answer
  signed_in >/dev/null
  stack_exists || die "no server exists"
  echo "This permanently deletes $(output InstanceId), its disk, certificates, API-key store and address $(output PublicIp)."
  read -r -p "Type the stack name ($stack) to delete it: " answer
  [ "$answer" = "$stack" ] || die "cancelled"
  aws cloudformation delete-stack --stack-name "$stack"
  aws cloudformation wait stack-delete-complete --stack-name "$stack"
  say "Deleted. Remove the DNS record too, since AWS may give the address to someone else."
}

command=${1:-help}
[ $# -eq 0 ] || shift
case $command in
  check|up|status|ship|validate|key|launch|demo|verify|autostop|logs|destroy) "cmd_$command" "$@" ;;
  stop|start) cmd_power "$command" ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
