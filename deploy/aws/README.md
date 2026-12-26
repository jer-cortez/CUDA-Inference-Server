# AWS deployment

`deploy.sh` creates one GPU server with CloudFormation, builds the container on
it, checks inference on the real GPU, and then exposes the authenticated API
over HTTPS. The security boundary is described in
[docker/SECURITY.md](../../docker/SECURITY.md).

**Status:** linted, and exercised against simulated AWS, SSH and Docker
commands. It has not yet been run against a real AWS account or GPU.

## Before the first run

1. Create a non-root IAM user with `SignInLocalDevelopmentAccess` and
   `PowerUserAccess`, then sign in:

   ```bash
   aws login --profile cuda-db --region us-east-1
   ```

2. Request at least 4 vCPUs for "Running On-Demand G and VT instances" in
   Service Quotas. The default is 0.
3. Have a domain whose DNS you can edit, the exported files in `models/`, and an
   SSH key at `~/.ssh/id_ed25519` that is loaded in your SSH agent if it has a
   passphrase. The account needs its default VPC.

Docker is not needed on your machine; the image is built on the server.

## Launch

Run from the repository root:

| Step | Command | Notes |
|---|---|---|
| 1 | `deploy/aws/deploy.sh check` | Sign-in, quota and current price. Changes nothing. |
| 2 | `deploy/aws/deploy.sh up` | **Starts billing** after you type `create`. Prints the address. |
| 3 | Add a DNS A record | Point the domain at that address. No AAAA record, no CDN proxy. |
| 4 | `deploy/aws/deploy.sh ship` | Uploads the current *commit* and the model, then builds. |
| 5 | `deploy/aws/deploy.sh validate` | Must pass before launch is allowed. |
| 6 | `deploy/aws/deploy.sh key generate pilot-a` | Saves the token in `~/.config/cuda-db/`. |
| 7 | `deploy/aws/deploy.sh launch DOMAIN EMAIL` | Goes public, then verifies from outside. |
| 8 | `deploy/aws/deploy.sh autostop off` | Only if it should stay up around the clock. |

`validate` checks that startup fails without a model or a GPU, runs the four
model tests, and compares reference outputs at batch sizes 1, 4 and 8. Evidence
goes to `benchmarks/results/`. It does not cover load, a soak test, stopping
with requests in flight, or an EC2 stop/start; see
[AWS benchmarking](../../docs/aws-benchmarking.md) for those.

To release a new version, commit it and repeat `ship`, `validate` and `launch`.
Launching briefly interrupts the API. Avoid validating under live traffic,
because both copies share the GPU.

## Public demo

`deploy/aws/deploy.sh demo https://example.com` lets the page hosted at that
address use the demo without a key; `demo off` stops it. Both restart the API
briefly. Later launches keep the setting. The limits are described in
[docker/SECURITY.md](../../docker/SECURITY.md); check that two visitors on
different networks get separate allowances after turning it on.

## Cost controls

- The server powers off 4 hours after every boot, **including after launch**,
  until you run `autostop HOURS` or `autostop off`.
- `stop` ends compute charges. The disk and public IP keep billing.
- `destroy` ends all charges and permanently deletes the disk, certificates and
  API-key store.
- There is no spending cap. Set an AWS Budgets alert as well.

## Limits

- One server: no failover, and updates cause downtime.
- No monitoring or alerting, and only the demo is rate limited. A key holder can occupy all 16
  request slots.
- SSH is open only to the IP that last ran `up`. Rerun `up` if yours changes.
