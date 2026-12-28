# Running the MCP server on an internal server

The MCP server runs as one long-lived process on the same server as LibreChat. It does no ML
work itself: it receives tool calls from LibreChat, starts SageMaker jobs, and runs the status
poller that moves each experiment to its next stage. All heavy compute runs on SageMaker.

## What the platform engineer provides

| Item | Goes into |
|---|---|
| S3 artifact bucket (+ prefix) | `ML_FACTORY_ARTIFACT_ROOT` |
| SageMaker job role ARN (`infra/iam/sagemaker_job_*`) | `ML_FACTORY_SAGEMAKER_EXECUTION_ROLE_ARN` |
| Stage image pushed to ECR, **by digest** | `ML_FACTORY_STAGE_IMAGE_URI` |
| Control-plane role ARN (`infra/iam/control_plane_*`) | `ML_FACTORY_AWS_ROLE_ARN` |
| Base credentials on the server, allowed only `sts:AssumeRole` on that role | AWS profile or credentials file |
| HTTPS proxy, if outbound traffic needs one | `ML_FACTORY_HTTPS_PROXY` |
| Outbound HTTPS from the server to STS, S3, SageMaker, CloudWatch Logs (+ Bedrock) | firewall |
| Region, S3 encryption choice, VPC subnets/security groups for jobs (if any) | see the env example |

## Install (Linux)

``bash
sudo useradd --system --home /opt/ml-factory mlfactory
sudo git clone <repo> /opt/ml-factory && cd /opt/ml-factory
sudo python3 -m venv .venv
sudo .venv/bin/python -m pip install ".[backend,mcp]"
sudo mkdir -p /etc/ml-factory
sudo cp infra/server/ml-factory.env.example /etc/ml-factory/ml-factory.env   # then edit it
sudo chown -R mlfactory:mlfactory /opt/ml-factory /etc/ml-factory
sudo chmod 600 /etc/ml-factory/ml-factory.env
sudo cp infra/server/ml-factory-mcp.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now ml-factory-mcp
``

The server needs Python 3.14 (the version the stage image and `pyproject.toml` target).

## Check it

``bash
curl http://localhost:8000/health
``

`"status": "ok"` with an empty `configuration_problems` list means it is ready. If a required
setting is missing or invalid, the service does not start: `journalctl -u ml-factory-mcp` shows
"Configuration is incomplete: ..." listing exactly what to fix. Then add the `mcpServers` block
from `infra/librechat/librechat.mcp.example.yaml` to `librechat.yaml` with
`url: "http://localhost:8000/sse"` and reload LibreChat.

## Operating notes

- Run **one** instance per artifact root. The poller is not safe to run twice; any second
  instance must set `ML_FACTORY_STATUS_POLL_INTERVAL_SECONDS=0`.
- A restart is safe: on startup the poller rescans S3 for running executions and resumes them.
- Upgrading the engine means a new stage image: update `ML_FACTORY_STAGE_IMAGE_URI` to the new
  digest and `systemctl restart ml-factory-mcp`. Upgrading the server code is `git pull`,
  reinstall, restart.
- On Windows, run the same command (`.venv\Scripts\python -m mcp_server.app`) as a service with
  a service wrapper such as NSSM, with the same environment variables.

## Docker with an SSO login (pilot)

`docker-compose.yml` runs the app as your own host user and mounts your AWS login:

- `~/.aws/config` read-only (the profile named by `ML_FACTORY_AWS_PROFILE`);
- `~/.aws/sso` writable, because the AWS SDK renews the token's short-lived part about every hour
  and writes it back to `~/.aws/sso/cache`. A read-only mount fails with
  `Read-only file system: '/home/app/.aws/sso/cache/...tmp'` (or `/root/...` on older setups).

Once, in the project folder on the server (`.env` is git-ignored):

``bash
echo "HOST_UID=$(id -u)" >> .env
echo "HOST_GID=$(id -g)" >> .env
``

Running as your user keeps the token files owned by you, so your own `aws` command can still read
and renew them. A new `aws sso login --profile <name> --use-device-code` is needed only when the
SSO session itself ends. For a server that stays up, use a role instead (`ML_FACTORY_AWS_ROLE_ARN`).

## Stage image (what the SageMaker jobs run)

Every job starts `python -m jobs.<stage>.main`, so the job image must contain this project's
`jobs/` and `ml_engine/`. The stock AWS XGBoost image does not, so build `container/Dockerfile` and
push it to ECR. The job role (`infra/iam/sagemaker_job_policy.json`) may pull only the repository
named in `${ECR_REPOSITORY_ARN}`; the commands below use `ml-factory-stage`.

From the repository root on a machine with Docker and an AWS login:

``bash
ACCOUNT=$(aws sts get-caller-identity --profile canvas --query Account --output text)
REGION=us-east-1
REPO=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/ml-factory-stage

aws ecr create-repository --repository-name ml-factory-stage --region $REGION --profile canvas \
  --image-scanning-configuration scanOnPush=true || true   # "already exists" is fine
aws ecr get-login-password --region $REGION --profile canvas \
  | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.$REGION.amazonaws.com

docker build -f container/Dockerfile \
  --build-arg http_proxy=$http_proxy --build-arg https_proxy=$https_proxy \
  -t $REPO:latest .
docker push $REPO:latest

aws ecr describe-images --repository-name ml-factory-stage --region $REGION --profile canvas \
  --image-ids imageTag=latest --query 'imageDetails[0].imageDigest' --output text
``

Put the digest in `.env.docker`, then `docker compose up -d`:

``
ML_FACTORY_STAGE_IMAGE_URI=<ACCOUNT>.dkr.ecr.us-east-1.amazonaws.com/ml-factory-stage@sha256:<DIGEST>
``

Rebuild and push after any change to `jobs/` or `ml_engine/`, and update the digest.

## Upload inbox expiry (S3 lifecycle)

Rule `ml-factory-expire-upload-inbox` deletes files under `ml-factory-smoke/ml-factory/uploads/` in `mlf-857753985214-artifacts` after 30 days, and aborts incomplete multipart uploads after 7 days. It only touches that prefix. Experiments keep their own dataset copy, so they are not affected.

Apply (replaces the whole bucket lifecycle config, so merge with existing rules and replace only this ID):

``
boto3 s3.get_bucket_lifecycle_configuration -> drop rule with this ID -> append rule from infra/s3/uploads_lifecycle.json -> put_bucket_lifecycle_configuration
``

Undo: do the same merge but only drop the rule with ID `ml-factory-expire-upload-inbox`, keeping other rules (`delete_bucket_lifecycle` only if it is the last rule). Files already expired cannot be restored.


## Live team (lead, workers, reviewer, critic)

Off by default. A lead chat session may start 2-3 worker agents that run in parallel (for example one per model family) and then an independent reviewer that checks the workers' claims against their tool results. Each member is its own session; paid steps of every member ask for approval, and `start_workers` and `start_review` always do.

Settings (all in `infra/server/ml-factory.env.example`): `ML_FACTORY_AGENT_STREAM`, `..._STREAM_MAX_CLIENTS` (live replies) and `ML_FACTORY_AGENT_TEAM_ENABLED`, `..._TEAM_MAX_WORKERS`, `..._TEAM_MODEL_IDS`, `..._TEAM_AUTO_WAKE`, `..._TEAM_MAX_ACTIVE_AGENTS`. With auto wake off the lead waits for you when the team stops: use Continue in the page. The team keeps at least one runner thread free for other users.

IAM (`infra/iam/control_plane_policy.json`): add `bedrock:InvokeModelWithResponseStream` next to `bedrock:InvokeModel`, and one model ARN per extra model family listed in `ML_FACTORY_AGENT_TEAM_MODEL_IDS`. Without the streaming action the client falls back to plain Converse and the page polls. A model without its ARN fails that member with a credentials error.

Per-role models: `ML_FACTORY_AGENT_LEAD_MODEL_ID` (applies to every agent session, also ones without a team; workers, reviewer and critic never use it), `..._WORKER_MODEL_IDS` (comma list, at most 6, replaces `..._TEAM_MODEL_IDS` as the worker pool), `..._REVIEWER_MODEL_ID` and `..._CRITIC_MODEL_ID`. Empty keeps the default pick. The reviewer and critic cards show the model used and `same_model` (shared family with an author). IAM: the server role needs `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` on the ARN of every model id listed in these settings.

Modes: members (workers and reviewer) are always Supervised, so every paid step of a member needs a card, even when the lead is in Autopilot. The lead follows its own mode: in Autopilot it keeps today's behaviour and may run its own paid steps within its grant, as in any session (owner decision). `start_workers` and `start_review` always need a card.

Rollback risk: `Session` forbids unknown fields, so code from before this change cannot read a session that has `team`. Before rolling back, finish or cancel every team session (set `ML_FACTORY_AGENT_TEAM_ENABLED=false` first; the sessions stay readable by the new code).

Critic (advisory): when the lead tries its final answer and the review step is done or declined, the engine asks for a Critic (`start_critic`, a card in every mode that shows the model id and `same_model`). It gets a packet built by code from engine results (a fixed checklist: leakage screen, baseline, split and held-out metric, metric fit, fair comparison, unverified numbers), never storage URIs, rows, credentials or anyone's reasoning text. It argues against the pick; it never blocks, approves or changes anything. Its concerns and strongest objection are added to the final answer notes. Turn it off with `ML_FACTORY_AGENT_TEAM_CRITIC=false`. Rollback: a session with a critic also holds new `team` fields (`critic_state`, `critique`), so the same rollback rule applies; the critic setting alone changes nothing already stored.

Plan critic (can block, default off): `ML_FACTORY_AGENT_TEAM_PLAN_CRITIC=true` (needs `ML_FACTORY_AGENT_TEAM_ENABLED` and `ML_FACTORY_AGENT_TEAM_CRITIC`). When the lead calls `start_workers`, the engine first runs one plan critic (once per team, no card, same model pick as the critic). Its packet holds only the plan: worker labels and briefs, the lead's optional `plan` field of `start_workers` (goal, leakage, split, metric, baseline, comparison), and engine facts already known (leakage findings, EDA), all scrubbed; checklist: leakage_risk, split, metric, baseline_planned, fair_comparison; an item with nothing in the plan reads no_evidence. Numbers are not judged. All items ok or no_evidence: the normal worker card shows the result. Any concern: the card becomes a 'Critic objects' card that shows the concerns and the strongest objection; the owner approves anyway or declines (the lead is told and revises). The card needs the owner in every mode. If the critic fails or never finishes, the card says so and nothing is held. Its model turns count in the team's shared ledger and limits. The end-stage critic is unchanged. Rollback: new `team` fields (`plan_critic_state`, `plan_critic_id`, `plan_critique`, `critic_stage`), same rule as above.

Not recovered on restart: a member left running by a crashed process stays `running` and the lead keeps waiting. Resume that member (`POST /api/agent/sessions/<lead>/resume?agent_id=<member>`) or cancel the lead, which cancels every member.

Deploy on the server (project folder):

``bash
git pull
docker compose up -d --build
``

Then set the new variables in `.env.docker` (copy the lines you need from `ml-factory.env.example`), apply the IAM change first, and restart with the same `docker compose up -d --build`.
