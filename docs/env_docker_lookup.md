# .env.docker lookup (2026-12-28)

Read-only boto3 calls, profile `canvas`, account 857753985214, us-east-1. Identity: AWSReservedSSO_AdministratorAccess. Nothing was created, pushed or changed. Only `.env.docker` was edited.

| Value | Source call | Result | State in .env.docker |
|---|---|---|---|
| `ML_FACTORY_STAGE_IMAGE_URI` | `ecr.describe_images(ml-factory-stage)` | Repo exists, 3 entries, all pushed 2026-12-25 14:21 +04. Tag `latest` = OCI index `sha256:eaad4ea2af9aa5ac883ecd54f716d97788388070f7ed594a1cccb8c3648a2b89`. It points to image `sha256:628b3723...` (512 MB) and a 1.6 KB attestation manifest `sha256:34f54a41...`. | Filled and uncommented, using the index digest (the `latest` one). |
| `ML_FACTORY_SAGEMAKER_EXECUTION_ROLE_ARN` | `iam.get_role(mlf-sagemaker-job)` | Exists: `arn:aws:iam::857753985214:role/mlf-sagemaker-job` | Unchanged, still valid. |
| `ML_FACTORY_ARTIFACT_ROOT` bucket | `s3.head_bucket(mlf-857753985214-artifacts)` | HTTP 200, exists. | Unchanged, still valid. |
| `ML_FACTORY_BEDROCK_MODEL_ID` | `bedrock.get_inference_profile(us.anthropic.claude-sonnet-5)` and `list_inference_profiles` | Status ACTIVE. Not invoked. | Unchanged, still valid. |
| `ML_FACTORY_AWS_ROLE_ARN` | `iam.list_roles` (names with mlf, ml-factory, control, events, state, sfn) | Only `mlf-sagemaker-job` and an AWS Sagemaker catalog role match. No control-plane role exists. | Left commented. Missing: the role is not created (admin step in `infra/iam`). SSO stays the auth. |
| `ML_FACTORY_VPC_SUBNET_IDS` / `..._SECURITY_GROUP_IDS` | Searched `backend/config.py`, `infra/server/README.md`, `infra/iam/README.md` | Defaults are empty. Docs say VPC only "if any". No doc says jobs run in a VPC. | Left commented. Not needed. |
| `ML_FACTORY_TRIGGER_EVENTS_ROLE_ARN` / `..._MACHINE_ROLE_ARN` | `iam.list_roles` | No matching roles. | Left commented. Missing: roles are not created. Features off. |
| `ML_FACTORY_TRIGGER_DLQ_ARN` | `sqs.list_queues` | No queues. | Left commented. Missing: DLQ not created. |
| Trigger prerequisite: EventBridge on the artifact bucket | `s3.get_bucket_notification_configuration` | Not enabled. | Report only. |
| Existing state machines (info) | `stepfunctions.list_state_machines` | 4 exist (`mlops-pipeline-state-machine`, `mlv2-*`). They belong to other projects, not to ML Factory. | Not used. |
| `ML_FACTORY_AGENT_LEAD/WORKER/REVIEWER/CRITIC_MODEL_ID` | `bedrock.list_inference_profiles` | Active profiles exist, for example `us.anthropic.claude-opus-5-5`, `us.anthropic.claude-fable-5-2`, `us.anthropic.claude-sonnet-5-6`, `us.anthropic.claude-haiku-5-5`. | Left commented. Choice is the owner's. Team is off. The server role needs InvokeModel on each model ARN. |
| `ML_FACTORY_ALLOWED_DATASET_PREFIXES` | `s3.list_buckets` | 30 buckets. Candidates: `azc-ml-prj-datasets`, `azc-ml-prj-training-datasets`. Nothing obvious. | Left commented. Owner must pick one. It also needs `s3:GetObject` for the control-plane identity and the job role. |

## Still missing

- Control-plane role, trigger roles and DLQ: not created. All features that use them are off.
- Data bucket: owner's choice.
- Not checked: that the image runs, and that `mlf-sagemaker-job` can pull the image (the pull policy was not read in IAM). Bedrock invoke was not tried.
- The two other ECR entries are children of the `latest` index. Pin the index digest, not them.
