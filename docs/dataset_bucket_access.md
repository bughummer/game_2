# Dataset bucket access: `s3://azc-ml-prj-datasets`

Date: 2026-12-28. Account 857753985214, region us-east-1, profile `canvas`.
Owner approval: "Use azc-ml-prj-datasets and grant read on it".

ML Factory 2 may now read datasets from `s3://azc-ml-prj-datasets`. The job role
`mlf-sagemaker-job` got read access to that one bucket and nothing else. Nothing is committed.

## What changed

| Where | Change |
|---|---|
| AWS, role `mlf-sagemaker-job` | New inline policy `mlf-dataset-read` (document below). The existing inline policy `mlf` was not touched. |
| `.env.docker` | `ML_FACTORY_ALLOWED_DATASET_PREFIXES=["s3://azc-ml-prj-datasets"]` (line uncommented and filled). Git ignores this file. |
| `infra/iam/sagemaker_job_policy.json` | Two statements added, `DatasetBucketObjects` and `DatasetBucketList`, with the placeholder `${DATASET_BUCKET}`. |
| `infra/iam/README.md` | `${DATASET_BUCKET}` added to the placeholder list, and a note under "Datasets in another bucket". |
| `docs/iam_backup/mlf-sagemaker-job_before.json` | Backup of the role's policies, taken before the change. |

No other role, bucket or policy was changed. No Python file was changed.

## What was read first (nothing changed during this step)

Bucket `azc-ml-prj-datasets`:

| Item | Call | Result |
|---|---|---|
| Region | `s3.get_bucket_location` | `LocationConstraint: null`, which means us-east-1. Same region as the jobs. |
| Default encryption | `s3.get_bucket_encryption` | `AES256` (SSE-S3), bucket key on, SSE-C blocked. **Not SSE-KMS**, so no key rights are needed and none were added. |
| Bucket policy | `s3.get_bucket_policy` | `NoSuchBucketPolicy`. There is no bucket policy, so no Deny can block the role. |
| Public access block | `s3.get_public_access_block` | All four settings `true`. |
| Object ownership | `s3.get_bucket_ownership_controls` | `BucketOwnerEnforced` (ACLs are off). |

Role `mlf-sagemaker-job` (`arn:aws:iam::857753985214:role/mlf-sagemaker-job`):

| Item | Call | Result |
|---|---|---|
| Inline policies | `iam.list_role_policies` | One: `mlf`. |
| Managed policies | `iam.list_attached_role_policies` | None. |
| Permissions boundary | `iam.get_role` | None. |
| Trust | `iam.get_role` | `sagemaker.amazonaws.com` only. |
| S3 rights before | `iam.get_role_policy` (`mlf`) | `s3:GetObject` + `s3:PutObject` on `mlf-857753985214-artifacts/*`, `s3:ListBucket` on `mlf-857753985214-artifacts`. Nothing on any other bucket. |

Simulation before the change (`iam.simulate_principal_policy`):

| Action | Resource | Decision |
|---|---|---|
| `s3:GetObject` | `arn:aws:s3:::azc-ml-prj-datasets/any/key.csv` | implicitDeny |
| `s3:ListBucket` | `arn:aws:s3:::azc-ml-prj-datasets` | implicitDeny |
| `s3:GetBucketLocation` | `arn:aws:s3:::azc-ml-prj-datasets` | implicitDeny |

`backend/config.py` accepts the setting in this form: `allowed_dataset_prefixes` is a
`list[str]`, each entry goes through `normalize_storage_root`, and `parse_s3_uri` allows an empty
key (a bucket root). Loading `Settings()` with the line from `.env.docker` gave
`['s3://azc-ml-prj-datasets']`. `uri_matches_prefix` accepts
`s3://azc-ml-prj-datasets/features/a.parquet` and refuses the look-alike
`s3://azc-ml-prj-datasets-x/a.parquet`.

## The statement added

Inline policy `mlf-dataset-read` on role `mlf-sagemaker-job`, added with `iam.put_role_policy`
and read back equal with `iam.get_role_policy`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "DatasetBucketObjects",
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::azc-ml-prj-datasets/*"
    },
    {
      "Sid": "DatasetBucketList",
      "Effect": "Allow",
      "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
      "Resource": "arn:aws:s3:::azc-ml-prj-datasets"
    }
  ]
}
```

Why a separate inline policy and not a new statement inside `mlf`: the working policy `mlf` is
left byte-for-byte as it was (checked against the backup after the change), and the undo is one
delete call. The repo file `infra/iam/sagemaker_job_policy.json` holds the same two statements
with `${DATASET_BUCKET}`; filled with `azc-ml-prj-datasets` they equal the live document.

There is no `s3:PutObject`, no `s3:DeleteObject`, no other bucket, no wildcard bucket and no
`kms:*` action.

## Checks after the change

Role state: inline policies `['mlf', 'mlf-dataset-read']`, managed policies none, `mlf` equal to
the backup.

`iam.simulate_principal_policy` with `PolicySourceArn` = the role:

| Action | Resource | Decision | Expected |
|---|---|---|---|
| `s3:GetObject` | `arn:aws:s3:::azc-ml-prj-datasets/any/key.csv` | allowed | yes |
| `s3:ListBucket` | `arn:aws:s3:::azc-ml-prj-datasets` | allowed | yes |
| `s3:GetBucketLocation` | `arn:aws:s3:::azc-ml-prj-datasets` | allowed | yes |
| `s3:PutObject` | `arn:aws:s3:::azc-ml-prj-datasets/any/key.csv` | implicitDeny | yes |
| `s3:DeleteObject` | `arn:aws:s3:::azc-ml-prj-datasets/any/key.csv` | implicitDeny | yes |
| `s3:GetObject` | `arn:aws:s3:::azc-ml-prj-approval-ui/any/key.csv` (another bucket from `list_buckets`) | implicitDeny | yes |
| `s3:ListBucket` | `arn:aws:s3:::azc-ml-prj-approval-ui` | implicitDeny | yes |
| `s3:GetObject` | `arn:aws:s3:::azc-ml-prj-datasets-x/any/key.csv` (look-alike name) | implicitDeny | yes |
| `s3:GetObject` | `arn:aws:s3:::mlf-857753985214-artifacts/any/key.csv` | allowed | yes, unchanged |
| `s3:PutObject` | `arn:aws:s3:::mlf-857753985214-artifacts/any/key.csv` | allowed | yes, unchanged |

Bucket reachable with the SSO session (`s3.list_objects_v2`, `MaxKeys=5`; names only, no file
was opened). `s3.head_object` on each shows SSE-S3, no KMS key:

```
features/
features/2026-06-01/subscriber_profile_usage_daily_2026-06-01.parquet
features/2026-06-02/subscriber_profile_usage_daily_2026-06-02.parquet
features/2026-06-03/subscriber_profile_usage_daily_2026-06-03.parquet
features/2026-06-04/subscriber_profile_usage_daily_2026-06-04.parquet
```

Offline checks of the repo edits (no pytest run): `sagemaker_job_policy.json` is valid JSON with
8 statements, the two new ones have no forbidden action and no bare `*` resource.

## Undo

Remove the grant (this is the whole undo on AWS):

```python
import boto3

iam = boto3.Session(profile_name="canvas").client("iam")
iam.delete_role_policy(RoleName="mlf-sagemaker-job", PolicyName="mlf-dataset-read")
```

The policy `mlf` was not changed. If it ever needs to be put back to the saved state:

```python
import json
from pathlib import Path

import boto3

backup = json.loads(
    Path(r"C:\Users\aaghazade\ai_factory\ml_factory_2\docs\iam_backup\mlf-sagemaker-job_before.json").read_text()
)
iam = boto3.Session(profile_name="canvas").client("iam")
iam.put_role_policy(
    RoleName="mlf-sagemaker-job",
    PolicyName="mlf",
    PolicyDocument=json.dumps(backup["inline_policies"]["mlf"]),
)
```

In the repo: comment the `ML_FACTORY_ALLOWED_DATASET_PREFIXES` line in `.env.docker` again, and
`git checkout -- infra/iam/sagemaker_job_policy.json infra/iam/README.md`.

## Left to do, and limits

- **The server has its own copy of `.env.docker`.** Copy the new line there and restart the
  container, or the server still refuses dataset URIs from this bucket.
- The server signs in with the SSO profile `canvas` (AdministratorAccess), which already reads the
  bucket, so the server side needed no grant. `ML_FACTORY_AWS_ROLE_ARN` is unset. If a
  control-plane role is used later, it needs the same read (`infra/iam/README.md`).
- The grant covers the **whole bucket**, not one folder. Free-form scripts run with this role, so
  an approved script can read any object in `azc-ml-prj-datasets`. It cannot write or delete
  there.
- Not checked: a real SageMaker job reading from the bucket. The simulator evaluates the role's
  own policies; it does not evaluate organization SCPs. The bucket has no bucket policy and the
  role has no permissions boundary, so nothing else was found that could deny the read.
- Not checked: objects beyond the first five. An object written with its own SSE-KMS key would
  still fail to read; the bucket default is SSE-S3.
- `tests/infrastructure/test_iam_policies.py` was not run (pytest was out of scope). The same
  invariants were checked by hand on the two new statements.
- Throwaway scripts used for the calls are outside the repo, in
  `C:\Users\aaghazade\.kiro\crew\scratch\2db37684\mlf_ds_access`.
