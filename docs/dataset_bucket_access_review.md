# Review: read grant on `s3://azc-ml-prj-datasets`

**Verdict: pass.** The live grant is read-only on that one bucket, matches the repo file, and changed nothing else. No must-fix items. Two should-fix items, both in the docs.

## Must-fix

None.

## Should-fix

1. **Undo step `git checkout -- infra/iam/sagemaker_job_policy.json infra/iam/README.md` is unsafe.** It throws away every uncommitted edit in those two files, not only this change, and the report says nothing is committed. If the repo has no commit containing them, it fails. Replace it with "delete the two `Dataset*` statements and the README note by hand".
2. **README note says to grant read to the control-plane role too** (it checks the file exists). The report says this was not done and the server uses the SSO admin profile. This is correct today, but the report should say plainly: if `ML_FACTORY_AWS_ROLE_ARN` is ever set, dataset registration fails until that role gets the same read.
3. Minor: `Settings(_env_file='.env.docker')` fails on `ML_FACTORY_MCP_PORT` and `ML_FACTORY_LOG_LEVEL` (extra inputs forbidden). Those are not from this change. Docker passes the file as real env vars, so it is fine there. The new line itself parses.

## Checks against your list

1. Live role: inline policies are exactly `mlf` and `mlf-dataset-read`. No managed policies, no boundary. `mlf` equals the backup, and the trust policy equals the backup. `mlf-dataset-read` is GetObject on `azc-ml-prj-datasets/*`, plus ListBucket and GetBucketLocation on the bucket. The only role with `mlf` in its name is `mlf-sagemaker-job`.
2. Simulation (`simulate_principal_policy`, re-run by me):

| Action | Resource | Result |
|---|---|---|
| GetObject, ListBucket, GetBucketLocation | `azc-ml-prj-datasets` | allowed |
| PutObject, DeleteObject | `azc-ml-prj-datasets/a.csv` | implicitDeny |
| GetObject | `azc-ml-prj-approval-ui/a.csv` | implicitDeny |
| GetObject, ListBucket | `azc-ml-prj-datasets-x` | implicitDeny |
| GetObject, PutObject | `mlf-857753985214-artifacts` | allowed (unchanged) |

3. Repo: `sagemaker_job_policy.json` is valid JSON. With `${DATASET_BUCKET}` filled, its two Dataset statements equal the live document exactly. The README placeholder list and note are correct. `pytest tests/infrastructure/test_iam_policies.py -q`: 21 passed.
4. `.env.docker` line `ML_FACTORY_ALLOWED_DATASET_PREFIXES=["s3://azc-ml-prj-datasets"]` loads in `Settings()` as `['s3://azc-ml-prj-datasets']` (set as an env var).
5. Undo: `delete_role_policy(... "mlf-dataset-read")` is correct. The restore snippet's key `backup["inline_policies"]["mlf"]` exists and is correct. The `git checkout` line: see should-fix 1.

## What I ran

- A boto3 script in `C:\Users\aaghazade\.kiro\crew\scratch\rev_ds\check.py`. It used only get, list and simulate calls on profile `canvas`.
- One pytest file (above), and one `Settings()` load.
- Not checked: a real SageMaker job reading the bucket, organization SCPs (the simulator does not see them), objects with their own KMS key.
- No AWS or repo changes. This file is the only write.
