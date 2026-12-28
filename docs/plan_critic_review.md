# Plan critic: independent review

Review only. No source file changed, nothing committed. I read `docs/plan_critic_report.md`, then `backend/agent/team.py`, `critic.py`, `tools_team.py`, `loop.py`, `policy.py`, `service.py`, `view.py`, `prompts.py`, `config.py`, `assistant.js` and the new test file.

## Runs
- `tests/agent/test_team_plan_critic.py` and `tests/agent/test_team_critic.py`: 41 passed (one process).
- `ruff check .`: all checks passed.

## Verdict
No must-fix item. The hold cannot be bypassed. Three should-fix items and some nits, mostly about what the card says and about restart/expiry paths that have no test.

## Checks
| Check | Result |
|---|---|
| Setting off keeps old behavior | PASS. `plan_critic_step` returns None first (`team.py:702`); the card gets no `plan_critic` key (`team.py:648`); `test_off_keeps_the_old_behaviour` covers card and tool list. |
| Queued once per team | PASS. `team.py:709` (any earlier `start_plan_critic` call), `team.py:773` and `:818` (state under the lead lock). |
| Packet leaks no URI, rows, credentials, worker text | PASS with a note (N2). Plan fields, goal and briefs go through `scrub_sensitive` (`team.py:626,:737`). No rows are in the packet. |
| Concern holds `start_workers` in every mode | PASS. `policy.py:59` returns an approval for `team_start` before any mode check, so Autopilot also asks. |
| Nothing starts workers without the card | PASS. `spawn_workers` has one caller, the `start_workers` handler (`tools_team.py:169`), which only runs after the gate. |
| Decline tells the lead, no endless loop | PASS. `loop.py:852` and `service.py:666` add `PLAN_DECLINED_TEXT`. The critic never reruns (`team.py:709`). Repeats stay under the normal limits. |
| Critic failure or timeout never blocks | PASS for failure; see S3 for the timeout. |
| Critic cannot start or approve anything | PASS. Allow-list is `get_critic_evidence` and `submit_critique`; a test checks it. |
| Shared ledger and limits count its turns | PASS. `ledger_for_new` (`team.py:947`); the test compares the ledger turns to lead plus critic. |
| No new HTML sink | PASS. `assistant.js:1180-1194` builds the block with `el()` and template strings as text. No `innerHTML` found for the new code. |
| Restart or crash mid-hold is safe | PARTLY. State is persisted (`lead.team.plan_critic_*`, the approval and its `review`), and the card needs an explicit approval, so nothing is auto-approved. No test restarts mid-hold. See S2, S3. |
| Tests assert real behavior | MOSTLY. They check card content, session state and the ledger. Gaps are listed below. |

## Findings, by severity

### S1 (should fix). A concern is dropped silently after the first card ends
`plan_held` returns False once any `start_workers` call is REJECTED, REFUSED or FAILED (`team.py:660`, `_declined` at `team.py:1484` with `failed=True`). REFUSED includes an expired approval (`loop.py:~860`, `CODE_APPROVAL_EXPIRED` ends REFUSED) and any limit refusal. The critic runs once, so the lead's retry after a 15-minute expiry gets a normal card with `held` false and no "Critic objects" block. The owner approval is still required, so no bypass. But the owner no longer sees the objection on that card.
Fix idea: hold on `plan_critique` concerns until the owner explicitly rejects (REJECTED only), or keep showing the concerns without the "held" label.

### S2 (should fix). The card text says "no concern" when a concern exists
`plan_critic_summary` sets the note to "The plan critic found no concern." whenever `held` is false and state is done (`team.py:~682`). After a decline or an expiry (S1) the items still contain a `concern`, so the revised card can read "no concern". `test_decline_tells_the_lead...` asserts only `held is False`, not the note.
Fix idea: choose the note from the items, not from `held`.

### S3 (should fix). Wait for a stuck critic, and a race that loses the result
- No timeout. `plan_critic_step` returns "wait" while `ledger.pending_work()` (`team.py:710`). A critic left RUNNING by a crash is not recovered (AGENTS.md says so), so the lead can wait until the session time limit or a manual cancel. Not tested.
- Race. `on_run_end` calls `ledger.release` (`pending_work` becomes false) before `_merge_into_lead` stores the result (`team.py:~1660 then :1689`). If the lead steps in that gap (user message, job watcher), `plan_critic_step` marks the state `failed` (`team.py:714`). The merge then overwrites it with `done`, but the card may already have been built with "did not finish" and `held` false. Narrow, advisory only, and not tested.
Fix idea: in the step, treat a critic session whose status is terminal and not yet merged as "wait"; add a wall-clock cap for the critic.

### N1 (nit). Report limits sentence is wider than the code
Report says only concerns hold and a revised plan is not re-judged. True, but it does not mention that expiry also ends the hold (S1).

### N2 (nit). Worker briefs are lead text
The packet carries the lead's worker briefs (`team.py:738`). They are scrubbed for URIs and keys but are free text written by the lead, so the report line "no lead or worker reasoning text" is slightly too strong. `test_packet_is_built_from_the_plan_only_and_scrubbed` covers URIs and one access key only.

### N3 (nit). `_plan_critic_gate` skips when `s.plan is None`
Then the gate refuses `start_workers` with `plan_required` anyway, so this is safe. Worth a one-line comment.

### N4 (nit). No test for these paths
Expiry of a held card, restart between the critic's end and the card, a cancelled critic, a critic stuck RUNNING, and the JS block render (only a parse check exists).

## Not verified
- No real Bedrock run, no browser view of the panel or the "Critic objects" block.
- Threaded runner: the tests use the inline runner, so S3's race is read from code, not reproduced.
- Content of `get_eda_summary` and leakage findings put in the packet (column names may appear). Not inspected.
- `critic.py` item verdict rules and `submit_critique` limits were skimmed, not line-checked.
- Full suite and `tests/mcp` were not run (memory).
