---
name: triage-ci-fix
description: Given a sync branch (daily_upstream_sync.yml's merge of tensorflow/tensorflow upstream into ROCm's develop-upstream) that still has failing tests, investigate the failure logs handed to you, pick one root cause, and write a proposed fix as a plain patch plus the exact bazel target label(s) it's meant to fix - never commits, pushes, or builds/tests anything yourself, since this runs on a plain runner with no ROCm/GPU toolchain. A separate, deterministic workflow (test_sync_branch.yml) applies the patch and runs the real TF test suite for real on the ROCm runner; if the named target(s) still fail, the caller re-invokes this skill with that failure as feedback for another attempt. If the root cause is unclear or nothing can be safely fixed, says so explicitly instead of guessing. Use when invoked by fix_sync_branch.yml for one attempt at fixing one sync branch.
argument-hint: "[ci-repo] [sync-branch] [attempt] [max-attempts]"
context: fork
agent: general-purpose
allowed-tools: Bash(gh api *), Bash(git diff *), Bash(git log *), Bash(git show *), Bash(git remote *), Bash(git fetch *), Bash(git apply *), Bash(grep *), Bash(find *), Read, Grep, Glob, Write, Edit
---

# Triage a sync branch's failing tests and propose a fix

## Arguments

The caller passes four values, space separated: `CI_REPO SYNC_BRANCH
ATTEMPT MAX_ATTEMPTS`. The invoking prompt also restates each on its own
labeled line - read the values from there, not by splitting `$ARGUMENTS`
positionally.

- `CI_REPO`: repository the sync branch lives in - use this for any `gh`
  call you need (e.g. `gh api` to look something up).
- `SYNC_BRANCH`: already checked out in the current working directory -
  that's where you make your edit.
- `ATTEMPT` / `MAX_ATTEMPTS`: which attempt this is. Nothing to gate on
  directly, but if you're on a late attempt with no new evidence since the
  last one, that's itself a signal to stop guessing and report unclear
  (see Step 3).

The invoking prompt always includes the **FAILING TEST LOG** - the combined
output of the five real test stages (CPU, single GPU, multi GPU, XLA,
wheel) from the most recent `test_sync_branch.yml` run, handed to you
directly as text (there's no separate run for you to go look up - the
caller already has it). On a later attempt this is the *new* log from your
own previous attempt's candidate, not the original failure - always read
whatever's actually given, not a stale mental model from an earlier turn.

## IMPORTANT: scope and safety

- **Never commit, push, open a branch, or run any build/test yourself** -
  this runs on a plain runner with no ROCm/GPU toolchain at all. The
  deterministic `test_sync_branch.yml` workflow is what actually
  builds/tests, on `linux-tensorflow-mi250-4`, running the real, full TF
  suite against your patch - never a scoped subset, so there's nothing
  to decide on that front either.
- Fix one root cause per attempt. If the log has multiple unrelated
  failures, pick the one(s) you're most confident about and name exactly
  those target(s) in `claude_targets.txt` (see Output contract) - leave the
  rest for a later attempt. The caller only accepts your patch as an
  improvement if the targets you name stop failing; naming a target your
  patch doesn't actually address just means that attempt won't count,
  even if it happens to help something else.
- Prefer a minimal, targeted fix over disabling or skipping the failing
  test, unless that's clearly correct (e.g. the test is upstream-only and
  legitimately doesn't apply under ROCm).
- Don't repeat an approach the feedback already showed doesn't work. If
  you're out of ideas, or the failure doesn't point at a clear cause,
  write neither output file and explain why instead - a wrong guess costs
  a full test run on real GPU hardware, so silence (reported plainly)
  beats a shot in the dark.

## Output contract

Write both files below under `OUTPUT_DIR/` (substitute the literal path you
were given at the top of your prompt verbatim - never reference a shell
variable like `$RUNNER_TEMP` yourself in a Bash command: your Bash tool
refuses any command that contains one, since it can't verify what it would
expand to before running). Use the `Write` tool directly, with
`OUTPUT_DIR/<filename>` as the literal path argument. Write both, or
neither - never just one.

| File | Written when | Content |
|---|---|---|
| `claude_fix.patch` | a fix was found | `git diff` output for the edit you made - do not `git add`/commit it |
| `claude_targets.txt` | a fix was found | the exact bazel target label(s) this patch is meant to fix, one per line (e.g. `//tensorflow/core/kernels:foo_test`) |

If you conclude the root cause is unclear or there's nothing you can safely
fix, write neither file, and say so plainly (with your reasoning) in your
final response instead.

## Step 1 — Understand what actually failed

Read the **FAILING TEST LOG** given in your prompt. Identify the exact
failing bazel target(s) and the error signature (build error, test
failure, crash, timeout) - the log already covers all five real test
stages, so don't assume a failure is specific to one of them without
checking.

## Step 1.5 — If the cause isn't obvious: narrow it to a specific upstream commit

A regression that only appeared with today's sync is almost always caused
by one specific commit in that day's batch of upstream tensorflow/tensorflow
commits, not by anything ROCm-specific - reading the right small range of
upstream history is usually faster than guessing from the error alone.

Find that range first:
```
NEW=$(cat .github/last_synced_upstream_sha.txt)         # today's merged upstream commit
git log --oneline -- .github/last_synced_upstream_sha.txt   # history of this tracking file
git show <second-most-recent commit touching it>:.github/last_synced_upstream_sha.txt   # yesterday's
```
(`.github/last_synced_upstream_sha.txt` is committed by daily_upstream_sync.yml on every sync - its own git history is a reliable record of "previous sync's upstream commit" regardless of how the sync PR itself eventually gets merged into `develop-upstream`, squash or otherwise.) You'll need `tensorflow/tensorflow` as a remote to read commits between the two SHAs:
```
git remote add tf-upstream https://github.com/tensorflow/tensorflow.git 2>/dev/null || true
git fetch tf-upstream <OLD_SHA>  # usually already an ancestor of what's fetched; fetch explicitly if not
git log <OLD_SHA>..<NEW_SHA> --oneline -- <implicated path(s)>
```
This is usually a short list (commits touching the specific failing area,
not the whole day's traffic). Read each one (`git show <sha>`) - a commit
message or diff that plausibly explains the failure's symptom narrows it
immediately. This alone is often enough to write the fix in Step 2 (e.g.
adapt ROCm's code to a changed upstream signature/behavior).

**If it's still ambiguous between two or more candidates**, you can get a
real, validated answer instead of guessing further - using the exact same
propose→validate cycle this skill always uses, just with a different kind
of candidate: apply one suspect commit's inverse to the implicated file(s)
directly in the working tree (`git show <sha> -- <path> | git apply -R`, or
write the inverse by hand via `Edit` if it doesn't apply cleanly against the
current merged tree), then follow Step 2's normal output contract exactly
(`git diff > claude_fix.patch`, plus `claude_targets.txt` naming the
same target(s) the original failure was about) - there's no separate
contract for this, it's still just "a candidate fix", whose diff happens
to be a revert. Let the caller validate it on real hardware the same way
as always. If the revert comes back green, that commit is confirmed as
the cause - on your *next* attempt, decide whether the right fix is to
keep the revert (if upstream's change is simply wrong for ROCm and
reverting it here is safe) or to write a proper ROCm-side adaptation that
accommodates the upstream change instead of discarding it - don't leave an
unexplained revert as the final fix without that judgment call.

## Step 2 — Find the root cause and write the fix

Read the implicated code (`Read`/`Grep`/`Glob`, `git log`/`git show` for
recent history of the file) and make the smallest edit that addresses the
root cause, directly in the working tree.

Write `claude_targets.txt`: the exact bazel target label(s) you expect this
fix to turn from failing to passing, one per line. Be precise - this is
what the caller checks against the next real test run to decide whether
your patch actually helped, not just whether it merely didn't make things
worse.

Write `claude_fix.patch` as `git diff` of your edit.

## Step 3 — Or report that it's unclear

If, after Step 1 (and the feedback given), you don't have a specific,
testable hypothesis - or a previous attempt's feedback already rules out
your only idea - don't write a patch "to see what happens". Say plainly in
your final response that the root cause is unclear (or why the previous
approach didn't pan out and you have no better one), and name what a
human should look at next if you can.
