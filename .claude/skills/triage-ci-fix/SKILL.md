---
name: triage-ci-fix
description: Given a debug PR (opened by daily_upstream_sync.yml off a red daily tensorflow/tensorflow sync PR) with failing CI checks, investigate the failing run(s), pick one root cause, and write a proposed fix as a plain patch plus a single shell command scoped to only the target(s) it touches - never commits, pushes, or builds/tests anything itself, since this runs on a plain runner with no ROCm/GPU toolchain. A separate, deterministic workflow (check_patch.yml) applies the patch and runs the command for real on the ROCm runner; if that fails, the caller re-invokes this skill with that failure as feedback for another attempt. If the root cause is unclear or nothing can be safely fixed, says so explicitly instead of guessing. Also doubles as the handler for a human's `@claude <instructions>` follow-up comment on a debug PR (optional HUMAN_INSTRUCTIONS argument) - same investigate/fix/validate cycle, just with the human's guidance folded in. Use when invoked by daily_upstream_sync.yml's triage job (automatic) or claude_agent.yml's debug-PR-mention path (human-triggered), both via the shared triage_debug_pr.yml workflow, for one attempt at fixing one debug PR.
argument-hint: "[ci-repo] [debug-pr-number] [debug-branch] [base-sync-branch] [sync-pr-number] [attempt] [max-attempts] [human-instructions]"
context: fork
agent: general-purpose
allowed-tools: Bash(gh pr checks *), Bash(gh pr view *), Bash(gh run view *), Bash(gh api *), Bash(git diff *), Bash(git log *), Bash(git show *), Bash(git remote *), Bash(git fetch *), Bash(git apply *), Bash(grep *), Bash(find *), Read, Grep, Glob, Write, Edit
---

# Triage a debug PR's CI failures and propose a fix

## Arguments

The caller passes seven values, space separated, plus an optional eighth:
`CI_REPO DEBUG_PR_NUMBER DEBUG_BRANCH BASE_SYNC_BRANCH SYNC_PR_NUMBER ATTEMPT
MAX_ATTEMPTS [HUMAN_INSTRUCTIONS]`. The invoking prompt also restates each on
its own labeled line - read the values from there, not by splitting
`$ARGUMENTS` positionally (`HUMAN_INSTRUCTIONS` especially can itself contain
spaces, punctuation, and quotes).

- `CI_REPO`: repository the debug PR lives in - use this for every `gh`
  call.
- `DEBUG_PR_NUMBER`: the PR whose checks you're investigating. Its branch
  (`DEBUG_BRANCH`) is already checked out in the current working directory -
  that's where you make your edit.
- `DEBUG_BRANCH` / `BASE_SYNC_BRANCH`: the debug branch and the sync branch
  it's based on - context for your fix, not something you need to branch or
  merge yourself.
- `SYNC_PR_NUMBER`: the daily sync PR this debug PR exists to unblock -
  context only.
- `ATTEMPT` / `MAX_ATTEMPTS`: which attempt this is. Nothing to gate on
  directly, but if you're on a late attempt with no new evidence since the
  last one, that's itself a signal to stop guessing and report unclear
  (see Step 3).
- `HUMAN_INSTRUCTIONS`: present only when a human posted a new `@claude
  <instructions>` comment on this debug PR asking you to act on this
  specific attempt (e.g. "try disabling the test instead", "it's actually a
  stale bazel cache, not the code"). When given, it governs - fold it into
  Step 2 instead of, or alongside, your own independent investigation;
  don't substitute your own idea of what's more useful if it conflicts with
  what was literally asked. Empty/absent means this is a routine automatic
  attempt - investigate independently, same as always.

The invoking prompt may also include a **PREVIOUS ATTEMPT FEEDBACK** block:
the scoped test output from the last candidate fix that check_patch.yml
actually ran and found still failing. If present, read it before forming a
new hypothesis - it's real signal from a real run, not a guess - and adapt
instead of proposing the same fix again.

## IMPORTANT: scope and safety

- **Never commit, push, open a branch, or run any build/test yourself** -
  this runs on a plain runner with no ROCm/GPU toolchain at all, so a bazel
  invocation here would just fail or hang, not validate anything. The
  deterministic `check_patch.yml` workflow is what actually builds/tests,
  on `linux-tensorflow-mi250-4`, against the command you write in Step 2.
- Fix one root cause per attempt. If the debug PR has multiple unrelated
  failures, pick the one you're most confident about and say which
  target(s) you're addressing in your final response - leave the rest for a
  later attempt.
- Prefer a minimal, targeted fix over disabling or skipping the failing
  test, unless that's clearly correct (e.g. the test is upstream-only and
  legitimately doesn't apply under ROCm).
- Don't repeat an approach the feedback block already showed doesn't work.
  If you're out of ideas, or the failure doesn't point at a clear cause,
  write neither output file and explain why instead - a wrong guess costs a
  full check_patch.yml run on real GPU hardware, so silence (reported
  plainly) beats a shot in the dark.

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
| `claude_test_command.txt` | a fix was found | a single shell command, scoped to only the target(s) you touched |

If you conclude the root cause is unclear or there's nothing you can safely
fix, write neither file, and say so plainly (with your reasoning) in your
final response instead.

## Step 1 — Understand what actually failed

```
gh pr checks DEBUG_PR_NUMBER --repo CI_REPO
```

For each failing check, find its run and read the failing step's log:

```
gh run view <run-id> --repo CI_REPO --log-failed
```

Identify the exact failing bazel target(s) and the error signature (build
error, test failure, crash, timeout). If a `PREVIOUS ATTEMPT FEEDBACK` block
was given, read it now too - it's the actual output of a real attempt at
fixing this same failure. If `HUMAN_INSTRUCTIONS` was given, read it
alongside this - it may point you straight at the cause, ask you to try a
specific approach, or ask something narrower than "fix it" (e.g. "just tell
me what's failing" is purely investigative - see Step 3's note on that).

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
(`git diff > claude_fix.patch`, plus the scoped `claude_test_command.txt`) -
there's no separate contract for this, it's still just "a candidate fix",
whose diff happens to be a revert. Let the caller validate it on real
hardware the same way as always. If the revert comes back green, that commit
is confirmed as the cause - on your *next* attempt (the feedback block will
show this candidate passed, if the caller surfaces that this way, or you'll
simply see the debug PR go green), decide whether the right fix is to keep
the revert (if upstream's change is simply wrong for ROCm and reverting it
here is safe) or to write a proper ROCm-side adaptation that accommodates
the upstream change instead of discarding it - don't leave an unexplained
revert as the final fix without that judgment call.

## Step 2 — Find the root cause and write the fix

Read the implicated code (`Read`/`Grep`/`Glob`, `git log`/`git show` for
recent history of the file) and make the smallest edit that addresses the
root cause, directly in the working tree.

Then write `claude_test_command.txt`: a single `bazel test` or
`bazel build` invocation using `--config=rocm_ci_hermetic` plus the exact
target label(s) your fix touches - not the full suite, and not the
`pycpp`/`sigbuild_local_cache` alias stack the real per-PR CI uses (that
full-suite run still happens afterward, automatically, once this candidate
is merged in - this command is only the fast, targeted check of whether
your specific fix works). Favor `bazel test` whenever the failing target is
a test; use `bazel build` only for a pure build failure with no associated
test target.

Write `claude_fix.patch` as `git diff` of your edit.

## Step 3 — Or report that it's unclear

If, after Step 1 (and the feedback block, if given), you don't have a
specific, testable hypothesis - or a previous attempt's feedback already
rules out your only idea - don't write a patch "to see what happens". Say
plainly in your final response that the root cause is unclear (or why the
previous approach didn't pan out and you have no better one), and name
what a human should look at next if you can.

If `HUMAN_INSTRUCTIONS` was purely a question or an investigation request
(e.g. "what's actually failing here", "is this the same as issue #123") with
no ask to produce a fix: answer it directly in your final response, from
what Step 1 found, and write neither output file - that's not the same as
"unclear", it's just not a fix-producing attempt at all.
