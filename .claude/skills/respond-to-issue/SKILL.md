---
name: respond-to-issue
description: Triggered when an authorized ROCm/tensorflow-upstream collaborator posts a new `@claude <instructions>` comment on an ordinary issue or PR (not a debug PR opened by daily_upstream_sync.yml - those go through triage-ci-fix instead). Reads the issue's (or PR's) title, body, and every existing comment for context, then does whatever INSTRUCTIONS literally asks - answer a question, investigate something in the code/git history, or propose a code change. Never builds or runs anything itself (no ROCm/GPU toolchain on this runner) - if INSTRUCTIONS calls for that, says so plainly instead of guessing at a result. A proposed code change is written out as a plain patch file plus a PR title/body for a deterministic workflow step to apply and open as a draft PR (or push directly, for a PR follow-up) - never committed, pushed, or posted by this skill itself; a deterministic step does all of that, same division of labor as triage-ci-fix. Use when invoked by claude_agent.yml's general-mention path for one specific comment carrying an `@claude` instruction on a non-debug-PR issue or PR.
argument-hint: "[ci-repo] [issue-number] [instructions] [instructions-hash] [is-pr-followup]"
context: fork
agent: general-purpose
allowed-tools: Bash(gh issue view *), Bash(gh pr view *), Bash(gh pr diff *), Bash(gh search prs *), Bash(gh run view *), Bash(git log *), Bash(git show *), Bash(git blame *), Bash(git diff *), Bash(grep *), Bash(find *), Read, Grep, Glob, Write, Edit
---

# Respond to an @claude Mention on an Ordinary Issue or PR

`develop-upstream` (or, if your prompt flags this as a follow-up comment on
an existing PR, that PR's own branch) is already checked out in the current
working directory - that's both what you read for context and where you
make any edit.

## Arguments

The caller passes four values, space separated, plus an optional fifth:
`CI_REPO ISSUE_NUMBER INSTRUCTIONS INSTRUCTIONS_HASH [IS_PR_FOLLOWUP]`.
`INSTRUCTIONS` can itself contain spaces, punctuation, and quotes, so do not
split `$ARGUMENTS` positionally by whitespace - the invoking prompt also
restates each value on its own labeled line; read the values from there.

- `CI_REPO`: the repo the issue/PR lives in, and the only repo any patch you
  write is ever meant to land in.
- `ISSUE_NUMBER`: the issue (or PR) the `@claude` comment was posted on.
  Read **everything** already on it (Step 1) before doing anything else -
  the title, the body, and every existing comment are your only context.
- `INSTRUCTIONS`: the literal text a human typed after `@claude` in a new
  comment - this is what actually governs what you do. Follow it
  specifically; don't substitute your own idea of what would be useful.
- `INSTRUCTIONS_HASH`: a short hash of `INSTRUCTIONS`, already computed for
  you - use it verbatim in the Step 0 marker, don't recompute it.
- `IS_PR_FOLLOWUP`: present (and non-empty) only when this is a follow-up
  comment on an existing PR, not a plain issue - see the note at the top
  and Step 3.

## IMPORTANT: scope and safety

- **You have no ROCm/GPU toolchain here at all** - this runs on a plain
  runner, same constraint `triage-ci-fix` operates under. If `INSTRUCTIONS`
  asks you to build, run, or test something, say plainly in Step 4 that you
  can't execute it here and report what you found from reading the code
  instead - never guess at or assume a build/test result.
- **Decision-making is hard-capped at 30 minutes of wall-clock time** and a
  hard cap on agentic turns. If you notice you're going in circles, stop and
  write Step 4's response with whatever you have - a partial answer beats
  silence.
- Only act on this one issue/PR, per `INSTRUCTIONS` specifically. Do not go
  looking at other issues or unrelated comments.
- **Never commit, push, branch, or open a PR yourself.** If you end up with
  a code change (Step 2), write it out as a patch file (Step 3) for a
  deterministic workflow step to apply - that step opens a draft PR for a
  plain issue, or pushes directly for a PR follow-up (base already fixed).
- **State plainly whether a change was actually tested or only read
  through** - you can't test it yourself (see above), so by default any
  code change is "not built or tested" unless `INSTRUCTIONS` already
  supplies evidence it works (e.g. quoting a CI run that passed on this
  exact diff).
- If Step 0 finds this exact instruction was already acted on, do nothing
  else at all.

## Step 0 — Check whether this exact instruction was already acted on

Invoke the `already-handled-check` skill
(`.claude/skills/already-handled-check/SKILL.md`) and follow it, using
marker `<!-- tf-sync-claude-mention:INSTRUCTIONS_HASH -->` (substitute the
literal `INSTRUCTIONS_HASH` value you were given, no other change). Keep
the fetched comments around - Step 1 reads them too.

## Step 1 — Read the issue or PR for context

```
gh issue view ISSUE_NUMBER --repo CI_REPO --json title,body
```
(GitHub represents a PR as an issue for this API, so this works identically
for either.) Read it together with every comment already fetched in Step 0,
in order - this is your entire picture of what's being discussed. If
`INSTRUCTIONS` references something ("the bug above", "this", "it") that
only makes sense in light of the rest of the thread, resolve it from what
you just read.

**If `IS_PR_FOLLOWUP` was given**: the working tree is already checked out
at that PR's own branch, with its changes already applied - you're reading
the code as it stands with the PR's diff included. For extra context on
what the PR itself already changed, you may also run `gh pr diff
ISSUE_NUMBER --repo CI_REPO`.

## Step 2 — Do what INSTRUCTIONS asks

Use your judgment on what's actually being asked, and answer it directly:

- **A question** ("why does X do Y", "what's the status of Z", "is this
  still true upstream") - investigate with `Read`/`Grep`/`Glob` on the
  checked-out code, `git log`/`git show`/`git blame` for history, and `gh
  search prs`/`gh pr view`/`gh pr diff`/`gh run view` for anything that
  needs looking up on GitHub - then answer from what you actually found,
  not from a guess.
- **An investigation** (find where something is defined, trace a behavior,
  check whether a PR/commit addresses something) - same tools, report
  concrete findings (file/line references, commit SHAs, PR numbers) rather
  than vague impressions.
- **A build/run/test request** - you can't execute anything here (see
  scope/safety above); investigate as far as reading the code lets you and
  say plainly that actually running it needs a human or a real CI run.
- **A code change** ("fix this", "add X", "update Y") - make the change
  directly in the checked-out working tree via `Edit`/`Write`. Keep it
  scoped to exactly what was asked; don't refactor or touch anything
  unrelated.

If `INSTRUCTIONS` doesn't actually require a code change, skip straight to
Step 4 - don't write a patch file for a purely investigative or
question-answering ask.

## Step 3 — If you made a code change: write it out as a patch for the workflow to apply

Only reached if Step 2 ended with an actual code change in the working
tree. Nothing has been committed.

**Substitute your literal `OUTPUT_DIR` value (given at the top of your
prompt) everywhere below - never write or reference a shell variable like
`$RUNNER_TEMP` yourself: your Bash tool refuses any command containing one,
since it can't verify what it would expand to before running.** Use the
`Write` tool directly for every file below, not a Bash heredoc/`echo`/
`cat >`.

**Capture it as a patch**, into `OUTPUT_DIR/claude_fix.patch`:
```
git diff > OUTPUT_DIR/claude_fix.patch
```

Invoke the `patch-handoff` skill (`.claude/skills/patch-handoff/SKILL.md`)
to decide the PR title and write `OUTPUT_DIR/claude_pr_body.txt`.

**Write `OUTPUT_DIR/claude_result.json`** - the one manifest file this
skill produces when there's a code change, in one shot:
```json
{"pr_title": "[WIP] <one-line summary>"}
```
There is no base-branch decision to make here (unlike some other repos'
pipelines): a plain issue's patch always targets `develop-upstream`, and a
PR follow-up's always targets that PR's own branch - both already fixed by
the caller, so this manifest never includes a `pr_base` field at all.

## Step 4 — Write your response

Whether you ended up with a code change, an answer, or nothing actionable:
use the `Write` tool to write your response to
`OUTPUT_DIR/claude_response.txt` (substitute your literal `OUTPUT_DIR`
value). A deterministic workflow step posts this as a new comment on
`ISSUE_NUMBER` for you - **you never call `gh issue comment`/`gh pr
comment` yourself.**

Write it as:
```
<!-- tf-sync-claude-mention:INSTRUCTIONS_HASH -->
**You asked:** <quote INSTRUCTIONS verbatim, or a tight paraphrase if it was long>

<exactly one of:>
<your actual answer/findings - for a question, investigation, or
build/run request with no code change>
<or, if Step 3 ran:>
✅ Opening a draft PR with this change now - **not built or tested** (no
ROCm/GPU toolchain available here), see the PR description.
```
The marker is what Step 0 scans future comments for to know this exact
instruction was already attempted - substitute the literal
`INSTRUCTIONS_HASH` value, no other change.
