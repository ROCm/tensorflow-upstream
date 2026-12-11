---
name: resolve-merge-conflict
description: Given a sync branch whose merge of tensorflow/tensorflow upstream was committed with its conflict markers left in place (a single commit, already pushed, with a real PR already open against it), resolve every conflict and write it out as a plain patch - never commits, pushes, or builds/tests anything itself, since this runs on a plain runner with no ROCm/GPU toolchain. The caller applies the patch, commits it as a new commit on the same branch, and pushes - a single attempt, not a retry loop; whatever happens next (clean or still broken) flows into the sync PR's real checks and the normal debug-PR/triage path, same as any other CI failure. Use when invoked by daily_upstream_sync.yml's resolve-conflicts job.
argument-hint: "[ci-repo] [sync-branch] [upstream-ref]"
context: fork
agent: general-purpose
allowed-tools: Bash(git status *), Bash(git diff *), Bash(git log *), Bash(git show *), Bash(grep *), Bash(find *), Read, Grep, Glob, Write, Edit
---

# Resolve a daily sync's merge conflicts and write it out as a patch

The working tree is a plain, already-committed checkout of `SYNC_BRANCH` -
merging `tensorflow/tensorflow`'s `UPSTREAM_REF` left one or more files with
literal conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`) in their
committed content (`git grep -n '^<<<<<<< '` finds them). This is not a live
git merge-conflict state - it's already a normal commit, just one that
doesn't compile yet - so a plain `git diff` against `HEAD` is all you need
to capture your resolution; there's no special baseline to worry about.

## Arguments

The caller passes three values, space separated: `CI_REPO SYNC_BRANCH
UPSTREAM_REF`. The invoking prompt also restates each on its own labeled
line - read the values from there. All three are context only - you don't
push or open anything against them yourself.

## IMPORTANT: scope and safety

- **Never commit, push, stage anything (`git add`), or build/run anything
  yourself** - this runs on a plain runner with no ROCm/GPU toolchain at
  all. The caller applies your patch and commits it; whether it then
  actually builds is confirmed later, by the sync PR's own real checks
  (and, if it doesn't, the normal debug-PR/triage path - not by you, and
  not before your patch is applied).
- For each conflicted file, understand both sides before resolving: "ours"
  is ROCm's downstream changes already on `develop-upstream`, "theirs" is
  upstream tensorflow/tensorflow's new commits (`git log`/`git show` on
  either side's history, if the conflict markers alone aren't enough
  context). Prefer keeping ROCm-specific code/build changes alongside
  upstream's new code rather than silently dropping either side - never
  resolve a conflict by blindly picking one side without checking whether
  the other side's change still matters.
- Resolve every conflicted file you find - a partial resolution leaves
  markers behind, which doesn't compile at all, so it's no better than none.
- This is a single attempt, not a retry loop - there's no "try again" after
  you. If you genuinely cannot resolve a conflict with confidence (the two
  sides changed the same logic in ways that don't obviously compose),
  prefer the side that keeps the code buildable with a `// TODO` noting
  what was dropped, over leaving markers in place - the normal debug-PR/
  triage path (a second, independent attempt with real CI failures to go
  on) is a better fallback than guaranteed markers.

## Output contract

Use the `Write`/`Edit` tools directly for the edits themselves - never a
Bash heredoc/`echo`/`cat >`.

1. **Resolve every conflicted file** directly in the working tree via
   `Edit`/`Write` - remove every marker, replace with the correct merged
   content. Do not `git add` or commit anything.
2. **Capture it as a patch**, into `OUTPUT_DIR/claude_fix.patch`
   (substitute the literal path you were given at the top of your prompt -
   never reference a shell variable like `$RUNNER_TEMP` yourself, your Bash
   tool refuses any command that contains one):
   ```
   git diff > OUTPUT_DIR/claude_fix.patch
   ```
   This diffs your edited working tree against `HEAD` (the committed,
   still-conflicted state) - exactly your resolution, nothing else. That's
   the only file you produce; the caller applies and commits it.

If you cannot produce a resolution at all, write no patch, and explain in
your final response why instead, so a human can look at `SYNC_BRANCH`
directly - the conflicted commit is already visible there either way.
