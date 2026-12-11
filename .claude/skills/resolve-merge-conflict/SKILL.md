---
name: resolve-merge-conflict
description: Given a sync branch with unresolved merge-conflict markers left by merging tensorflow/tensorflow upstream into it, resolve every conflict directly in the working tree and write it out as a plain patch - never commits, pushes, or builds/tests anything itself, since this runs on a plain runner with no ROCm/GPU toolchain. The caller applies the patch to a clean copy, commits it, pushes it to a throwaway candidate branch, and dispatches check_patch.yml with a fixed "build everything, don't run it" command to confirm it actually compiles for real on the ROCm runner; if that fails, the caller redoes the merge from scratch and re-invokes this skill with that failure as feedback. Use when invoked by daily_upstream_sync.yml's create-sync-branch job, as a gate that runs before the sync PR is even opened - so a resolution is validated before any CI check depends on it.
argument-hint: "[ci-repo] [sync-branch] [upstream-ref] [attempt] [max-attempts]"
context: fork
agent: general-purpose
allowed-tools: Bash(git status *), Bash(git diff *), Bash(git log *), Bash(git show *), Bash(grep *), Bash(find *), Read, Grep, Glob, Write, Edit
---

# Resolve a daily sync's merge conflicts and write it out as a patch

The working tree is mid-merge: `tensorflow/tensorflow`'s `UPSTREAM_REF` has
just been merged into `SYNC_BRANCH`, and `git status` shows one or more
files with unresolved conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`).
The caller has already staged this exact conflicted content (`git add -A`,
markers and all) before invoking you - that's not a real resolution, it's
just the baseline your own `git diff` captures against, so that diff is a
clean, directly-applicable patch of only your resolution, not the entire
(huge) upstream merge.

## Arguments

The caller passes five values, space separated: `CI_REPO SYNC_BRANCH
UPSTREAM_REF ATTEMPT MAX_ATTEMPTS`. The invoking prompt also restates each
on its own labeled line - read the values from there.

- `CI_REPO` / `SYNC_BRANCH` / `UPSTREAM_REF`: context only - you don't push
  or open anything against them yourself.
- `ATTEMPT` / `MAX_ATTEMPTS`: which attempt this is. If you're on a late
  attempt with feedback showing the same resolution still doesn't build,
  stop repeating it (see the feedback block below).

The invoking prompt may also include a **PREVIOUS ATTEMPT FEEDBACK** block:
the build output from the last resolution attempt that `check_patch.yml`
actually tried to compile and found still broken (every attempt starts from
a freshly re-run `git merge`, so a previous attempt's edits are gone - only
this feedback carries forward). If present, read it before resolving again
- it's a real compiler/bazel error, not a guess.

## IMPORTANT: scope and safety

- **Never commit, push, stage anything (`git add`), or build/run anything
  yourself** - this runs on a plain runner with no ROCm/GPU toolchain at
  all. The caller applies your patch and builds it for real, on
  `linux-tensorflow-mi250-4`, in the same container the real per-PR CI
  uses - you only ever produce the patch.
- For each conflicted file, understand both sides before resolving: "ours"
  is ROCm's downstream changes already on `develop-upstream`, "theirs" is
  upstream tensorflow/tensorflow's new commits (`git log`/`git show` on
  either side's history, if the conflict hunk alone isn't enough context).
  Prefer keeping ROCm-specific code/build changes alongside upstream's new
  code rather than silently dropping either side - never resolve a conflict
  by blindly picking one side without checking whether the other side's
  change still matters.
- Resolve every conflicted file in this merge - don't leave some for a
  later attempt the way `triage-ci-fix` is allowed to pick one root cause
  at a time; a merge with any remaining `<<<<<<<` marker doesn't compile at
  all, so a partial resolution is no better than none.
- If you genuinely cannot resolve a conflict with confidence (the two sides
  changed the same logic in ways that don't obviously compose), prefer the
  side that keeps the code buildable with a `// TODO` noting what was
  dropped, over leaving markers in place - this gate retries automatically
  if that guess doesn't build clean, so a reasonable attempt beats no
  attempt.

## Output contract

Use the `Write`/`Edit` tools directly for the edits themselves - never a
Bash heredoc/`echo`/`cat >`.

1. **Resolve every conflicted file** directly in the working tree via
   `Edit`/`Write` - remove every marker, replace with the correct merged
   content. Do not `git add` anything.
2. **Capture it as a patch**, into `OUTPUT_DIR/claude_fix.patch`
   (substitute the literal path you were given at the top of your prompt -
   never reference a shell variable like `$RUNNER_TEMP` yourself, your Bash
   tool refuses any command that contains one):
   ```
   git diff > OUTPUT_DIR/claude_fix.patch
   ```
   This diffs your edited working tree against the conflicted baseline the
   caller already staged - exactly your resolution, nothing else. That's
   the only file you produce; the caller decides how to build/validate it.

If you cannot produce a resolution at all (see the fallback in "scope and
safety" above, which still always ends in *something* to capture), explain
in your final response why instead, so a human can look at `SYNC_BRANCH`
directly.
