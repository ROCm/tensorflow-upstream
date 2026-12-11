---
name: already-handled-check
description: Check whether a given marker string is already present in an issue or PR's comments, to avoid repeating work that's already done. Read and followed as the first step by respond-to-issue - not meant to be invoked standalone.
---

# Already-handled marker check

<!-- used by: respond-to-issue, as its own first step -->

<!-- triage-ci-fix does NOT use this skill - its caller, triage_debug_pr.yml,
already does this same check once, deterministically, before the skill is
even invoked, since triage-ci-fix never posts a marker comment itself (it
only writes files; the workflow posts). -->

Assumes the calling skill has already handed you a marker string to
substitute and the `<CI_REPO>`/`<ISSUE_NUMBER>` to check against (for a PR,
`<ISSUE_NUMBER>` is just the PR number - GitHub represents a PR as an issue
for the comments API) - this only runs as a first step, before anything else
happens, not standalone. Read and follow it from the task skill that
pointed you here, substituting that skill's own marker string (given below
each caller's own pointer to this file).

```
gh api --paginate repos/<CI_REPO>/issues/<ISSUE_NUMBER>/comments
```

Check whether any comment's `body` already **contains**, anywhere, your
marker string (substitute the literal values you were given exactly as
specified - instructions hash, whichever your marker format needs - no
other change to the text). If one does:

- **Stop here - do not repeat the work, and make no GitHub writes at all.**
  The result is already sitting in that comment for anyone to read; there's
  nothing to add.

If a *different* marker for this same skill is present instead (e.g. a
different instructions hash), that's a previous, different invocation that
was already handled - leave its comment alone and proceed to act on the
current one.

If no matching marker is present at all, proceed with the rest of your
skill. Keep the fetched comments around - later steps often need to read
them again.
