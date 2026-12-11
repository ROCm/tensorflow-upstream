---
name: patch-handoff
description: How to write the PR title and body once a captured patch (claude_fix.patch) already exists. Read and followed by respond-to-issue, from its own Output contract for everything else - not meant to be invoked standalone.
---

# Writing the PR title and body

Assumes `OUTPUT_DIR/claude_fix.patch` already exists. This is only the
title/body-writing step - your own skill covers capturing the patch itself
and what happens afterward.

Decide the one-line PR title (`[WIP] <one-line summary of the fix>`) and
**fold it into your own skill's `claude_result.json` manifest as
`"pr_title"`**, via the `Write` tool - see your own Output contract for
exactly when and alongside what else you write that file; it is not a
separate file here.

Write the PR body with the `Write` tool, to this exact path (substitute
your literal `OUTPUT_DIR` value - never `$RUNNER_TEMP`, which your Bash
tool refuses to expand for you - see your own skill's safety notes for
why):
```
OUTPUT_DIR/claude_pr_body.txt
```

tensorflow-upstream has no PR template to fill in, so write a short,
free-form body instead - two or three sentences, not a lab notebook:

- **What changed and why** - the problem, not a restatement of the diff
  (a reviewer can already read the diff).
- **Whether it was actually built/tested**, and with what - name the
  specific target(s) and the one-line result (e.g. "`bazel test
  --config=rocm_ci_hermetic //tensorflow/core/kernels:foo_test`, red before
  this change, green after"), or say plainly that it was written from a
  code read only, with no build/test run.

Then one closing line disclosing how this was produced, with a link back
to the originating issue/PR comment, using exactly one of:
```
Verified by running <the specific target/command>, which <passed /
confirmed the fix>. Requested in <url>.
```
or, if it was not built/tested:
```
Not built or tested - written from a direct reading of the surrounding
code only. Requested in <url>.
```
`<url>` is the issue or PR comment that asked for this, given to you by
your own skill's arguments.
