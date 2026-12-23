# Contributing

Open or reuse an issue for each user-facing change. Describe expectations,
failure conditions, affected versions, verification and rollback. Use a
working branch and include a final `Refs: #N` paragraph in each commit.
Start the pull request with the same reference. Record the tested revision,
changes, remaining limits and distribution path. A read-only reviewer checks
the final change against the base and issue before merge. A review recorded
on behalf of an independent reviewer by the author is a comment and does
not count as GitHub approval. Merge only after the checks pass. Confirm the
delivered revision before closing the issue.

Maintain both README files. Keep environment-specific configuration, model
files, logs and generated data outside Git. Test locally with
`python3 -IB -m unittest discover -v -s tests`. For GPU development follow
the [engine's exclusive lease rules](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/main/AGENTS.md).
The server must remain usable with this entire repository absent.
