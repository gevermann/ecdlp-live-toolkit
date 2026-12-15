---
description: Require feature branches and Pull Requests for the public ecdlp-live-toolkit repo
---

# Git & PR Policy

- **Public repository (`ecdlp-live-toolkit`):** Never push directly to `main`. Always create a feature branch, commit changes there, push the branch, and open a Pull Request via `gh pr create` so CI and review run before merging.
- **Private repository (`private/`):** Local-only repository (no remote); committing directly on `main` is fine.
