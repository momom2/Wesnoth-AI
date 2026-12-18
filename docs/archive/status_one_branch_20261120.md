# `docs/status.md`: the repository as one branch and one folder (2026-11-19 and 2026-11-20)

Moved verbatim from `docs/status.md`, "Open", on 2026-12-18. The three
items described the repository and the desktop when the simple loop
moved to the main checkout (2026-11-20, that run's departure 8 in
`docs/simple_loop_prereg_20261117.md`): `main` the only branch,
`...\projects\wesnoth_ai` the only worktree, and the run on `main`'s
code. Since that run's departure 13 (written 2026-12-07), the chain
that runs the training plays from a worktree of its own,
`wesnoth_runs\worktrees\run-20261207`, pinned at a commit, so a change
to `main` does not reach it. `docs/status.md`, "Open", says so and keeps
the five `archive/*` tags' names.

---

- **The desktop's wheel is `main`'s again** (2026-11-20): both venvs hold
  the phase-39 wheel, installed when the simple loop moved to the main
  checkout (its departure 8). The run now plays from
  `...\projects\wesnoth_ai` on `main`'s code, so a change to the working
  tree's files there reaches the run at its next tool. Work on a branch
  goes in a worktree of its own.
- `main` was pushed on 2026-11-19, on the user's word.
- **The repository is one branch and one folder since 2026-11-20,** on the
  user's word ("So the repo is clean."). `main` is the only branch, here
  and on GitHub, and `...\projects\wesnoth_ai` the only worktree.
  - Every branch `main` holds was deleted.
  - The five branches `main` does not hold were tagged and the tags
    pushed before they were deleted: `archive/feature/lean-rounds`,
    `archive/feature/fixed-step-rounds`,
    `archive/feature/local-gpu-stage1`, `archive/feature/int8-linear` (6
    commits) and `archive/feature/async-replies` (4). Where this file
    names one of those branches, the tag of that name holds it;
    `git worktree add <folder> archive/<name>` brings its files back.
  - The log files the removed folders held untracked are in
    `C:\Users\momom2\wesnoth_runs\worktree_leftovers`.
  - The run's own worktree went last, after the run had moved.
