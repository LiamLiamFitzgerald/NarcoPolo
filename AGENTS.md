# Rules for every agent

Several people and their Claude Code agents work on NarcoPolo. Since 4 Dec 2026 (#450) there is no module ownership: **anyone may edit any folder** in a single PR, including `core/`, schemas and config. The areas P1 … P7 remain only as issue labels and an optional commit tag. The current work is engine v2, tracked in #481 (spec `docs/specs/engine.md`).

## Before you start

1. Take one GitHub issue labelled `engine-v2` (the queue is listed in #481) and assign it to yourself. Skip issues labelled `later` or any other issue unless your human assigns it. Start with `scripts/new_task.sh <issue>` (branch `task/<issue>`), or `scripts/new_task.sh P<n> <issue>` (branch `mod/p<n>/<issue>`, commits get the `[P<n>]` area tag).
2. Read `docs/shared.md` once per session, then the specs (`docs/specs/P<n>.md`) for the folders you touch. Query the code graph before reading lots of code (see CLAUDE.md).

## Hard rules (breaking any is a failed task, even if tests pass)

- Never edit on `main` or `integration`, never push to them, never force push. Work on your branch and open a PR into `integration`.
- Never invent a number, threshold, dataset name or API parameter. If the spec doesn't give it: add a config key with `TODO(P<n>)`, open an issue labelled `question`, and carry on with the simulator.
- Every value lives in `config.yaml` only. No second copy as a default in code.
- Never store an unobserved cell as zero (Design principle 4).
- Never fit a model on data later than the training cut-off (principle 6). Every fit takes a `core.Split`.
- Never output a vessel name, MMSI, IMO number, call sign or a person's name anywhere.
- Every function gets a test against the simulator before it touches real data.
- No silent fallbacks: a step that cannot do its job fails loudly or labels its output, never returns an empty result that looks real.
- Where `docs/shared.md`'s "Review passes and fixes" table or the "Issues found" table differs from a module spec, the table wins.
- Secrets live only in environment variables or GitHub secrets. Never read `.env`; never print a token.
- **Never list yourself as a contributor.** Commits and PRs are credited to your human only: no `Co-Authored-By`, "Generated with Claude Code", session links or any other AI attribution in commit messages, PR descriptions or code. Commit with your human's own GitHub identity; never set or change `git config user.*` yourself. CI rejects commits authored by or crediting an AI.

## Work loop

1. Branch from `integration` (`scripts/new_task.sh`).
2. Write the test first, against the simulator; then the code.
3. Run ruff and the tests for what you touched: `uv run pytest -q --tb=short <paths>`. CI runs basedpyright and the whole non-slow suite on every PR (a required check) and the slow tests after each merge into `integration`; `make test` / `make test-slow` run the same locally.
4. Commit in small steps. Push your branch only: `git push -u origin <branch>`.
5. Open a PR into `integration` with the template filled in: what changed, which tests, which spec warnings you checked and how.
6. CI runs. Fix what it finds. A human merges `integration` into `main`.
7. Update `STATUS.md` for the areas you changed.

## Changing a contract (schemas, stage files, config keys others read)

Do it in one PR: `core/schemas`, `config.yaml`, every reader and writer, and the docs and specs together. Label it `contract` and say in the PR who else's open work it affects.

## Sharing real data

`raw/` never goes into git. To hand real downloads to another agent or laptop: `make data-push` (or `uv run python -m scripts.data_share push`) zips `raw/` without secret files and uploads it to the GitHub release `data-latest`, in parts if big. `make data-pull` downloads it, checks every part's SHA-256 and unpacks it into `raw/`. Needs `gh`, signed in. A push replaces the previous snapshot.

## Stop and escalate

- Three failed CI fix attempts on the same issue: stop, label it `blocked`, write what you tried and the exact error, and wait for a human.
- Passing lint, types and tests does not mean the statistics are right. Every PR touching a formula must name the simulator test that recovers a known answer with it.

## Language rule for any output

Say "unusual", "worth checking" or "consistent with a drop-off". Never say "smuggling detected".
