# NarcoPolo

@AGENTS.md

There is no module ownership (#450): any branch may edit any folder. Specs are `docs/specs/P<n>.md` (one per area); shared context is `docs/shared.md`. The current work is engine v2 (#481, spec `docs/specs/engine.md`); the #448 cleanup is closed.

Use the `ponytail` skill (level full) for every coding task, and `ponytail-review` to review your own diff before opening a PR. Where ponytail conflicts with AGENTS.md or your spec, AGENTS.md and the spec win: every function still gets a simulator test, and every threshold still lives in `config.yaml`.

Before reading code to answer "how does X work / what calls Y", query the code graph: `graphify query "<question>" --budget 1500` (or `graphify explain "<name>"`, `graphify path "<a>" "<b>"`). If `graphify-out/` is missing or stale, rebuild it with `/graphify . --update` — it graphs code only (`.graphifyignore` excludes docs, so it costs no tokens). Never run graphify on `docs/`.

Useful commands: `make test`, `make sim`, `uv run pytest -q --tb=short <path>`, `uv run tach report <module>/` (what a module imports and who uses it — cheaper than reading code).
