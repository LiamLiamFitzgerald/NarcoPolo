# engine/ — engine v2, minimum version (#481)

Spec: `docs/specs/engine.md`. Shared context: `docs/shared.md`. Rules: `AGENTS.md`.

- Every function is a stub until its fill issue (linked from #481) lands. Fill one stub per PR; its test is already in `engine/tests/`. Remove its `xfail` marker and make it pass as written.
- Don't change a signature, schema or `engine:` config key in a fill PR; raise it on #481.
- Imports only `core` (tach). Tests may also import `sim.worlds`.
