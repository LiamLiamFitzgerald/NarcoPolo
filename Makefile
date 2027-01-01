.PHONY: fetch sim all validate validate-quick engine area score demo test test-slow data-push data-pull real-smoke

fetch:  ## the only command that uses the network
	uv run python -c "from core.config import load; from ingest import fetch_all; fetch_all(load()[0])"

sim:  ## synthetic region with known truth: raw/, stages up to forecast/expected (fuse/* comes from make all, #428)
	uv run python -m sim

all:  ## reference -> coverage -> validate.injection (p_boat training) -> detect -> match -> aggregate -> forecast -> detectors -> fuse -> patrol -> export
	uv run python -m scripts.run_all  # one step or a few: uv run python -m scripts.run_all --steps detect,match

engine:  ## engine v2 on everything up to the snapshot date: engine/looks, regions, maps, evidence (docs/specs/engine.md)
	uv run python -m engine

area:  ## the engine on another coast of config areas, with a rough coastline: make area AREA=holland CUTOFF=2026-11-26 (#641)
	@test -n "$(AREA)" -a -n "$(CUTOFF)" || (echo "make area AREA=<name in config areas> CUTOFF=<YYYY-MM-DD>"; exit 1)
	NARCO_AREA=$(AREA) NARCO_DATA=data/areas/$(AREA) uv run python -m reference.rough
	NARCO_AREA=$(AREA) NARCO_DATA=data/areas/$(AREA) uv run python -m engine $(CUTOFF)

validate:  ## reports/validation.json (~35 min on the simulator)
	uv run python -m validate

validate-quick:  ## the same report with the reduced counts in config validate.quick; marked "mode": "quick"
	uv run python -m validate --quick

score:  ## held-out scoreboard: which model of engine/looks, fitted on the first year, predicts the second best (#567)
	uv run python -m validate.score

demo:  ## make all on top of an existing reports/validation.json (never runs validate)
	uv run python -m scripts.demo

data-push:  ## zip raw/ (no secrets) and upload it to the GitHub release data-latest
	uv run python -m scripts.data_share push

data-pull:  ## download release data-latest, check it, unpack into raw/
	uv run python -m scripts.data_share pull

real-smoke:  ## make all on simulator data rewritten into P2's real file layout (scratch folders); --stand-in patches known crashes
	uv run python -m scripts.real_smoke

test:
	uv run ruff check .
	uv run ruff format --check .
	uv run basedpyright
	uv run tach check
	uv run pytest -q --tb=short -n auto --dist worksteal

test-slow:  ## the slow tests (whole simulated seasons); CI runs them after merges
	uv run pytest -q --tb=short -n auto --dist worksteal -m slow
