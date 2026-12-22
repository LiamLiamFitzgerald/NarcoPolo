import json

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from sim.simulate import simulate
from validate import (
    calibration,
    evaluate,
    interval_coverage,
    not_run,
    recall_curve,
    run,
    simulator_recovery,
    wilson,
    write_report,
)


@pytest.fixture(scope="module")
def sim_world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("w")
    mp = pytest.MonkeyPatch()
    mp.setenv("NARCO_DATA", str(tmp / "data"))
    mp.setenv("NARCO_REPORTS", str(tmp / "reports"))
    simulate(load(io.CONFIG_PATH)[0], 20261127)
    from scripts.run_all import main as run_all

    run_all(["detectors", "fuse"])  # the real fuse/sites; the simulator writes none (#428)
    yield tmp
    mp.undo()


def test_wilson_known_values():
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert wilson(0, 10)[0] == 0.0 and abs(wilson(0, 10)[1] - 0.2775) < 1e-3
    assert wilson(0, 0) == (0.0, 1.0)


def test_calibration_recovers_a_calibrated_forecast_and_merges_thin_bins():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    table, brier = calibration(p, rng.random(20000) < p)
    assert len(table) == 10 and (table["mean_pred"] - table["observed"]).abs().max() < 0.05
    assert abs(brier - 1 / 6) < 0.01  # Brier of a calibrated uniform forecast
    thin, _ = calibration(np.array([0.05] * 30 + [0.55] * 5 + [0.95] * 30), np.zeros(65))
    assert (thin["n"] >= 20).all() and thin["n"].sum() == 65


def test_interval_coverage_of_the_true_poisson_rates_on_slowdowns(sim_world):
    obs, exp = io.read_stage("aggregate/observed"), io.read_stage("forecast/expected")
    fine = obs["level"] == 2000
    cov = interval_coverage(
        exp[exp["event_type"] == "slowdown"], obs[fine & (obs["event_type"] == "slowdown")]
    )
    assert (
        0.88 <= cov <= 0.92
    )  # PIT coverage of the true rates is about 0.9 (the raw count measure gave ~0.99)


def _frames(C, mu, phi):
    n = len(C)
    key = {
        "cell_id": [f"c{i}" for i in range(n)],
        "date": ["2026-11-01"] * n,
        "event_type": "slowdown",
    }
    obs = pd.DataFrame({**key, "count": C, "exposure": 1.0})
    exp = pd.DataFrame({**key, "mu": mu, "phi": phi, "fold": pd.array([0] * n, dtype="Int64")})
    return exp, obs


def test_pit_coverage_is_the_target_level_for_the_true_poisson_and_nb_rates():
    # #226 known answer: counts drawn from the forecast itself cover 90%, even at tiny mu where P(0) > 0.95
    rng = np.random.default_rng(0)
    mu = rng.choice([0.004, 0.05, 0.5, 3.0], 200_000)
    exp, obs = _frames(rng.poisson(mu).astype(float), mu, 1.0)
    assert interval_coverage(exp, obs, 0.9) == pytest.approx(0.9, abs=0.005)
    from scipy.stats import poisson

    lo, hi = poisson.ppf(0.05, mu), poisson.ppf(0.95, mu)
    raw = ((obs["count"] >= lo) & (obs["count"] <= hi)).mean()
    assert (
        raw > 0.95
    )  # the old "count in [lo90, hi90]" measure: well above 0.9 for a calibrated forecast
    phi = 3.0  # negative binomial, variance phi * mu
    nb = rng.negative_binomial(mu / (phi - 1), 1 / phi).astype(float)
    exp, obs = _frames(nb, mu, phi)
    assert interval_coverage(exp, obs, 0.9) == pytest.approx(0.9, abs=0.005)


def test_pit_coverage_sees_intervals_that_are_too_wide():
    rng = np.random.default_rng(1)
    mu = rng.choice([0.5, 3.0], 100_000)
    exp, obs = _frames(
        rng.poisson(mu).astype(float), mu, 4.0
    )  # phi overstated: the forecast is too spread out
    assert interval_coverage(exp, obs, 0.9) > 0.95
    backtest_only = exp.assign(fold=pd.array([1] * len(exp), dtype="Int64"))
    assert np.isnan(
        interval_coverage(backtest_only, obs, 0.9)
    )  # backtest folds are not the live forecast


def test_recall_curve_counts_every_boat_in_a_footprint(sim_world):
    truth = pd.read_parquet(io.truth_path())
    det = io.read_stage("detect/detections")
    calm = io.read_stage("coverage/exposure").groupby("pass_id")["calm"].first().to_dict()
    r = recall_curve(det, truth, calm)
    inside = truth[
        (truth["kind"] != "drop") & (truth["pass_index"] >= 0) & (truth["length_m"] < 24)
    ]
    assert r["n"].sum() == len(inside) and len(r) == 8
    seen = r[r["n"] > 0]
    assert ((seen["lo"] <= seen["recall"]) & (seen["recall"] <= seen["hi"])).all()
    # recall of boats the simulator really detected is high, and longer boats are easier
    assert (
        r[r["length_bin"] == "12-15"]["detected"].sum() / r[r["length_bin"] == "12-15"]["n"].sum()
        > r[r["length_bin"] == "<8"]["detected"].sum() / r[r["length_bin"] == "<8"]["n"].sum()
    )


def test_detect_prob_report_on_the_simulator(sim_world):
    from validate.detect_prob import _report

    with pytest.warns(UserWarning, match="cannot be checked"):  # simulated small boats are 6-15 m
        rep = json.loads(_report().read_text())
    assert rep["dropped"] == ["incidence_deg"]  # no per-boat incidence angle in the simulator
    assert set(rep["coef"]) == {"const", "log_length_m", "wind_ms"}
    assert rep["coef"]["log_length_m"]["lo"] > 0 and rep["coef"]["wind_ms"]["hi"] < 0
    assert sum(r["n"] for r in rep["recall_by_length"]) == rep["n"] > 0
    assert rep["realism_anchor"]["status"] == "no_data"
    assert rep["mean_p_detect"] and all(v is None for v in rep["mean_p_detect"].values())


def test_simulator_recovery_ranks_the_real_fuse_sites_and_finds_the_rates(sim_world):
    """#428: the rank comes from fuse.run's own fuse/sites. On the default world the pick-ups are 6-15 m and almost
    never detected (#266), so the planted site need not rank first; the rank must be the one in the stage file."""
    rec = simulator_recovery()
    sites = io.read_stage("fuse/sites").sort_values("S", ascending=False).reset_index(drop=True)
    drop = pd.read_parquet(io.truth_path()).query("kind == 'drop'").iloc[0]
    near = np.hypot(sites["x_m"] - drop["x_m"], sites["y_m"] - drop["y_m"]) <= 3000
    assert rec["n_sites"] == len(sites) > 0 and near.any()
    assert rec["planted_site_rank"] == int(np.flatnonzero(near)[0]) + 1
    for event_type, ratio in rec["observed_over_expected"].items():
        assert 0.8 <= ratio <= 1.2, event_type


@pytest.mark.slow
def test_run_writes_a_report_with_every_key(sim_world, monkeypatch):
    # fuse is real since #184, so the report's null test now runs fuse on shifted data; 2 runs keep this test
    # quick (make validate keeps the spec's 200; validate/tests/test_null.py tests the null test itself)
    import functools

    import validate.checks
    from validate.null import null_test

    monkeypatch.setattr(validate.checks, "null_test", functools.partial(null_test, runs=2))
    # L6 runs whole simulated seasons through the real pipeline (tens of minutes); validate/tests/test_policy.py
    # covers it, and this test checks the report's keys and blocks, so the policy block is left out here
    monkeypatch.setattr(validate.checks, "policy_block", dict)
    monkeypatch.setattr(
        validate.checks, "_learning", lambda q: {}
    )  # test_learning_writes_signals_then_the_site_model_with_the_same_seeds covers it
    monkeypatch.setattr(
        validate.checks, "visible_recovery", lambda: {"planted_site_rank": None}
    )  # test_recovery covers it
    path = run()
    rep = json.loads(path.read_text())
    assert {"recall", "injection", "skill", "calibration", "brier", "null"} <= set(rep)
    null = rep["null"]
    assert null["runs"] == 2 and 0 <= null["share_with_any_flag"] <= 1
    assert null["lo"] <= null["share_with_any_flag"] <= null["hi"]
    # the verdict must match the rank it reports; the old scoring does not recover the site (#479, engine v2 #481)
    rank = rep["recovery"]["planted_site_rank"]
    assert rank >= 1 and 0 <= rep["brier"] <= 1
    if rank > load(io.CONFIG_PATH)[0]["validate"]["recovery_max_rank"]:
        assert rep["checks"]["recovery"]["result"] == "fail" and rep["passed"] is False
    assert rep["checks"]["recall"]["result"] == "reported"
    assert rep["checks"]["skill"]["rule"].endswith(
        "not applicable: simulator (DECISIONS 27 Nov 19:20, #437)"
    )
    assert rep["passed"] is (all(c["result"] != "fail" for c in rep["checks"].values()))


@pytest.mark.slow
def test_quick_mode_has_the_full_keys_and_says_quick(sim_world, monkeypatch):
    """#343: quick swaps in the validate.quick counts; slow parts are stubbed to record what they were given
    (their own tests cover them)."""
    import validate.checks

    seen: dict[str, object] = {}

    def null_test(runs=200):
        seen["runs"] = runs
        return {"runs": runs, "share_with_any_flag": 0.0, "lo": 0.0, "hi": 0.1}

    def policy_block(n_seeds=None):
        seen["seeds"] = n_seeds
        return {}

    def backtest(event_type, n_folds=None):
        seen[event_type] = n_folds
        return pd.DataFrame(
            [
                {
                    "event_type": event_type,
                    "model": "ewma",
                    "chosen": True,
                    "mean": -0.1,
                    "min": -0.2,
                    "max": 0.0,
                }
            ]
        )

    monkeypatch.setattr(validate.checks, "null_test", null_test)
    monkeypatch.setattr(validate.checks, "policy_block", policy_block)
    monkeypatch.setattr(validate.checks, "backtest", backtest)
    monkeypatch.setattr(validate.checks, "visible_recovery", lambda: {"planted_site_rank": 1})
    monkeypatch.setattr(validate.checks, "injection_from_config", lambda: pd.DataFrame())

    def write_signals_report(seeds):
        seen["learn_seeds"] = len(seeds)
        path = sim_world / "signals.json"
        path.write_text(json.dumps({"merged": [["oe"]]}))
        return path

    monkeypatch.setattr(validate.checks, "write_signals_report", write_signals_report)
    monkeypatch.setattr(
        validate.checks,
        "fit_site_model",
        lambda regimes, seeds: {"rung": 0, "features": [], "metrics": {}},
    )
    full = json.loads(run().read_text())
    seen.clear()
    quick = json.loads(run(quick=True).read_text())
    q = load(io.CONFIG_PATH)[0]["validate"]["quick"]
    assert full["mode"] == "full" and quick["mode"] == "quick"
    assert set(quick) == set(full)
    assert seen == {
        "runs": q["null_runs"],
        "seeds": q["policy_seeds"],
        "learn_seeds": q["learn_seeds"],
        "slowdown": q["n_folds_slowdown"],
        "dark_small": q["n_folds_small"],
    }
    assert (
        "not run" in quick["recovery_visible_pickups"]
    )  # visible_worlds 0 skips that world, and says so
    assert quick["checks"]["recovery_visible_pickups"]["result"].startswith("not run: quick mode")


def _results(**over):
    """A report's blocks as run() gives them, with values that pass every rule on the simulator."""
    base = {
        "recall": pd.DataFrame({"recall": [0.5]}),
        "injection": pd.DataFrame(),
        "calibration": pd.DataFrame(),
        "brier": 0.1,
        "interval_coverage": 0.9,
        "recovery": {
            "planted_site_rank": 1,
            "observed_over_expected": {"slowdown": 1.1, "dark_small": 0.85},
        },
        "recovery_visible_pickups": not_run("quick mode"),
        "null": {"runs": 20, "share_with_any_flag": 0.05, "lo": 0.01, "hi": 0.2},
        "skill": pd.DataFrame(
            [
                {
                    "event_type": "slowdown",
                    "model": "ewma",
                    "chosen": True,
                    "mean": -0.1,
                    "min": -0.2,
                    "max": 0.0,
                },
                {
                    "event_type": "slowdown",
                    "model": "glm",
                    "chosen": False,
                    "mean": -0.3,
                    "min": -0.4,
                    "max": -0.2,
                },
            ]
        ),
        "power": {},
        "policy": {},
        "fixed_targets": [],
        "learning": {},
    }
    return base | over


def test_every_rule_passes_on_good_numbers_and_report_only_blocks_say_reported():
    c = evaluate(_results(), simulated=True)
    assert {k: v["result"] for k, v in c.items() if v["result"] not in ("pass", "reported")} == {
        "recovery_visible_pickups": "not run: quick mode"
    }
    assert c["recall"]["result"] == "reported" and c["recovery"]["result"] == "pass"


def test_negative_skill_is_expected_on_the_simulator_but_fails_on_real_data():
    """docs/specs/P1.md Backtest; DECISIONS 27 Nov 19:20 and #437: skill > 0 is a real-data rule only."""
    assert evaluate(_results(), simulated=True)["skill"]["result"] == "pass"
    real = evaluate(_results(), simulated=False)["skill"]
    assert real["result"] == "fail" and real["value"] == {"slowdown": -0.1}
    nan = _results()["skill"].assign(mean=float("nan"))
    assert (
        evaluate(_results(skill=nan), simulated=True)["skill"]["result"] == "fail"
    )  # finite is still required


@pytest.mark.parametrize(
    ("block", "value"),
    [
        (
            "recovery",
            {"planted_site_rank": 2, "observed_over_expected": {"slowdown": 1.0}},
        ),  # spec: ranks 1st
        (
            "recovery",
            {"planted_site_rank": 1, "observed_over_expected": {"slowdown": 1.25}},
        ),  # spec: within 20%
        ("recovery", {"planted_site_rank": None, "observed_over_expected": {"slowdown": 1.0}}),
        (
            "null",
            {"runs": 20, "share_with_any_flag": 0.4, "lo": 0.2, "hi": 0.6},
        ),  # clearly above q = 0.1
        ("null", {"runs": 0, "share_with_any_flag": None, "lo": 0.0, "hi": 1.0}),
    ],
)
def test_a_broken_rule_fails(block, value):
    assert evaluate(_results(**{block: value}), simulated=True)[block]["result"] == "fail"


def test_interval_coverage_is_reported_until_a_tolerance_is_set():
    c = evaluate(_results(interval_coverage=0.5), simulated=True)["interval_coverage"]
    assert load(io.CONFIG_PATH)[0]["validate"]["interval_coverage_tol"] is None  # TODO(P1) #427
    assert c["result"] == "reported" and c["value"] == 0.5


def test_report_refuses_a_missing_block_instead_of_filling_it(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_REPORTS", str(tmp_path))
    with pytest.raises(KeyError, match="null"):
        write_report({k: v for k, v in _results().items() if k != "null"})
    rep = json.loads(write_report(_results(null=not_run("no fuse"))).read_text())
    assert rep["null"] == {"not run": "no fuse"}
    assert (
        evaluate(_results(null=not_run("no fuse")), simulated=True)["null"]["result"]
        == "not run: no fuse"
    )


def test_report_turns_nan_into_null(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_REPORTS", str(tmp_path))
    rep = json.loads(
        write_report(
            _results(brier=float("nan"), recall=pd.DataFrame({"recall": [np.nan, 0.5]}))
        ).read_text()
    )
    assert rep["brier"] is None and rep["recall"] == [{"recall": None}, {"recall": 0.5}]


def test_learning_writes_signals_then_the_site_model_with_the_same_seeds(monkeypatch, tmp_path):
    """#429: make validate runs L2 then L4 (train reads signals.json's merged groups), on learn.n_seeds_quick seeds,
    or validate.quick.learn_seeds in quick mode."""
    import validate.checks

    calls = []

    def write_signals_report(seeds):
        calls.append(("signals", seeds))
        (tmp_path / "signals.json").write_text(json.dumps({"merged": [["midp", "oe"], ["link"]]}))
        return tmp_path / "signals.json"

    def fit_site_model(regimes, seeds):
        calls.append(("train", seeds))
        return {"rung": 1, "features": ["midp"], "metrics": {"n": 1}, "weights": [0.5]}

    monkeypatch.setattr(validate.checks, "write_signals_report", write_signals_report)
    monkeypatch.setattr(validate.checks, "fit_site_model", fit_site_model)
    cfg = load(io.CONFIG_PATH)[0]
    full = validate.checks._learning(None)
    n = cfg["learn"]["n_seeds_quick"]
    assert calls == [("signals", list(range(n))), ("train", list(range(n)))]
    assert full == {
        "seeds": list(range(n)),
        "merged": [["midp", "oe"], ["link"]],
        "site_model": {"rung": 1, "features": ["midp"], "metrics": {"n": 1}},
    }
    calls.clear()
    validate.checks._learning(cfg["validate"]["quick"])
    assert calls[0][1] == list(range(cfg["validate"]["quick"]["learn_seeds"]))
