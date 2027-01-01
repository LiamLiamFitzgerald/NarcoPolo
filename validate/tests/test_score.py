"""The held-out scoreboard's known answers (#567): the model that made the data wins, and nothing wins by a trick."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from core import io
from core.split import Split
from sim.worlds import START, constant_rate, known_plus_residual
from validate import score

SPLIT = Split(cutoff=START + timedelta(days=365), test_days=365)


def _table(test, mu, against, seed=0):
    return score.table(test, mu, against, 7, 500, 0.9, np.random.default_rng(seed))


def _world(seed):
    return known_plus_residual(seed, n_days=730, beta=0.05, hotspot_rate=0.5)


def _truth(w):
    def model(train, test, regions, split):
        residual = test["cell_id"].map(regions).map(w.truth["residual"])
        return (
            (w.truth["beta"] * test["ais_hours"] + residual) * test["exposure"] * test["p_detect"]
        )

    return model


def test_the_true_model_wins_and_the_engine_beats_every_baseline():
    """20 worlds that fit the engine's assumptions. The truth beats each baseline beyond its interval every time, and
    the fitted engine, which had to learn the same numbers, on average."""
    over_engine, totals = [], []
    for seed in range(20):
        w = _world(seed)
        test, mu = score.predict(
            w.looks, w.truth["regions"], SPLIT, score.MODELS | {"truth": _truth(w)}
        )
        t = _table(test, mu, "truth")
        assert (
            t.loc[["one rate", "rate per region", "rate per cell", "EWMA"], "gain_hi"] < 0
        ).all()
        assert (
            t.loc[["one rate", "rate per region", "rate per cell", "EWMA"], "loglik"].max()
            < t.loc["engine", "loglik"]
        )
        totals.append(t.loc["truth", ["actual", "expected"]].to_numpy(float))
        over_engine.append(-t["gain"]["engine"])
    assert np.mean(over_engine) > 0
    actual, expected = np.sum(totals, axis=0)
    assert abs(actual - expected) < 3 * np.sqrt(expected)  # Poisson: calibrated within 3 sigma


def test_nothing_beats_one_rate_when_there_is_only_one_rate():
    """30 worlds with one true rate: a finer baseline claims a win (90% interval above 0) in at most 5 of them."""
    wins = []
    for seed in range(30):
        w = constant_rate(seed, n_cells=40, n_days=730, rate=0.5)
        regions = pd.Series([f"r{i // 10}" for i in range(40)], index=w.cells["cell_id"])
        models = {k: score.MODELS[k] for k in ("one rate", "rate per region", "rate per cell")}
        t = _table(*score.predict(w.looks, regions, SPLIT, models), "one rate")
        wins.append(t["gain_lo"].drop("one rate") > 0)
    assert (pd.DataFrame(wins).sum() <= 5).all()


def test_shrinking_is_learned_from_how_much_places_differ():
    train = pd.DataFrame({"y": [20.0, 21.0, 19.0, 20.0], "exposure": 100.0, "p_detect": 1.0})
    place = pd.Series(list("abcd"))
    assert score._shrunk(train, place, 0.2).to_numpy() == pytest.approx(0.2, rel=0.01)
    apart = train.assign(y=[0.0, 5.0, 100.0, 400.0])
    rate = score._shrunk(apart, place, 1.26)
    assert rate["d"] == pytest.approx(4.0, rel=0.05)
    assert 0 < rate["a"] < 0.02  # never exactly zero


def test_a_model_never_sees_the_answers():
    w = _world(0)

    def nosy(train, test, regions, split):
        assert "y" not in test
        split.assert_train(train)
        train["y"] = 0.0  # its own copy: the next model gets the real one
        return np.ones(len(test))

    _, mu = score.predict(w.looks, w.truth["regions"], SPLIT, {"nosy": nosy, "flat": score.flat})
    assert (mu["flat"] > 0).all()


def test_the_interval_treats_looks_of_one_week_as_one_piece_of_evidence():
    """Ten copies of every look are no new evidence: the interval grows with the gain, not with its square root."""
    test, mu = score.predict(_world(1).looks, _world(1).truth["regions"], SPLIT, score.MODELS)
    once = _table(test, mu, "engine")
    ten = _table(pd.concat([test] * 10), pd.concat([mu] * 10), "engine")
    assert ten["gain_lo"].to_numpy() == pytest.approx(10 * once["gain_lo"].to_numpy())
    assert ten["cells_hi"].to_numpy() == pytest.approx(10 * once["cells_hi"].to_numpy())


def test_a_gain_made_in_one_cell_does_not_survive_redrawing_cells():
    days = pd.date_range("2026-01-01", periods=350).date
    test = pd.DataFrame(
        {"cell_id": [f"c{i % 7}" for i in range(350)], "date": days, "y": 0.0}
    ).assign(y=lambda t: (t["cell_id"] == "c0").astype(float))
    mu = pd.DataFrame({"a": 1 / 7, "b": np.where(test["cell_id"] == "c0", 0.9, 1 / 7)})
    t = _table(test, mu, "a").loc["b"].to_dict()
    assert t["gain_lo"] > 0 and t["cells_lo"] == pytest.approx(0)


def test_getting_only_the_level_wrong_moves_gain_but_not_where_gain():
    """More satellites lift every count alike; where_gain must not reward or punish a model for that."""
    w = _world(2)
    test, mu = score.predict(w.looks, w.truth["regions"], SPLIT, {"engine": score.engine_regions})
    t = _table(test, mu.assign(tripled=3 * mu["engine"]), "engine").loc["tripled"].to_dict()
    assert t["gain_hi"] < 0
    assert [t["where_gain"], t["where_lo"], t["where_hi"]] == pytest.approx([0, 0, 0], abs=1e-6)


def test_impossible_or_missing_predictions_fail_and_new_cells_are_dropped(caplog):
    w = _world(0)
    regions = w.truth["regions"]
    for bad, message in ((0.0, "impossible"), (np.nan, "finite"), (-1.0, "finite")):
        with pytest.raises(ValueError, match=message):
            score.predict(
                w.looks, regions, SPLIT, {"bad": lambda tr, te, r, s, v=bad: np.full(len(te), v)}
            )
    cell = w.looks["cell_id"].iloc[0]
    late = pd.to_datetime(w.looks["date"]) >= pd.Timestamp(SPLIT.cutoff)
    test, _ = score.predict(
        w.looks[(w.looks["cell_id"] != cell) | late], regions, SPLIT, {"flat": score.flat}
    )
    assert cell not in set(test["cell_id"])
    assert "never looked at before the cutoff" in caplog.text
    with pytest.raises(ValueError, match="no looks to score"):
        score.predict(w.looks, regions, Split(date(2030, 1, 1)), {"flat": score.flat})


def test_the_command_prints_every_model_for_both_sets_of_tracks(monkeypatch, capsys):
    monkeypatch.setattr(io, "read_stage", {"engine/looks": _world(0).looks}.__getitem__)
    score.main([])
    out = capsys.readouterr().out
    assert all(out.count(f"\n{name}  ") == 3 for name in score.MODELS)
    assert "old tracks" in out and "new tracks" in out
