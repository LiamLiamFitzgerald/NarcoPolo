"""Independent checks on our numbers. Reads the simulator truth; never tunes a module's thresholds."""

import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core import io
from core.config import load, section
from core.grid import any_within
from core.stats import nb_sf
from validate.backtest import backtest
from validate.fixed_targets import block as fixed_targets_block
from validate.injection import from_config as injection_from_config
from validate.null import null_test
from validate.policy import _block as policy_block
from validate.power import _power_block
from validate.signals import write_signals_report
from validate.train import fit_site_model

LENGTH_BINS = [("<8", 0, 8), ("8-12", 8, 12), ("12-15", 12, 15), ("15-24", 15, 24)]
KEYS = ("recall", "injection", "skill", "calibration", "brier", "null")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, z2 = k / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # exact at the ends: rounding left lo = 4e-19 above a recall of 0 once fishing boats joined the 8-12 m bin (#346)
    return (0.0 if k == 0 else max(0.0, centre - half)), (
        1.0 if k == n else min(1.0, centre + half)
    )


def _boat_hits(detections: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """True boats under 24 m inside a pass footprint, with pass_id and hit = a non-ghost detection of that pass within 300 m."""
    boats = truth[
        (truth["kind"] != "drop") & (truth["pass_index"] >= 0) & (truth["length_m"] < 24)
    ].copy()
    boats["pass_id"] = [f"pass_{i:03d}" for i in boats["pass_index"]]
    boats["hit"] = False
    real = detections[~detections["ghost"]]
    for pid, grp in boats.groupby("pass_id"):
        d = real[real["pass_id"] == pid]
        boats.loc[grp.index, "hit"] = any_within(
            grp[["x_m", "y_m"]].to_numpy(), d[["x_m", "y_m"]].to_numpy(), 300.0
        )
    return boats


def recall_curve(
    detections: pd.DataFrame, truth: pd.DataFrame, calm_by_pass: Mapping[Any, bool]
) -> pd.DataFrame:
    """Recall of true boats inside a pass footprint: detected = a non-ghost detection of that pass within 300 m."""
    boats = _boat_hits(detections, truth)
    boats["sea_state"] = ["calm" if calm_by_pass[p] else "rough" for p in boats["pass_id"]]
    rows = []
    for label, lo, hi in LENGTH_BINS:
        for state in ("calm", "rough"):
            g = boats[
                (boats["length_m"] >= lo) & (boats["length_m"] < hi) & (boats["sea_state"] == state)
            ]
            k, n = int(g["hit"].sum()), len(g)
            lo_, hi_ = wilson(k, n)
            rows.append(
                {
                    "length_bin": label,
                    "sea_state": state,
                    "n": n,
                    "detected": k,
                    "recall": k / n if n else None,
                    "lo": lo_,
                    "hi": hi_,
                }
            )
    return pd.DataFrame(rows)


def calibration(
    pred: np.ndarray, outcome: np.ndarray, bins: int = 10, min_n: int = 20
) -> tuple[pd.DataFrame, float]:
    """Reliability table and Brier score. A bin with fewer than min_n rows is merged into the next one."""
    pred, outcome = np.asarray(pred, float), np.asarray(outcome, float)
    idx = np.minimum((pred * bins).astype(int), bins - 1)
    raw = [
        (
            b / bins,
            (b + 1) / bins,
            int((idx == b).sum()),
            pred[idx == b].sum(),
            outcome[idx == b].sum(),
        )
        for b in range(bins)
    ]
    merged: list[list[float]] = []
    carry: list[float] | None = None
    for lo, hi, n, sp, so in raw:
        if n == 0 and carry is None:
            continue
        cur = (
            [lo, hi, n, sp, so]
            if carry is None
            else [carry[0], hi, carry[2] + n, carry[3] + sp, carry[4] + so]
        )
        carry = None if cur[2] >= min_n else cur
        if carry is None:
            merged.append(cur)
    if carry is not None:  # a short tail joins the previous bin
        if merged:
            prev = merged[-1]
            merged[-1] = [
                prev[0],
                carry[1],
                prev[2] + carry[2],
                prev[3] + carry[3],
                prev[4] + carry[4],
            ]
        else:
            merged.append(carry)
    table = pd.DataFrame(
        [
            {
                "bin_lo": b[0],
                "bin_hi": b[1],
                "n": int(b[2]),
                "mean_pred": b[3] / b[2],
                "observed": b[4] / b[2],
            }
            for b in merged
            if b[2] > 0
        ]
    )
    return table, float(np.mean((pred - outcome) ** 2)) if len(pred) else float("nan")


def _cdf(c: np.ndarray, mu: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """P(X <= c) = 1 - core.stats.nb_sf: X negative binomial with mean mu and variance phi * mu when phi > 1,
    else Poisson(mu), the same choice as forecast's intervals. scipy floors a soft count (accepted, #226)."""
    return 1 - nb_sf(c, mu, phi)


def interval_coverage(
    expected: pd.DataFrame, observed: pd.DataFrame, level: float | None = None
) -> float:
    """Central-interval coverage by the nonrandomised PIT (Czado, Gneiting & Held 2009), target `level` (config
    `interval`, 0.9). Each observed row (exposure > 0) scores the share of its PIT interval [F(c - 1), F(c)] inside
    [(1 - level) / 2, (1 + level) / 2]. Counting "c in [lo90, hi90]" has a floor far above 0.9 when mu is tiny
    (P(0) > 0.95 covers everything), so it said nothing about calibration (#226). Live forecast rows only (fold 0)."""
    level = float(load(io.CONFIG_PATH)[0]["interval"]) if level is None else level
    exp = expected[expected["fold"].fillna(0) == 0] if "fold" in expected else expected
    m = observed[observed["exposure"] > 0].merge(exp, on=["cell_id", "date", "event_type"])
    if not len(m):
        return float("nan")
    c, mu, phi = (m[k].to_numpy(float) for k in ("count", "mu", "phi"))
    a, b = _cdf(c - 1, mu, phi), _cdf(c, mu, phi)
    lo_q, hi_q = (1 - level) / 2, (1 + level) / 2
    inside = np.clip(b, lo_q, hi_q) - np.clip(a, lo_q, hi_q)
    return float(np.mean(inside / np.maximum(b - a, np.finfo(float).tiny)))


def simulator_recovery() -> dict[str, Any]:
    """Planted site rank (by S, within 3 km of a true drop) and observed / expected ratio per event type (target 0.8-1.2).
    Reads the real fuse/sites (detectors.run_cells -> fuse.run); the simulator writes no fuse/* (#428)."""
    truth = pd.read_parquet(io.truth_path())
    drop = truth[truth["kind"] == "drop"].iloc[0]
    sites = io.read_stage("fuse/sites").sort_values("S", ascending=False).reset_index(drop=True)
    near = np.hypot(sites["x_m"] - drop["x_m"], sites["y_m"] - drop["y_m"]) <= 3000
    obs = io.read_stage("aggregate/observed")
    exp = io.read_stage("forecast/expected")
    m = obs[(obs["level"] == 2000) & (obs["exposure"] > 0)].merge(
        exp, on=["cell_id", "date", "event_type"]
    )
    # #346: planted illegal fishing is surplus by design, so its cells and days are left out of the normal rate;
    # #321: its boats are dark_small too (P4's rule), so both types leave those cell-days out
    ill = truth[truth["kind"] == "illegal_fishing"]
    if len(ill):
        when = ill["time_utc"].dt.tz_convert(None).dt.normalize()
        m = m[
            ~(
                m["event_type"].isin(["dark_medium", "dark_small"])
                & m["cell_id"].isin(set(ill["cell_id"]))
                & m["date"].between(when.min(), when.max())
            )
        ]
    ratio = (m.groupby("event_type")["count"].sum() / m.groupby("event_type")["mu"].sum()).to_dict()
    rank = int(near.idxmax()) + 1 if near.any() else None
    k = int(
        load(io.CONFIG_PATH)[0]["learn"]["alert_budget"]
    )  # the patrol shortlist (= patrol.top_sites)
    return {
        "planted_site_rank": rank,
        "planted_site_in_top_k": rank is not None and rank <= k,
        "n_sites": len(sites),
        "observed_over_expected": ratio,
    }


def visible_recovery() -> dict[str, Any]:
    """#266: the same season with pick-ups the radar can see (sim.pickup_length_m = validate.visible_pickup_length_m),
    simulated and run end to end in a scratch root. On the default world pick-ups are 6-15 m and almost never
    detected, so recovery there measures the radar's limit; this world checks the statistics find a visible signal."""
    import shutil
    import tempfile

    from scripts.run_all import main as run_all
    from sim.simulate import simulate

    cfg, _ = load(io.CONFIG_PATH)
    length = list(cfg["validate"]["visible_pickup_length_m"])
    old_cfg = io.CONFIG_PATH
    old_env = {k: os.environ.get(k) for k in ("NARCO_DATA", "NARCO_RAW")}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "config.yaml"
        shutil.copy(old_cfg, path)
        text = path.read_text()
        default = cfg["sim"]["pickup_length_m"]
        line = f"pickup_length_m: [{default[0]}, {default[1]}]"
        if line not in text:
            raise ValueError(f"visible_recovery: {line!r} not found in {old_cfg}")
        path.write_text(text.replace(line, f"pickup_length_m: [{length[0]}, {length[1]}]", 1))
        os.environ["NARCO_DATA"], os.environ["NARCO_RAW"] = f"{d}/data", f"{d}/raw"
        io.CONFIG_PATH = path
        try:
            visible, _ = load(path)
            simulate(visible, visible["seed"])
            run_all()
            out = simulator_recovery()
        finally:
            io.CONFIG_PATH = old_cfg
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return {"pickup_length_m": length, **out}


def _clean(x: Any) -> Any:
    if isinstance(x, pd.DataFrame):
        return _clean(x.to_dict("records"))
    if isinstance(x, Mapping):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        return _clean(x.item())
    return None if isinstance(x, float) and math.isnan(x) else x


def not_run(reason: str) -> dict[str, str]:
    """A block that did not run: labelled, never an empty result that looks real (#427)."""
    return {"not run": reason}


def _ran(block: Any) -> bool:
    return not (isinstance(block, Mapping) and "not run" in block)


def _verdict(rule: str, ok: bool | None, value: Any = None) -> dict[str, Any]:
    """One check: its rule and "pass" / "fail", or "reported" where the spec sets no pass rule (ok None)."""
    return {
        "rule": rule,
        "result": "reported" if ok is None else "pass" if ok else "fail",
        "value": value,
    }


def _skill_check(skill: pd.DataFrame, simulated: bool) -> dict[str, Any]:
    """Spec: on real data skill > 0 for the chosen baseline; on the simulator finite and reported, not required > 0
    (its rates are constant per cell, so flat is the true model: DECISIONS 27 Nov 19:20 and #437)."""
    chosen = skill[skill["chosen"].astype(bool)]
    means = dict(zip(chosen["event_type"], chosen["mean"].astype(float), strict=True))
    finite = bool(len(chosen)) and bool(
        np.isfinite(chosen[["mean", "min", "max"]].to_numpy(float)).all()
    )
    if simulated:
        rule = "chosen baseline's skill finite; skill > 0 not applicable: simulator (DECISIONS 27 Nov 19:20, #437)"
        return _verdict(rule, finite, means)
    return _verdict(
        "chosen baseline's mean skill > 0 (real data)",
        finite and all(m > 0 for m in means.values()),
        means,
    )


def evaluate(results: Mapping[str, Any], simulated: bool) -> dict[str, dict[str, Any]]:
    """Each block's pass rule from docs/specs/P1.md (Validation table); thresholds from config.yaml.
    A block passed as not_run(reason) gets the result "not run: <reason>" and its rule is not applied."""
    cfg, _ = load(io.CONFIG_PATH)
    v = section(cfg, "validate")
    q = float(section(cfg, "p6")["fdr_q"])
    max_rank, tol = int(v["recovery_max_rank"]), float(v["recovery_rate_tol"])
    tol_cov, level = v["interval_coverage_tol"], float(cfg["interval"])

    def recovery(rec: Mapping[str, Any]) -> dict[str, Any]:
        rank, ratios = rec["planted_site_rank"], rec["observed_over_expected"]
        ok = rank is not None and rank <= max_rank
        ok = ok and all(abs(float(r) - 1) <= tol for r in ratios.values())  # NaN fails
        rule = f"planted site rank <= {max_rank}; every observed / expected ratio within 1 +- {tol}"
        return _verdict(rule, ok, {"planted_site_rank": rank, "observed_over_expected": ratios})

    def null(n: Mapping[str, Any]) -> dict[str, Any]:
        rule = f"share of null runs with any flag <= about q = {q} (Wilson lower bound <= q)"
        return _verdict(rule, n["runs"] > 0 and n["lo"] <= q, n["share_with_any_flag"])

    def coverage(cov: float) -> dict[str, Any]:
        if tol_cov is None:
            return _verdict(
                f"PIT coverage about {level} (validate.interval_coverage_tol unset)", None, cov
            )
        return _verdict(
            f"PIT coverage within {level} +- {tol_cov}", bool(abs(cov - level) <= tol_cov), cov
        )

    def reported(rule: str) -> Callable[[Any], dict[str, Any]]:
        return lambda _: _verdict(rule, None)

    rules: dict[str, Callable[[Any], dict[str, Any]]] = {
        "recall": reported("reported with sample sizes; no pass/fail"),
        "injection": reported("recall and false alarms reported per brightness"),
        "calibration": reported("reliability table and Brier; bins with < 20 merged"),
        "recovery": recovery,
        "null": null,
        "skill": lambda t: _skill_check(t, simulated),
        "interval_coverage": coverage,
        "recovery_visible_pickups": reported(
            "reported (#266; the spec's recovery rule is on the default world)"
        ),
        "power": reported("reported (#351 diagnostic)"),
        "policy": reported("reported (L6)"),
        "fixed_targets": reported("reported (#334 evidence for p4.fixed_target_history)"),
        "learning": reported("reported (L2 signals and the L4 site model, #429)"),
    }
    out = {}
    for name, rule in rules.items():
        block = results[name]
        out[name] = (
            rule(block)
            if _ran(block)
            else {"result": f"not run: {block['not run']}", "value": None}
        )
    return out


def write_report(results: Mapping[str, Any]) -> Path:
    """reports/validation.json with the keys P7 reads. Every key in KEYS must be there: a block that did not run is
    passed as not_run(reason), never filled with an empty result (#427)."""
    missing = [k for k in KEYS if k not in results]
    if missing:
        raise KeyError(
            f"validation report without {missing}; pass not_run(reason) for a block that did not run"
        )
    path = Path(os.environ.get("NARCO_REPORTS", io.ROOT / "reports")) / "validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(dict(results)), indent=1, allow_nan=False))
    return path


def _learning(q: Mapping[str, Any] | None) -> dict[str, Any]:
    """#429: L2 then L4 on the simulator, so fuse's learning layer has its inputs. write_signals_report writes
    reports/signals.json (merged groups, null samples; fuse.combine and fit_site_model read it), then fit_site_model
    writes fuse.learn.site_model_path() (fuse.learn and validate.policy read it). Seeds: learn.n_seeds_quick, or
    validate.quick.learn_seeds in quick mode."""
    learn = load(io.CONFIG_PATH)[0]["learn"]
    seeds = list(range(int(learn["n_seeds_quick"] if q is None else q["learn_seeds"])))
    signals = json.loads(write_signals_report(seeds).read_text())
    model = fit_site_model(list(learn["regimes"]["train"]), seeds)
    return {
        "seeds": seeds,
        "merged": signals["merged"],
        "site_model": {k: model[k] for k in ("rung", "features", "metrics")},
    }


def run(quick: bool = False) -> Path:
    """make validate on the simulator: recall, p_boat calibration, interval coverage and recovery. quick (#343)
    takes the reduced counts in config validate.quick and stamps mode "quick", so the report is never read as the
    full result."""
    from scripts.run_all import main as run_all

    q = load(io.CONFIG_PATH)[0]["validate"]["quick"] if quick else None
    # #428: recovery ranks the real fuse/sites, never a simulator stand-in
    run_all(["detectors", "fuse"])
    det = io.read_stage("detect/detections")
    truth = pd.read_parquet(io.truth_path())
    exposure = io.read_stage("coverage/exposure")
    calm = exposure.groupby("pass_id")["calm"].first().to_dict()
    recall = recall_curve(det, truth, calm)
    real = det[~det["ghost"]]
    boats = truth[(truth["kind"] != "drop") & (truth["pass_index"] >= 0)].assign(
        pass_id=lambda t: [f"pass_{i:03d}" for i in t["pass_index"]]
    )
    outcome = np.zeros(len(real), bool)
    for pid, grp in real.groupby("pass_id"):
        b = boats[boats["pass_id"] == pid]
        outcome[real.index.get_indexer(grp.index)] = any_within(
            grp[["x_m", "y_m"]].to_numpy(), b[["x_m", "y_m"]].to_numpy(), 300.0
        )
    table, brier = calibration(real["p_boat"].to_numpy(), outcome)
    learning = _learning(q)  # before policy_block, which applies the site model it writes
    coverage = interval_coverage(
        io.read_stage("forecast/expected"), io.read_stage("aggregate/observed")
    )
    results: dict[str, Any] = {
        "recall": recall,
        "calibration": table,
        "brier": brier,
        "interval_coverage": coverage,
        "recovery": simulator_recovery(),
        "recovery_visible_pickups": visible_recovery()
        if q is None or q["visible_worlds"] > 0
        else not_run("quick mode (validate.quick.visible_worlds = 0)"),  # #266
        "injection": injection_from_config(),
        "null": null_test() if q is None else null_test(runs=q["null_runs"]),
        "skill": pd.concat(
            [
                backtest("slowdown", n_folds=q and q["n_folds_slowdown"]),
                backtest("dark_small", n_folds=q and q["n_folds_small"]),
            ],
            ignore_index=True,
        ),
        "power": _power_block(),  # #351: which cells can ever flag
        "fixed_targets": fixed_targets_block(),  # #334, wired in by #429
        "learning": learning,
        "policy": policy_block() if q is None else policy_block(n_seeds=q["policy_seeds"]),  # L6
        "mode": "full" if q is None else "quick",
    }
    checks = evaluate(results, io.read_provenance("aggregate/observed") == "simulated")
    return write_report(
        {**results, "checks": checks, "passed": all(c["result"] != "fail" for c in checks.values())}
    )
