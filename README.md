# NarcoPolo

**Find the drop, not the boat.**

NarcoPolo tells Ireland's one or two patrol ships **where to go this week** to check for an offshore drug drop-off. It explains every choice in plain words, and it learns from what each patrol finds. It runs offline on a laptop, using only open satellite data, and it scores **places, never people**.

Our entry to the **12th CASSINI Hackathon** (*EU Space for Peace and Resilience*, 27–29 November 2026, Dublin site, run by NCI), **Challenge 3: Countering transnational crime and terrorism with space data**.

![This week: where should the ship and aircraft go?](docs/images/this-week.png)

> All screenshots in this README come from our **simulator**, a synthetic stretch of the south-west Irish coast with known truth, so no real vessel ever appears. The numbers in them are simulator results, not claims about real Irish waters.

---

## Contents

1. [The problem](#the-problem)
2. [What NarcoPolo does](#what-narcopolo-does)
3. [The dashboard, screen by screen](#the-dashboard-screen-by-screen)
4. [How it works](#how-it-works)
5. [Space data used](#space-data-used)
6. [How we check ourselves](#how-we-check-ourselves)
7. [What it cannot see](#what-it-cannot-see)
8. [Principles](#principles)
9. [Running it](#running-it)
10. [Repository layout](#repository-layout)
11. [Who it is for, and next steps](#who-it-is-for-and-next-steps)
12. [Team and how we built it](#team-and-how-we-built-it)
13. [Licences and credits](#licences-and-credits)

---

## The problem

Much of the cocaine that reaches Ireland comes by sea. A common pattern: a large cargo ship slows down offshore and drops a load, and small boats (RIBs, fishing boats) pick it up within hours or days and land it at a quiet pier.

Ireland's Naval Service patrols about **437,500 km² of sea with one or two ships on a given day**. Seeing every boat is impossible. The decision that matters is **where to send the ship this week**.

Existing services show where boats *were*: AIS tracks, satellite detections, dark-vessel layers. None of them hands an Irish crew a ranked, explained weekly plan that fits its ship's hours.

## What NarcoPolo does

It looks in open satellite data for the drop-off pattern itself:

1. **Ship slowdowns.** AIS presence data (Global Fishing Watch) shows cargo ships pausing where they normally wouldn't, outside shipping lanes, anchorages and port zones.
2. **Small-boat visits.** Copernicus **Sentinel-1** radar shows small boats with no AIS visiting the same spot **0–7 days later**.
3. **What's normal.** Each spot's own history, inshore fishing maps and covariates give a **forecast of normal activity**, so ordinary fishing isn't flagged.
4. **Where it lands.** Sea-only travel times show which **piers** a drop site could reach.

Every week it outputs a short briefing:

- the **top 3 sites worth checking**, each with a one-line reason and a "Why, in detail" breakdown;
- the **piers worth watching** from the shore;
- a **ship patrol route** from Haulbowline (Naval Service base) that fits the ship's hours; the planner explores sites it is unsure about, so the system does not only confirm itself;
- an **aircraft sweep** line for the Air Corps;
- a map of **blind spots**: where the satellite did not look, shown as "unobserved", never as "empty".

Crews record what they found ("found something", "found nothing", "not visited"), and the patrol planner learns from those answers.

The same plan also supports **fisheries protection**: one switch changes the lens from drop-offs to dark fishing above normal.

## The dashboard, screen by screen

The dashboard is one offline page (`dashboard/index.html`) in a small desktop window (`dashboard/app.py`). It makes **no network requests**, and a test enforces that. Every number on it is read from a frozen weekly `snapshot.json`. The browser only draws.

### 1. This week

*"Where should the ship and aircraft go this week?"* Headline figures (sites worth checking, ship and aircraft hours against their budgets, share of sea observed), a week-by-week map with four views (normal activity, observed vs expected, unusual score, blind spots) and the top 3 sites, each with plain-language reasons and "We checked this site" buttons for the crew's answer. The lens switch at the top flips between **Drop-off watch**, **Fisheries watch** and **Both**; the banner always says whether the data is simulated or real.

![This week screen](docs/images/this-week.png)

### 2. Drop-off watch

*"Which sites and piers fit a drop-off?"* The ranked sites, each with its score, permutation p-value and significance after correcting for testing many sites, and a "Why, and what to check" breakdown. Beside it, the piers worth watching, ranked by how strongly nearby sites point to them by sea.

![Drop-off watch screen](docs/images/dropoff.png)

### 3. Fisheries watch

*"Where is dark fishing above normal?"* Cells where unmatched (no-AIS) boats are well above their forecast, flagged when they sit inside a closed or protected area, with the harbours a catch would likely land at and the travel time by small boat. On the simulator these cards are marked "simulated stand-in" until the real inshore and closed-area layers arrive.

![Fisheries watch screen](docs/images/fisheries.png)

### 4. Patrol plan

*"What route, in what order, and why?"* The ship's timeline (here 23.9 h of a 24 h budget, 12 stops) and every stop with its arrival time, time on station and "Why here". A mission-mix slider trades drop-off stops against fisheries stops once fisheries data is in.

![Patrol plan screen](docs/images/plan.png)

### 5. 3D view

*"What happened at sea in the last three weeks?"* A 3D replay of the last 21 days that walks through the pipeline in five steps (ingest, expected, unusual, link, patrol): ship slowdowns, radar boats with no AIS, unusual cells, drop sites and the route. Hovering over an event shows its vessel *type* and activity, never an identity.

![3D view screen](docs/images/scene3d.png)

### 6. What we couldn't see

*"How much should we trust this week?"* A plain list of what the system cannot see, daily radar coverage (calm vs rough passes), and the validation panel: the chance of seeing a boat by length and sea state, whether the probabilities are honest, forecast skill and the false-alarm rate on pure noise. A "Quick validation" label marks a reduced run.

![What we couldn't see screen](docs/images/limits.png)

## How it works

Data flows one way through nine stages. Each stage reads only the files above it and writes one checked file of its own (schemas in `core/schemas.py`), so a bug can only spoil its own output.

```
 raw satellite + AIS + maps            (ingest, P2)
        │
        ├── reference layers ─ cells, lanes, anchorages, piers, sea-only travel times   (reference, P3)
        ├── coverage ───────── which radar passes saw which cell, calm or rough          (coverage, P3)
        ▼
 detections ─ CFAR on Sentinel-1, ghost removal, p_boat per candidate                    (detect, P4)
        ▼
 events ───── dark small boats (no AIS match) and ship slowdowns                         (match, P4)
        ▼
 observed ─── soft count C and exposure E per 2 km cell per day                          (aggregate, P5)
        ▼
 expected ─── normal count μ, dispersion φ, 90% interval (training data only)            (forecast, P5)
        ▼
 cell scores ─ four detectors: size, neighbourhood, build-up, context                    (detectors, P6)
        ▼
 drop sites ─ slowdown → later small-boat link, site score, permutation p, piers         (fuse, P6)
        ▼
 plan + snapshot ─ weekly route, aircraft sweep, frozen JSON, identities scanned out      (patrol, export, P7)
        ▼
 dashboard                                                                               (dashboard, P7)
```

### One drop, end to end (simulator example)

1. Tuesday 02:10: a cargo ship slows from 13 to 2 knots for 40 minutes, 14 km offshore, outside lanes and anchorages. That makes a **slowdown** event.
2. Its cell-day gets a count of 1 against a normal of 0.02, so it is very unusual for slowdowns.
3. Thursday 18:30: a calm Sentinel-1 pass sees an unmatched 3-pixel blob 2 km away with `p_boat` = 0.6. That makes a **dark small-boat** event, also well above normal for its cell.
4. The **lag link** joins the two: 2.7 days apart, within 4 km.
5. Earlier slowdowns at the same spot add up to one **site**. A permutation test asks whether busy traffic alone could score that high.
6. Piers close **by sea** inherit the site's score, decaying with travel time, so two quiet piers rise in the ranking.
7. The ship plan visits the site and lists its top pier for a shore check. The aircraft sweep covers it.
8. The dashboard shows the site, its reasons and its route.

### Methods, in plain words

| Step | Method | Why |
| --- | --- | --- |
| Seeing boats | Cell-averaging **CFAR** on Sentinel-1 VV/VH with a guard ring; Gamma threshold from a target false-alarm rate; azimuth-ghost removal; logistic `p_boat` | A boat is a pixel brighter than its local sea. Every candidate carries a probability, not a yes/no |
| Separating dark boats | One-to-one (Hungarian) matching against GFW's AIS-matched radar detections | Boats that broadcast AIS are not "dark" |
| What normal looks like | Exposure-aware **EWMA** and a **quasi-Poisson GLM** with a log-exposure offset; empirical-Bayes shrinkage; negative-binomial 90% intervals. The model per event type is chosen on backtest folds | "Suspicious" can't be measured; a forecast can be backtested |
| How unusual a cell is | Pearson residual, mid-p negative-binomial tail with **Benjamini–Hochberg** (q = 0.1), **Getis-Ord Gi\*** hotspots, Poisson **CUSUM** for build-ups, a context score | Several cheap angles, each catching a different kind of surprise, and each giving a reason |
| The drop-off pattern | Lag link (slowdown, then small boats within 7 days, decayed); 30-day half-life site score; circular time-shift **permutation test**; recurrence count | Scores the pattern, not a single boat |
| Piers | Minimum-cost **sea-only** paths on a 250 m grid; pier score decays with travel time | A boat can't cross a headland |
| Patrol plan | **Thompson-sampling bandit** (Beta–Bernoulli, with discount) over sites; exact orienteering route (dynamic programming, ≤ 16 sites), greedy + 2-opt above that | Learns from crews' answers and explores where it is unsure, so it does not only patrol its own top ranks (the known flaw of predictive policing) |

Every formula, symbol and threshold is documented in [`docs/shared.md`](docs/shared.md) and [`docs/methods.md`](docs/methods.md). Every threshold lives in [`config.yaml`](config.yaml), none in code.

## Space data used

| Source | What we use it for |
| --- | --- |
| **Copernicus Sentinel-1** (via the Copernicus Data Space Ecosystem: catalogue + openEO) | C-band radar (VV, VH) for small-boat detection |
| **Copernicus ERA5** (Climate Data Store) | Hourly wind and wave height, to know when small boats are visible (calm passes only) |
| **Global Fishing Watch** (4Wings API) | AIS presence by vessel type and speed (ship slowdowns), and SAR detections matched to AIS |
| OpenStreetMap | Piers, coastline |
| BIM / Marine Institute inshore maps, INFOMAR | Normal inshore fishing grounds, bathymetry |

Real-data status (28 Nov): the live probe reached Global Fishing Watch (239 presence cells for 23 Nov, 44 SAR detections for 1–7 Nov) and fetched a real Sentinel-1 scene (2026-11-22, 06:47 UTC, descending). The full pipeline runs end to end on the simulator, and the real-data paths are written and tested against mocked services. See [`STATUS.md`](STATUS.md) for each module's exact state.

## How we check ourselves

Passing tests does not mean the statistics are right, so `make validate` writes `reports/validation.json` and the dashboard shows it. These are the results of our latest **quick** validation run (`make validate-quick`, reduced counts, 29 Nov) on the simulator:

| Check | Result (simulator, quick run) | What it tells you |
| --- | --- | --- |
| **Injection test** (synthetic boats added to radar chips) | recall 0 at 3 dB, 0.02 at 6 dB, **1.0 at 10 dB and 15 dB**; 0.0056 false alarms per km² | Below the detector's threshold we see nothing, above it we see everything, at a known false-alarm rate |
| **Recall by boat length**, calm passes (Wilson 95% interval) | < 8 m: **0.05** (0.03–0.07); 8–12 m: **0.14** (0.13–0.15); 12–15 m: **0.28** (0.25–0.32) | Small boats are mostly missed by Sentinel-1. We say so instead of hiding it |
| Recall on rough passes | **0** at every length (by design: rough passes count as unobserved) | Waves hide small boats, so a storm never looks like an empty sea |
| **Null test** (time-shuffled data, 20 runs) | **0 of 20** runs raised any flagged site (95% upper bound 0.16) | How often it raises alarms on pure noise |
| **Planted-site recovery** | the simulator's planted drop site ranks **1st of 16** sites | The whole chain finds a drop it was never told about |
| **Interval coverage** | 90% forecast intervals cover **0.90** of outcomes | The "normal range" is honest |
| **Detection calibration** | Brier score **0.064** | How honest `p_boat` is. It still under-predicts in some bins (an isotonic fix is designed, #209) |
| **Forecast skill** vs a flat baseline | dark small boats: GLM **+0.10**, EWMA +0.02; slowdowns: below 0 | On the simulator the slowdown rate is constant per cell, so the flat baseline *is* the true model and nothing can beat it (DECISIONS.md, 27 Nov 19:20). On real data skill must be above 0 |
| **Power** | no observed cell reaches power 0.8 at a rate ratio of 3 | A single cell rarely has enough looks to prove a change on its own. That is why we score recurring *sites*, not single cell-days |

A quick run uses fewer null runs, folds and seeds than the full `make validate` (about 35 minutes), so treat it as a demo check, not the final result. The dashboard labels it "Quick validation". The patrol-learning comparison (bandit vs fixed ranking vs random vs an oracle) ran with one seed in quick mode and does not yet separate the policies. We report that rather than claim the bandit wins.

Known Irish cases are kept as a sanity list only, never as tuning data.

## What it cannot see

- **Pick-ups between satellite passes.** Sentinel-1 passes a given spot every few days, so most pick-ups happen unseen. That is why we look for recurring *places* and use AIS (continuous) for the ship half.
- **Small boats in rough seas.** Rough passes are treated as unobserved for small boats.
- **Very small boats.** At Sentinel-1's resolution most boats under 12 m are missed even on calm passes (see the recall table).
- **Anything without a look.** Unobserved cells are hatched on the map and say "No satellite look this week", never "0 boats".

The output is "unusual", "worth checking" or "consistent with a drop-off". It never says "smuggling detected". **A human picks every patrol.** The tool only ranks places and explains why, in line with human oversight under the EU AI Act, Article 14.

## Principles

1. **Find the drop, not the boat.** Score recurring offshore sites, not individual boats.
2. **Forecast normal, flag the surprise.** Every score is observed versus expected.
3. **Weak evidence adds up.** Counts are sums of probabilities.
4. **Unobserved is not zero.** Every count travels with its exposure.
5. **Small boats only on calm passes.**
6. **No look-ahead.** Models are fitted only on data before the cut-off, with a 7-day gap before testing (`core.Split`).
7. **Statistics first; models only if they win** a walk-forward backtest.
8. **Several cheap detectors, read as angles, not votes.**
9. **Normal fishing comes from inshore maps, not AIS:** most small boats carry none.
10. **Places, not people.** No vessel name, MMSI, IMO, call sign or person's name in any output. `export` scans the snapshot for identities before it is written.
11. **Measure our own honesty:** recall by size, injection, null test, calibration.
12. **One-way data flow through checked contracts; simulator first.**
13. **Few, explained, explorable outputs.**

## Running it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Setup: `scripts/setup.sh` (or `uv sync --frozen`).

| make (Linux, macOS) | Windows (no make) | What it does |
| --- | --- | --- |
| `make sim` | `uv run python -m sim` | Synthetic region with known truth (every stage file) |
| `make validate-quick` | `uv run python -m validate --quick` | Validation report with reduced counts (`"mode": "quick"`, about 55 min on a single core) |
| `make validate` | `uv run python -m validate` | The full validation report |
| `make demo` | `uv run python -m scripts.demo` | Every pipeline step on top of an existing validation report, ending with `data/export/snapshot.json` |
| `make all` | `uv run python -m scripts.run_all` | Every pipeline step, ending with export |
| `make fetch` | see Makefile | Real downloads (the only command that uses the network; needs API keys in environment variables) |
| `make test` | — | ruff, basedpyright, tach (module boundaries) and pytest |

Then open the dashboard:

```bash
uv run python -m dashboard.app
```

It opens a desktop window, or falls back to serving the page on `127.0.0.1` only and opening your browser.

Quickest demo on the simulator: `make sim && make validate-quick && make demo && uv run python -m dashboard.app`.

## Repository layout

| Folder | Module | Owner |
| --- | --- | --- |
| `core/`, `sim/`, `validate/`, `scripts/`, `docs/` | Contracts (schemas, config, splits, I/O), the simulator, validation, CI | P1 |
| `ingest/` | Sentinel-1, ERA5, Global Fishing Watch, OSM downloads, all cached | P2 |
| `reference/`, `coverage/` | Cells, lanes, anchorages, piers, land, sea-only travel times; which passes saw which cell | P3 |
| `detect/`, `match/` | Radar boat detection; dark boats and ship slowdowns | P4 |
| `aggregate/`, `forecast/` | Soft counts with exposure; forecasts of normal | P5 |
| `detectors/`, `fuse/` | Unusualness scores; drop sites, links and piers | P6 |
| `patrol/`, `export/`, `dashboard/`, `pitch/` | Patrol plan and bandit; the frozen snapshot; the dashboard; the pitch | P7 |

Key documents: [`docs/shared.md`](docs/shared.md) (design principles, data dictionary, every measure), [`docs/methods.md`](docs/methods.md) (methods audit), [`docs/learning.md`](docs/learning.md) (the learning layer), [`DECISIONS.md`](DECISIONS.md) (every decision, timestamped), [`STATUS.md`](STATUS.md) (per-module status).

## Who it is for, and next steps

- **Customer:** the agencies that task the ship: the Joint Task Force on drug interdiction (Naval Service, Revenue Customs, Garda) and, through the fisheries lens, fisheries protection.
- **Model:** open core, paid deployment and support, one licence per agency. It runs on one laptop, offline, from open data, so it is sovereign and cheap to run.
- **Risk we say out loud:** Global Fishing Watch data is used under non-commercial terms. A paid deployment needs a licence from them or another AIS source.
- **Next steps:** run the full pipeline on real Sentinel-1 scenes for the south coast; tune nothing on known cases; wire crews' answers into the bandit for a real season; authenticated Galileo signals (OSNMA) for trustworthy patrol position and time.

## Team and how we built it

Seven people, each owning one module (table above): core and validation, ingest, reference and coverage, detection, forecasting, fusion, and patrol with the dashboard. Each person worked with a coding agent restricted to their own module's folders. The modules coordinated only through GitHub issues, pull requests and checked stage-file contracts. Every commit is tagged with its module (for example `[P4] …`). All code was written during the hackathon weekend.

## Licences and credits

Each data source keeps its own licence; the data manifest (`raw/manifest.json`) records the request, hash, download time and licence for every file.

- Contains modified **Copernicus Sentinel** data (2026), processed via the Copernicus Data Space Ecosystem.
- **ERA5:** Hersbach et al., Copernicus Climate Change Service (C3S) Climate Data Store.
- **Powered by Global Fishing Watch.** Used under its non-commercial terms.
- © **OpenStreetMap** contributors (ODbL).
- three.js (MIT), vendored for the offline 3D view.
