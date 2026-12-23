# Engine v2 — minimum version (#481)

**Expected detections in a look = (known behaviours + residual) × exposure × p_detect.** Known behaviours are learned from AIS-labelled boats. The residual starts from one prior that is the same everywhere, so unexplained activity is never judged against a locally tuned baseline it could hide in. Every stage passes on a likelihood or a probability, never a rank, a max or a raw sum.

This replaces the U / L / S scoring chain (detectors/ → fuse/). Once the simulator stopped writing fuse's answer (#479), that chain ranked the planted site 101st of 190: it ranked, maxed and summed the signal away, dropped empty looks, and used global hand-set thresholds. The full design, with the reasoning, toy results and later stages, is in Liam's design doc "NarcoPolo forecast engine design v2"; ask him for access. This file is the part agents build from.

## Rules for fill PRs

- **One stub per PR.** The stub's known-answer test is already written in `engine/tests/` or `sim/tests/test_worlds.py`. Remove its `xfail` marker; the PR is done when the test passes as written.
- **Never loosen a given test.** You may add tests. If a given test is wrong, comment on #481 and wait.
- **Don't change a signature, schema or config key in a fill PR.** Interface changes go through #481 as a contract PR.
- **`null` config values raise.** `engine.*` keys set to `null` are open questions. Code reading one must raise `ValueError` naming the key, never pick a number. Functions take the value as an argument (`prior_rate`), so tests pass it explicitly and only the caller that reads config raises.
- **AGENTS.md hard rules apply:** every fit takes a `core.Split` and calls `split.assert_train`; unlooked cell-days have no row; no silent fallbacks.

## Stages and contracts

| Stage | Function | Reads | Writes | Test |
| --- | --- | --- | --- | --- |
| Planted worlds | `sim/worlds.py`: `constant_rate`, `planted_regions`, `known_plus_residual`, `recurring_burst`, `small_hotspot` | – | `World(cells, looks, truth)` | `sim/tests/test_worlds.py` |
| Looks | `engine/looks.py: build(split)`, `engine/gfw.py: passes` | `reference/presence_2km` and either (`s1`) `coverage/exposure`, `detect/detections`, `reports/detect_prob.json` or (`gfw`) `raw/gfw_sar.parquet`, `reference/cells` | `engine/looks` | `engine/tests/test_looks.py` |
| Observation (layer 2) | `engine/observation.py: fit_rate` (`expected`, `loglik` are done) | – | – | `engine/tests/test_observation.py` |
| Regions (layer 3) | `engine/regions.py: cluster` | `reference/cells`, looks | `engine/regions` | `engine/tests/test_regions.py` |
| Known + residual (layer 4, static) | `engine/layers.py: fit`, `expected` | looks, regions | `Fit(beta, residual)` | `engine/tests/test_layers.py` |
| Maps | `engine/maps.py: build` | fit, looks, regions | `engine/maps` | `engine/tests/test_maps.py` |
| Evidence (layer 5) | `engine/evidence.py: residual_llr`, `fold`, `null_threshold` | looks, fit | `engine/evidence` | `engine/tests/test_evidence.py` |
| Wiring | `engine/__init__.py: run(split)`; `make engine` runs it up to the snapshot date | all of the above | all engine stage files | `engine/tests/test_run.py` |

Schemas for `engine/looks`, `engine/regions`, `engine/maps` and `engine/evidence` are in `core/schemas.py`. Config is the `engine:` block in `config.yaml`.

## The model

```
E[y_look] = (beta · ais_hours + r[region]) · exposure · p_detect      beta >= 0, r >= 0
r ~ exponential prior with mean engine.residual_prior_rate, identical in every region
```

- **Joint fit.** Fit `beta` and every `r` together as a non-negative Poisson model (EM or projected Newton; your choice, tested by `test_layers.py`). Don't remove the known layer first and then fit the residual: the result would depend on the order.
- **Not absorbed.** A residual hotspot next to a busy AIS ground must stay in the residual. This is the key test.
- **Two maps, never merged.** *Residual*: looked often, and something is there that no known layer explains → worth checking. *Ignorance*: barely looked → worth looking at (an image, never a patrol). A cell with fewer than `engine.min_looks_trusted` looked days is never shown as unusual.
- **Maps are per cell** (#488): each cell's residual is estimated from its own looks, with the same prior everywhere. The fit stays per region.
- **What counts is extra boats relative to √(expected).** One boat where 0.05 is expected is strong evidence; in a busy lane it is noise.

## What a look counts

- **`y` counts every boat radar saw** (#485): the sum of `p_boat` over all non-ghost `detect/detections`, any size, matched to AIS or not. Not `match/events`: its dark events have already dropped matched boats and large ships, which are what the known layer explains.
- **`p_detect` needs a length mix.** The curve in `reports/detect_prob.json` is averaged over `detect_prob.length_weights`. That is null until #365 sources one, and `looks.build` raises until then. The curve covers boats under 24 m; for larger ships `beta` absorbs the difference in level, but not in how wind affects them.
- **Rough passes are not looks.** Two usable passes on one day are one row: exposures add up, `p_detect` is their exposure-weighted mean.
- **AIS hours of 0 mean "none seen"** only on days the presence data covers. Looks outside that range are dropped and logged.

## Two radar sources

`engine.radar_source` picks one; they are never mixed, because they see different boats.

- **`s1`**: our own Sentinel-1 processing. Activity is in boats. Needs downloaded scenes and the length mix.
- **`gfw`** (default, #562): two years of Global Fishing Watch detections, the only real radar we have. Activity is in *boats GFW can see*, so `p_detect` is 1 by definition. Most small inshore boats are missing, and there is no wind: a windy pass counts as a full look.
- **Where GFW's satellite looked** is recovered, not given. Sentinel-1 repeats its ground track every 12 days, so detections stacked by (day in the cycle, hour) fill in each swath (`engine/gfw.py`). Passes that together are wider than one swath belong to different tracks. This needs detections from a much wider area than the region.

## Evidence and recurrence

- **Excess:** `residual_llr` is the profiled Poisson log-likelihood ratio of a region's looks for "residual above prior" against "prior residual". Ratios add over looks, and a clean look lowers them.
- **Recurrence:** `fold` phase-folds the residual over `engine.periods_days` (or a blind grid in the tests) and over windows of `engine.fold_windows_days`, and returns the best window's LLR, period and phase.
- **Thresholds come from each region's own null:** its detections redrawn from Poisson(mu) on its own look days (`null_threshold`), at `engine.false_alarms_per_region_year`. They are never set by hand. A circular shift does not work here: it keeps the series' rhythm, and the fold searches every phase (#490).
- **Small hotspots:** `scan` looks inside each region for the group of neighbouring cells with the strongest excess (Kulldorff's circular scan), with its own redrawn threshold (`scan_threshold`). Judging a region only as a whole hides them: 3 hot cells in 100 were found 45% of the time that way and 94% with the scan, both at 5% false alarms (#488).
- **Three questions per region** (`engine/evidence`, one row each): *excess*, does the region hold more than the known layer plus the sea's average residual, one rate everywhere? *cluster*, does a group of its cells hold more than the region's own average? *recurrence*, does its activity come back at a regular phase? They share `false_alarms_per_region_year` equally.
- **Regions are drawn from AIS hours only**, never from the detections they are tested on. Using both raised 6.5 false flags in 40 regions from pure noise; AIS alone raised 0.2, against 0.3 wanted. Hours are compared by percentile because raw values made many regions a single cell.
- **The simulator's planted drop site is not a test of this engine.** In the default season radar detects none of its pick-ups before the cutoff (0 to 2 in six seasons), so no radar method can find it. Detection power is tested on `sim/worlds.py`, where the planted strength is known.
- **Satellite rhythm trap:** Sentinel-1 repeats every 6–12 days. Always fold the residual given the looks, never raw counts.
- **Language:** a flag means "unusual: worth checking". Never "smuggling detected".

## Toy evidence (scratch simulation, 8 Dec)

The toy had 190 busy regions and a look every 6–12 days. The old-style rank scoring never found a planted recurring burst. A blind phase-folding search with a null-calibrated threshold (1% false alarms, confirmed at 0.9%) found 40% of bursts at 5× normal and 87% at 10× normal. `test_evidence.py` encodes a looser version of the second result.

## Next version (draft: don't build from this until Liam approves it)

Liam's design v2 (8 Dec) already held most of this. The minimum version cut it down to one line, "not in this version", which lost it. It is written out here so it can't be lost again, with what he added on 23 Dec.

**One model of what normally happens here, at this time, read two ways.** Looking back, which days broke the pattern: the analyst's list. Looking forward, what the pattern says about next week: the patrol's list.

### Where each idea stands

Checked line by line against both design docs on 23 Dec. Ideas are from 8 Dec unless marked.

| Idea | Built | Work |
| --- | --- | --- |
| Every look counts, empty ones included; ignorance kept apart from quiet | done |  |
| One flat prior for the leftover, fitted together with the known layers | done |  |
| Real satellite footprints instead of a stand-in | done | #573 checks them |
| Thresholds from each region's own null, never by hand | done | #566, #559 |
| A rhythm needs more than one busy day; a yearly one is weak evidence with two years | in review | #601 |
| Bursts of any length | in review for whole regions | #592 for small places |
| Candidate periods averaged, so 15 and 30 days don't split the evidence; satellite rhythm as a control | no | #575 |
| Several known layers: cargo, fishing, ferries, leisure, fixed objects | no, cargo only | #583, #584, #581 |
| A layer for ordinary small boats without AIS, and maps of the share without AIS | no | #606 |
| Known layers have seasons, and weights for depth, shore, port, weather, weekday | no | #591, #607 |
| Behaviour shapes that change over time; regions grouped by behaviour | no | #603, #595 |
| Sighting record with its context | no | #604, #589 |
| Behaviour cards, stand-out score per sighting, card drift | no | #605 |
| Calibrated probability, corrected for many tests | no | #610 |
| An innocent leftover becomes a known layer; outcomes fed back | no | #614 |
| Hotspots followed over time: how long, how often, what sets them off | no | #577, #617 |
| Movement learned from AIS tracks | no | #618, later |
| Forecast one to seven days ahead | old pipeline only | #612 |
| Patrols to unexplained places, image requests to unseen ones | old pipeline only | #613 |
| Simulated ordinary traffic matched to real maps, then power per behaviour | no | #616, #574, #576 |
| Alarms per region checked against real history | no | #567, #615 |
| Our own radar scenes, with detection rates by size and wind | no | #619, #365, #585, #588 |
| Night lights, optical, and images on request | no | #586, #587, #620 |
| Which data a paid product may use | no | #621 |
| Retire U, L, S and the global thresholds | no | #622 |
| Faster tests and one shared simulated season | in review | #596 |
| *23 Dec:* quiet places are watched for longer | no | #608 |
| *23 Dec:* similar quiet places share evidence | no | #609 |
| *23 Dec:* every place and period in one of five categories, with a watch list | no | #611 |

### Three jobs for a factor

Use as many factors as earn their place, and never mix the jobs.

| Job | Examples | How it earns its place |
| --- | --- | --- |
| Brings ordinary boats here | fishing grounds, ports, ferry routes, season, weekday, weather, regattas | fitted on year 1, it predicts year 2 better |
| Changes our chance of seeing a boat | satellite passes, sea state, boat size, closeness to land | it predicts when radar misses ships we know were there |
| Would make a spot useful for a drop-off | shelter, depth, landing place, road access, moon, tide | it can't be tested without confirmed cases, so it is labelled as opinion |

The third job only orders the unexplained places for checking. It never decides what counts as unexplained, or the engine would find activity wherever we already expected it. Tide and moon can do more than one job; each use is tested separately.

Splitting cargo hours into stopped, slow and under way has been tried on the real run: the year 2 score barely moved (log-likelihood -10767.7 before, -10767.2 after). It makes a good map but has not earned a place in the fit.

### Watching for longer, and sharing evidence

- **The data sets the window.** Widen it until there are enough boats to say something. Averaging over a long window blurs short, rare activity, so repeats are lined up on top of each other instead.
- **Similar places share evidence, without hard groups.** Each place borrows a little from every other, more from those most like it, and less the more sightings it has of its own.
- **Similarity comes from fixed facts and AIS.** If detections are used at all, they come from a different part of the data than the test. Regions drawn around the detections they were tested on gave 6.5 false flags in 40.
- **The limit.** A monthly visit is 24 visits in two years. Radar covers a given spot about one day in three to five, so it passes on 5 to 8 of them, and only sees a boat that is there at that moment. One place alone may never be enough. Several similar places with the same rhythm might be.

### Five categories, so nothing drops out

| Category | Meaning | Goes to |
| --- | --- | --- |
| Named pattern | a known behaviour explains it | nobody |
| Unnamed pattern | it repeats, and nothing we know explains it | patrol |
| Odd day | it happened once | analyst |
| Quiet | we looked enough to say so | nobody |
| Not enough looks | we can't say | request an image, never a patrol |

A regular smuggler can't become "normal": repeating only makes a pattern *named* if we can say what causes it. Known layers are therefore learned from labelled boats, never from the leftover itself.

### Order

1. Trust: noise test (#566), held-out test (#567), rhythm fault (#601).
2. Behaviours: fishing data (#583), several layers at once (#584), fixed objects (#581), seasons (#591).
3. Time: bursts of any length (#592), longer windows for quiet places (#608).
4. Sighting records (#604) and behaviour cards (#605).
5. Shared evidence between similar places (#609).
6. The five categories (#611), then forecast (#612) and patrol decision (#613).

**Known-answer checks on real data:** the dates behind the rhythm flags match the Fastnet Race (29 July 2025), the Round Ireland Race (21 June 2026) and the Baltimore Regatta weekend (31 July 2026). A good version keeps finding all three as odd days. They are checks only, never tuning data.

### Open questions for Liam

- How many boats are enough to stop widening a window? It needs a config key and a tested value, not a guess.
- Which behaviour cards come first? Design v2 says four or five normal ones and one unusual one.

Still later: movement on landscapes, hotspot agents, the agent-based model and its backtest loop, and retiring U / L / S.
