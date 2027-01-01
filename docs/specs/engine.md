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
| Planted worlds | `sim/worlds.py`: `constant_rate`, `planted_regions`, `known_plus_residual`, `recurring_burst`, `small_hotspot`, `two_known_layers` | – | `World(cells, looks, truth)` | `sim/tests/test_worlds.py` |
| Looks | `engine/looks.py: build(split)`, `with_detections(split)`, `engine/gfw.py: passes` | `reference/presence_2km` and either (`s1`) `coverage/exposure`, `detect/detections`, `reports/detect_prob.json` or (`gfw`) `raw/gfw_sar.parquet`, `reference/cells` | `engine/looks` | `engine/tests/test_looks.py` |
| Observation (layer 2) | `engine/observation.py: fit_rate` (`expected`, `loglik` are done) | – | – | `engine/tests/test_observation.py` |
| Regions (layer 3) | `engine/regions.py: cluster` | `reference/cells`, looks | `engine/regions` | `engine/tests/test_regions.py` |
| Known + residual (layer 4, static) | `engine/layers.py: fit`, `expected` | looks, regions | `Fit(beta, residual, tied)` | `engine/tests/test_layers.py`, `test_several_layers.py` |
| Sightings (#604) | `engine/sightings.py: build`, `engine/sky.py` | detections and looks, regions, fit, `reference/cells` | `engine/sightings` | `engine/tests/test_sightings.py`, `test_sky.py` |
| Suspects (#581) | `engine/fixed.py: run()`; `python -m engine.fixed`, not part of `make engine` | `engine/sightings`, `engine/looks` | `engine/suspects` | `engine/tests/test_fixed.py` |
| Maps | `engine/maps.py: build`, once per view | fit, looks, regions | `engine/maps` | `engine/tests/test_maps.py` |
| Evidence (layer 5) | `engine/evidence.py: residual_llr`, `scan`, `burst`, `Visits`, `Returns`, `against_chance` | looks, fit | `engine/evidence` | `engine/tests/test_evidence.py` |
| Behaviour maps (#603) | `engine/behaviours.py: run(split)`; `python -m engine.behaviours`, not part of `make engine` | `reference/presence_2km` | `engine/behaviours`, `engine/shapes` | `engine/tests/test_behaviours.py` |
| Wiring | `engine/__init__.py: run(split)`; `make engine` runs it up to the snapshot date | all of the above | all engine stage files | `engine/tests/test_run.py` |

Schemas for every engine stage file are in `core/schemas.py`. Config is the `engine:` block in `config.yaml`.

### Which data made a result (#599)

Every stage file made from real data carries the SHA-256 of each `raw/` file behind it, next to its config hash. Config `made_from` lists what each stage is made from; a stage made from other stages inherits their checksums, so `engine/maps` names the radar and ship downloads although it reads neither. **A new stage file needs a line there**, or writing it from real data raises.

| When you read a stage file | What happens |
| --- | --- |
| A raw file behind it changed, or a folder such as `raw/s1` gained a file | `read_stage` raises: "engine/maps is out of date: raw/gfw_sar.parquet changed since it was made" |
| It was written before #599, one of its inputs was, or the raw file is not on this computer | It is read, with a warning that nobody can tell whether it is out of date. Rebuild it to get rid of the warning |
| It is simulated | No check and no checksums: its seed and config name the data |

Checksums come from `raw/manifest.json`. A file touched after its manifest entry was made, or not in the manifest, is hashed itself, once per process (0.3 s for the 175 MB presence file), so an edit by hand is noticed too. To see what made a file: `pq.read_schema(io.stage_path("engine/maps")).metadata[b"narco"]`.

The patrols' learnt state (`patrol/bandit_state`) is left out on purpose: a new download must not erase what crews taught it. Rasters, `data/snapshot.json` and files under `reports/` carry no stamp, so a change there is not noticed.

## The model

```
E[y_look] = (Σ beta[k] · known[k] + r[region] · season) · exposure · p_detect      every beta >= 0, r >= 0
r ~ exponential prior with mean engine.residual_prior_rate, identical in every region
```

- **Joint fit.** All betas and every `r` are fitted together as a non-negative Poisson model. Layers are never removed one after another: the result would depend on the order. Each region's residual is integrated out exactly; the betas are averaged over their posterior by importance sampling around its single peak, with the same points every run (`test_layers.py`, `test_several_layers.py`).
- **Adding a known layer** (#584). `engine.known_layers` maps a looks column (its name ends in `_hours`) to the AIS it adds up: `vessel_types`, and optionally `moving` (above `engine.stopped_below_kn`, or not) and `around` (how many grid steps from the look's own cell; 1 is the ring next to it, about 6 km across). A plain list of types still works. Each layer is one more column in `engine/looks` and one more entry in `Fit.beta`; nothing else changes. A layer with no data raises, and looks outside any layer's own dates are dropped and logged.
- **Cargo ships under way are looked for around their AIS position too** (#671). AIS is hourly here, and a ship at 12 knots crosses about 20 km in that hour, so radar rarely sees it in the cell AIS put it in: about 0.39 boats matched per ship expected in 2 km cells against 0.93 (0.71 to 1.16) in 20 km blocks off West Cork. That second number is for cargo ships only and says nothing about how often radar misses small boats (#585). Stopped hours, moving hours here and moving hours next door are therefore three layers. Gain over one cargo layer on the unseen months, log-likelihood, 90% range from redrawing weeks:

  | coast | all boats | boats without AIS |
  |---|---|---|
  | West Cork, two cut-offs | +39.5 (24 to 53) and +32 (18 to 45) | -1.4 and -1.6 (not clear) |
  | Donegal | +30 | -4.5 (-8.4 to -0.9) |
  | Rías Baixas | +164 | +12 |
  | Gibraltar | +93 | +32 |
  | Holland | +46 (not clear when cells are redrawn) | -14 (-26 to -1; not clear when cells are redrawn) |

  It costs a little for boats without AIS off Donegal and Holland. The West Cork flags stay the same 16 places.
- **Layers too alike to separate are reported.** `Fit.tied` lists the smallest groups where any one layer can go without a noticeable loss but not all together, noticeable meaning past the `interval` point of a likelihood ratio. The run logs a warning; only the group's sum means anything, not each beta.
- **Betas run a little low** (about 6% in the two-layer test worlds, 11% with one layer), because the residual's prior is never exactly 0 and takes a share of what a layer explains.
- **One season for the whole sea** (#591): the log of `season` is a yearly sine wave with two weights, averaging 1 over the looks, fitted together with the rest. Sea-wide on purpose: a wave per region could swallow that region's own busy month. Without all twelve months in the looks there is no season. On West Cork every boat runs 0.7 to 1.3 times the usual over the year.
  - Held out (after 28 Nov 2025): +22 for all boats (7 to 37 by weeks, 13 to 30 by cells) and +10 without AIS (5 to 16; 6 to 14). After 26 Feb 2026: +33 and +15. Two waves do no better.
  - Elsewhere it is mixed: all boats +49 Rías Baixas, +21 Gibraltar, +11 Holland, -5 Donegal; without AIS +24 Gibraltar, about 0 on the others.
  - **Tried and left out**, same test, same rule (better at both cutoffs with weeks and with cells redrawn): weekends (-10), moon phase (0), spring tides (-7), distance to coast with usual cargo traffic (-34).
- **Not absorbed.** A residual hotspot next to a busy AIS ground must stay in the residual. This is the key test.
- **Two maps, never merged.** *Residual*: looked often, and something is there that no known layer explains → worth checking. *Ignorance*: barely looked → worth looking at (an image, never a patrol). A cell with fewer than `engine.min_looks_trusted` looked days is never shown as unusual. A season needs only its share of them (winter has a fifth of the looks, so about 12 of 60), and starts from its own average over the whole sea instead of the year's (#652, Liam 24 Dec). On the unseen second year that predicts better than the year's average in both views (+7 for all boats, +9 without AIS), and no winter or spring cell was ever trusted before. For all boats one map for the whole year still predicts better than four seasonal ones (by 97): each season has been seen only once.
- **Maps are per cell** (#488): each cell's residual is estimated from its own looks, with the same learned prior everywhere (#629). The fit stays per region.
- **What counts is extra boats relative to √(expected).** One boat where 0.05 is expected is strong evidence; in a busy lane it is noise.

## Things that never move

A buoy looks unusual forever (#581). But a boat without AIS that visits one spot every month or so gives the same detections, so **a repeated spot is never explained from its detections alone**.

- **Listed objects are explained.** `reference/fixed_objects.csv` holds one row per object: position, kind, the date the source speaks for and its URL. Rows come from public sources only, never from our detections. Today: the M3 weather buoy, 11 Irish Lights buoys and 3 lighthouses on rocks. Lighthouses on the mainland are left out: they are not at sea, and the busy water below them is.
- **How.** An object covers the one 0.01 degree spot it falls in. `y_fixed` in `engine/looks` counts the detections there without an AIS match; they stay in `y`. `layers.fit` gives each such cell its own object rate from `y_fixed`, and fits the betas and residuals to the rest of `y`. The two parts of a cell are separate counts, so this is still the joint fit. Objects need no common brightness, and one cannot take up boats elsewhere in its cell.
- **Excess and cluster leave objects out; burst and recurrence keep them.** An object has no excess over its own rate, but left in, it hid a steady hotspot in the same cell in 12 of 20 test seas. Now such a hotspot, as strong as the object, is found in 19 of 20, and so is one in the next cell.
- **What is lost:** a boat that visits a listed object's own spot at a steady rate reads as the object. A sudden busy spell there can still show as a burst.
- **Suspects stay unexplained.** `python -m engine.fixed` lists spots seen on `engine.fixed.suspect_min_days` separate days, never with AIS and not listed, for a person to check on a chart. The value is `null` until Liam decides, and only that command raises.
- **`engine/sightings`** names the listed object a sighting sits at (`object`), with or without AIS.
- **On West Cork** 27 of 2805 detections sit at 7 of the 15 objects. M3 is no longer flagged, and the engine's held-out log-likelihood is 13 higher (-10,634 to -10,621, fitted before 27 Nov 2025).
- **GFW rounds positions to the nearest 0.01 degree** (#636). At the 15 listed objects' published places, the nearest spot holds 27 detections without AIS and the spot by a south-west corner rule 4. Radar and AIS positions of anchored ships follow the same rule. Until #636 both were read as corners, so everything sat about 650 m too far north-east.

## Two views: every boat, and boats without AIS

Cargo hours explain 11% of West Cork's 2,805 detections, but GFW matched 69% to AIS, so a small group of boats without AIS drowns in identified traffic. The engine therefore judges the sea twice (#582), on the same regions:

- **`all`**: every boat radar saw. Being on AIS does not make a boat innocent.
- **`no_ais`**: only boats without an AIS match (`y_no_ais` in `engine/looks`; `looks.views` splits them).

`engine/maps` and `engine/evidence` have a `view` column. Each view has its own fit, sea average, clumpiness, cell prior and nulls. `engine/sightings` has one row per boat and keeps the full view's expectation.

- **One budget.** All tests of all views share `false_alarms_per_region_year`, so each gets half of what it had. The price: places just above the bar in the full view fall below it.
- **`null_shuffles: 999` still resolves it**: 0.25% per test over two years. Thresholds are read as "the k-th largest of n redraws is passed k / (n + 1) of the time"; numpy's default quantile let 0.35% through at that rate.
- **How often chance alone gets this far** (`chance` in `engine/evidence` and `engine/findings`, #610): the share of redraws scoring as high, or the exact tail for excess. It is for one test. It is not the chance that a flag is a smuggler, nor that it is innocent.
- **A flag near its bar no longer hangs on the draw** (`engine.null_finer`, `against_chance`). With 999 redraws about 2 lie beyond the bar, so it moved by about a tenth between two sets. A test whose chance is under 5 times the wanted rate now gets a fresh set 10 times as large. West Cork then has 17 flags: the cluster in region 19 without AIS is back (chance 1 in 1,000, bar 1 in 501). It had not been lost to the fifth test, as written on 25 Dec, but to one unlucky set of redraws.
  - Most tests are nowhere near their bar and stop after 199 redraws, once so many beat the score that its chance cannot be as low as the wanted rate (odds under 1 in 100,000). Their `threshold` is then an estimate from those redraws. The whole engine takes 2 to 2.5 minutes on West Cork (3 before) and 17 on Rías Baixas, with three times the boats.
  - Tested and left out: a curve fitted to the redraws' tail (Gumbel or exponential). It is steadier (5% off instead of 6%, from 1,999), but in quiet regions lets chance through 1.5 to 2.3 times too often.
- **An unknown match is not "no AIS".** The full view counts the boat; its look is left out of `no_ais` and the run logs how many. GFW's West Cork data has none.
- **`s1` has no match flag**, so it gets only the full view, with a warning, and that view keeps the whole budget.

| West Cork tests flagged, of 160 per view | excess | cluster | burst | recurrence |
| --- | --- | --- | --- | --- |
| before, one view | 4 | 8 | 1 | 1 |
| `all` | 3 | 7 | 0 | 1 |
| `no_ais` | 3 | 4 | 0 | 0 |

- **In both:** the mouth of Bantry Bay (cluster and excess), the M3 weather buoy (9 boats, all at one position: a fixed object, #581), 51.46N 9.23W (9 boats, none with AIS, on 9 days) and 51.19N 7.94W (20 boats, 17 without AIS).
- **Only in `no_ais`:** two weak excesses, 51.62N 8.65W (5 boats, 4 without AIS) and around Cork Harbour's mouth, 51.82N 7.99W (40 boats, 19 without; it was flagged before the budget was shared).
- **Only in `all`:** Cork Harbour approaches (221 boats, 5 without AIS), 51.13N 8.53W (30 boats, 14 without; just under the bar in `no_ais`, 9.9 against 11.3), 51.45N 9.90W and 51.85N 8.00W, and region r14's rhythm.
- **Lost to the shared budget:** 51.46N 9.86W (cluster), the summer 2026 burst in r14, and the full view's excess at 51.82N 7.99W.
- **What each view hides.** `all` hides a few boats without AIS among many with it. `no_ais` hides every boat that has AIS on, however oddly it behaves, and has a third of the data, so it misses weaker patterns. Its boats are not all dark: a missed match, a fixed object or a small boat that needs no AIS all count.

## What a look counts

- **`y` counts every boat radar saw** (#485): the sum of `p_boat` over all non-ghost `detect/detections`, any size, matched to AIS or not. Not `match/events`: its dark events have already dropped matched boats and large ships, which are what the known layer explains.
- **`p_detect` needs a length mix.** The curve in `reports/detect_prob.json` is averaged over `detect_prob.length_weights`. That is null until #365 sources one, and `looks.build` raises until then. The curve covers boats under 24 m; for larger ships `beta` absorbs the difference in level, but not in how wind affects them.
- **Rough passes are not looks.** Two usable passes on one day are one row: exposures add up, `p_detect` is their exposure-weighted mean.
- **AIS hours of 0 mean "none seen"** only on days the presence data covers. Looks outside that range are dropped and logged.
- **Satellite tracks on which AIS matching failed** (`looks.unmatched_tracks`, #676). GFW says of each boat whether it matched an AIS signal; about 31% do not. On one morning pass, seen every 6 days from 2 July 2026, 74 of 98 do not, while the number of boats is normal and other passes over the same water are too. Beside a cargo ship that was broadcasting, 60% of that pass's boats have no match, against 14% overall. So the ships were transmitting and the source did not match them. It looks better again from late October, with too few boats to be sure.
  - Every look of such a track leaves the view without AIS, empty cells too, and stays in the view of all boats. `matched` is then unknown in the sightings. The log names the tracks (17,043 of 759,861 looks here).
  - A track failed only if two shares are both too high for chance (`engine.unmatched_by_chance` over all tracks): boats without a match among all its boats, and among those beside a broadcasting ship. The second keeps a track that crosses truly dark boats. And most of its boats beside a broadcasting ship must have no match: with thousands of boats per track, chance alone called sound tracks failed in Rías Baixas and Gibraltar, where that share is 10 to 19%. With this rule no track fails on the four other coasts; in the Irish Sea two do.
  - On West Cork this changed what the view without AIS says. One flagged spot (region 36) is gone: false "no AIS" boats had helped to make it. Two areas (regions 12 and 21) now clear the bar.
- **After 30 June 2026 radar sees about a quarter more boats per look** than in the same months of 2025 (18% more without AIS, once the failed tracks are left out). The satellites' tracks moved then. It is not double passes: every look is one pass. Whether there were more boats or the new tracks see better, this data cannot say. Burst, spell and recurrence allow for it, because they compare each day with the neighbours' day (#673); excess and cluster compare places, not dates, so a change everywhere does not touch them.

## Two radar sources

`engine.radar_source` picks one; they are never mixed, because they see different boats.

- **`s1`**: our own Sentinel-1 processing. Activity is in boats. Needs downloaded scenes and the length mix.
- **`gfw`** (default, #562): two years of Global Fishing Watch detections, the only real radar we have. Activity is in *boats GFW can see*, so `p_detect` is 1 by definition. Most small inshore boats are missing, and there is no wind: a windy pass counts as a full look. **GFW reports nothing within 1 km of shore** ([its data caveats](https://globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/data-caveats)), yet `exposure` still counts that strip as looked at (#646): the 165 cells with at least three quarters of their sea in it hold 10 detections, where the open sea's rate gives 82.
- **A look counts what GFW can report, not the cell's sea** (#649). GFW rounds positions to a 0.01 degree grid, so a 2 km cell sees boats only through the 2 to 6 grid spots it happens to hold. `reference/gfw_spots` lists every sea spot, its cell, its area and its distance to land; exposure is the visible area over a full cell, 0.19 to 1.17 on West Cork. Counting sea instead made cells with more spots look busy.
- **What it changed on West Cork:** on the unseen second year, the simplest model that knows each cell's own count led the engine by 144 log-likelihood points before and leads by 52 now (90%: -44 to 143): much of what it "knew" was the grid. False flags on scrambled seas stay on budget: 240 tests per kind, 2.5% allowed, highest 4.2% (2.3 to 7.5). The real run raises 15 flags.
- **Spreading AIS hours does not help.** AIS gives one position per ship per hour, so a passing ship skips cells. Averaging the hours over the cells within 1, 2 or 4 lowers the held-out score by 70 to 157 points for all boats, at both cutoffs. Adding a cell's usual cargo hours to the day's gains 56 and 33 for all boats, but not when cells are redrawn, and nothing without AIS. Rule set beforehand: better on both or no change. Not added.
- **Nothing within 1 km of shore is a look** (#646). GFW [reports no radar boat there](https://globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/data-caveats) (`engine.gfw_blind_m`). 777 of 16,164 spots go, and 150 of 3,260 cells have none left. So **this source can say nothing about coves, piers and beaches**; only our own scenes (`s1`) could.
- **Boats on land or in that strip are left out**, with a warning: 29 on West Cork, 8 without AIS. The coastline is about 1 km off, so some are real.
- **Boats beyond the region's edge count nowhere** (#643). A cell the edge cuts has only the sea share of its inner part, but used to count the boats of the whole cell: 32 boats in 158 cells. One such cell, 51.95N 10.41W, was flagged as a cluster in both views on 5 boats, 4 of them outside. Without them West Cork has 15 flags instead of 18: those two, and a burst in r33 that sat on its bar (13.1 against 13.0) and went when the thresholds were redrawn.
- **Where GFW's satellite looked** is recovered, not given. Sentinel-1 repeats its ground track every 12 days, so detections stacked by (day in the cycle, hour) fill in each swath (`engine/gfw.py`). Passes that together are wider than one swath belong to different tracks. This needs detections from a much wider area than the region.
- **Passes before and after 30 June 2026 never share a footprint** (#650, `engine.gfw_tracks_moved`). A shifted pass that saw boats in one strip only fits inside the old swath, and used to claim all of it: 1,381 looks on 1 August and 30 September 2026 that never happened. They are gone, with no boat lost.
- **The change in tracks does not raise false flags by itself** (#648). From July 2026 radar saw 19% more boats with AIS per look than a year before, and 38% more without. `validate.noise --nulls step` puts that rise into an otherwise flat sea: over 12 seas every test stays at 1.0 to 3.3%, 5% allowed (480 tests each). Why it rose is still unknown.
- **Two passes in one hour** (#641): since July 2026 two satellites can pass in the same hour. Together they are 770 to 850 km wide over the Netherlands and up to 408 km around Gibraltar; near Ireland it never happens. The recovery used to claim the sea between them as looked at. It now cuts along the widest empty strip that leaves two swaths, and raises if there is none.

## Other coasts (#641)

`make area AREA=holland CUTOFF=2026-11-26` runs the engine on another box of config `areas`. `NARCO_AREA=<name>` does the same for any command; unset is West Cork, whose looks and evidence are unchanged to the last digit.

- **An area is only a box.** Its UTM zone, `epsg`, `x0` and `y0` follow from it, by the rule that gives West Cork's own values. Every other setting is shared.
- **Rough stages.** `python -m reference.rough` builds cells and AIS hours from `raw/gfw_presence.parquet` and `raw/land-10m.json` (`npm pack world-atlas@2.0.2`, unpack, `package/land-10m.json`). The coast is about 1 km off.
- **Keep areas apart:** give each its own `NARCO_DATA`, as the make target does. Reading another area's stage raises as stale.
- **Only the `gfw` source.** The `s1` chain still assumes UTM 29N; `detect` refuses scenes in another zone.

Boxes were fixed before any result, about West Cork's sea area each. Same settings, 727 days or slightly fewer, 40 regions, 320 tests each:

| | West Cork | Rias Baixas | Gibraltar | Donegal | Holland |
| --- | --- | --- | --- | --- | --- |
| Box, lon and lat | -10.6 to -7.9, 51.1 to 51.95 | -10.1 to -8.6, 41.85 to 42.95 | -6.9 to -5.0, 35.75 to 36.75 | -9.7 to -7.6, 54.3 to 55.5 | 3.0 to 4.8, 51.7 to 52.8 |
| UTM zone, sea km² | 29, 12,369 | 29, 11,966 | 30, 11,460 | 29, 12,517 | 31, 11,251 |
| Looked days per cell, median (5th percentile) | 282 (140) | 196 (190) | 189 (187) | 280 (208) | 282 (144) |
| Boats radar saw | 2,799 | 9,259 | 23,516 | 1,063 | 38,824 |
| Matched to AIS | 69% | 83% | 89% | 42% | 88% |
| Explained by cargo hours | 12% | 15% | 23% | 4% | 26% |
| Flags, `all` + `no_ais` | 11 + 7 | 32 + 21 | 30 + 18 | 8 + 5 | 41 + 26 |
| excess | 2 + 2 | 8 + 9 | 6 + 6 | 3 + 2 | 7 + 5 |
| cluster | 8 + 5 | 18 + 12 | 20 + 10 | 5 + 3 | 25 + 15 |
| burst | 1 + 0 | 3 + 0 | 3 + 2 | 0 + 0 | 8 + 5 |
| recurrence | 0 + 0 | 3 + 0 | 1 + 0 | 0 + 0 | 1 + 1 |

Held-out gain over the engine (first year predicts the second, 90% by weeks):

| Model, view | West Cork | Rias Baixas | Gibraltar | Donegal | Holland |
| --- | --- | --- | --- | --- | --- |
| rate per cell, `all` | +144 (29 to 254) | +759 (589 to 936) | +2374 (2074 to 2711) | +40 (-16 to 95) | +4959 (4315 to 5660) |
| cell map, `all` | +80 (19 to 144) | +492 (384 to 603) | +1628 (1353 to 1915) | +49 (7 to 91) | +4260 (3732 to 4843) |
| cells from region, `all` | +206 (146 to 272) | +798 (672 to 927) | +2184 (1896 to 2514) | +73 (30 to 118) | +4504 (3978 to 5083) |
| cell map, `no_ais` | +29 (11 to 47) | +36 (-37 to 100) | **-148** (-225 to -70) | +20 (-19 to 54) | +448 (320 to 570) |
| cells from region, `no_ais` | +19 (10 to 27) | +206 (159 to 252) | +138 (91 to 190) | +24 (-10 to 59) | +518 (388 to 644) |

False flags on scrambled seas, all kinds and both views together (`--runs 2 --seed 1 --per-region-year 0.1005 --shuffles 199`):

| Scramble (allowed) | West Cork | Rias Baixas | Gibraltar | Donegal | Holland |
| --- | --- | --- | --- | --- | --- |
| `poisson` (16) | 2 | 8 | 7 | 4 | 8 |
| `clumps` (16) | 10 | 13 | **47** | 6 | **71** |
| `days` (8) | 6 | 8 | 5 | 4 | **19** |

- **The table above used the old regions and looks.** Run again on 24 Dec with blocks (#595), GFW's grid and the shore strip (#646, #649), the exact bar (#651) and the shifted tracks (#650). Flags, all boats + without AIS, of 160 tests each:

  | | West Cork | Donegal | Rías Baixas | Gibraltar | Holland |
  | --- | --- | --- | --- | --- | --- |
  | Before | 11 + 7 | 8 + 5 | 32 + 21 | 30 + 18 | 41 + 26 |
  | 24 Dec, four tests | 13 + 3 | 9 + 7 | 29 + 12 | 41 + 21 | 49 + 37 |
  | 25 Dec, five tests (200 each) | 13 + 3 | 7 + 7 | 33 + 11 | 29 + 14 | 50 + 35 |

  Holland's and Gibraltar's false-alarm rates were not measured again, so read their extra flags with care.
- **The rhythm test found the working week, blind** (25 Dec). In Rías Baixas it flags eight regions with every boat counted and one without AIS, all with a 7-day period. In those regions radar saw 14 to 15.5 boats per 1,000 looks from Monday to Thursday, 9 on Friday and about 2 on Saturday and Sunday. Nothing in the engine knows about weekdays. It is a real, repeated human pattern found in real data, though an innocent one: a known layer for local fishing should explain it (#583, #606).
- **One flag hung on how the regions were drawn.** The open sea south of Baltimore (51.28N 9.24W, 26 boats, 20 without AIS) was flagged in both views on the old regions: 13.8 against a bar of 10.6 without AIS. In its block it scores 8.3 against 10.7, because the block's own average already holds those boats. It is worth a look at best, not a finding.
- **The false-alarm budget does not hold on busy coasts.** In Holland, *burst* in the full view flags 14% (8 to 23) of regions with `days`, where 2.5% are allowed. One clumpiness for the whole sea, and Poisson for *cluster*, do not fit crowded water.
- **`clumps` itself breaks there.** It treats touching cells with boats on the same day as one group: at most 6 boats on West Cork, but up to 55 around Gibraltar and 128 in Holland. Moving such blobs makes seas clumpier than real, so 47 and 71 overstate the problem.

- **West Cork-only settings that go wrong elsewhere.** No listed objects outside Ireland, so wind farms, mussel rafts and platforms stay unexplained. Cargo hours as the only known layer explain 4% to 26% of boats, so ordinary traffic is flagged on busy coasts. Around Gibraltar the cell map predicts boats without AIS worse than the regions do; one learned prior for all cells may not suit so uneven a sea (not tested).
- **Holland:** five regions over known or planned wind farms hold 42% of all boats without AIS, and most of the no-AIS bursts. Which farm is where comes from general knowledge, except Hollandse Kust West's position ([GEM](https://gem.wiki/Hollandse_Kust_(West)_wind_farm)). Nobody has checked the spots against a chart.
- **Donegal:** only 42% of boats match AIS, 30% beyond 50 km. That may be poor AIS reception, false detections or boats without AIS; this data can't tell. Read its `no_ais` view with care.
- **Flags on a busy coast are not a work list.** Fix a coast's known layers, listed objects and noise budget before anyone acts on its map.

## What more satellite passes would buy (#578)

Planted visits to one cell of a quiet simulated area (81 cells), today's tests at today's false-alarm rate, 50 seas each (give or take up to 14 points). West Cork's real rate is 0.39 looked days a day. Extra passes also see more ordinary boats. Radar is assumed to see every boat that is there. Found by cluster, spell or recurrence:

| Planted | today | 2 times | 4 times | 8 times |
| --- | --- | --- | --- | --- |
| one boat, 2 h, weekly | 14% | 52% | 90% | 100% |
| one boat, 6 h, monthly | 2% | 52% | 92% | 100% |
| one boat, 12 h, monthly | 44% | 98% | 100% | 100% |
| six boats at once for 12 h | 22% | 36% | 66% | 98% |

Twice the passes buys more than any change to the engine so far. That makes a second radar source (#619, #620) or night lights (#586) the next thing worth working on.

## All of Ireland (#597)

Five more boxes in config `areas` complete the coast with West Cork and Donegal. They were fixed before any result and share every setting. 727 days, 40 regions, 400 tests each, rough coastline (`reference.rough`). Run 27 Dec with rhythms at a spot (#687).

| | West Cork | Kerry, Clare | Galway, Mayo | Donegal | North coast | Irish Sea | South-east |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Boats radar saw | 2,748 | 1,591 | 1,173 | 990 | 2,914 | 8,154 | 5,666 |
| Flags, all boats + without AIS | 13 + 4 | 16 + 10 | 13 + 9 | 8 + 7 | 18 + 21 | 29 + 23 | 29 + 19 |

- 219 flags of 2,800 tests, in 96 regions. About 6 are expected from chance alone. False-alarm rates were only measured on West Cork.
- **Most of the strongest have a plain reason nearby.** Without AIS: Dundalk Bay, Gigha, the Boyne mouth, Lough Swilly, Galway Bay, Rosslare. The engine knows cargo ships only, so ports, fish farms and small fishing boats stand out. Nobody has checked the spots against a chart.
- **Weekly rhythms** in the north Irish Sea (Gormanston to Skerries) and off Kintyre, both views: a working week again.
- **One rhythm is worth a closer look, and may be luck.** Lough Foyle (55.12N 7.18W): 6 boats without AIS in two years, all within two days of a new moon, none on the other 258 looked days. Its chance is 1 in 500, just at its bar, and with 560 rhythm tests around Ireland about one such is expected. Three of the six passes were in daylight, so spring tides fit as well as dark nights. The same phase off Drogheda rests on three boats.
- **The check for failed AIS matching (#676) found two more tracks**, in the Irish Sea: 70,632 of 781,025 looks left the view without AIS.

## The sighting record

`engine/sightings` (#604) keeps one row per detection counted in `engine/looks`, so behaviour cards (#605) have something to read. Its `weight` summed per cell and day is `y`; the stage raises if it isn't.

- **What the sensor saw:** time, position, length, whether it matched an AIS ship, and the radar scene.
- **Context:** region, the cell's facts from `reference/cells`, sun up or down, moon phase. A cell flag that is true nowhere in the region counts as a layer nobody built, so it is empty, not "no".
- **What was expected:** `mu_known` and `mu_residual` of the whole look, so several rows can share one value. The fit used these same detections: this is not a held-out forecast.
- **What GFW's gridded data leaves out:** no length and no scene. Time is known to the hour and position to 0.01 degree. `sun_up` is empty when the sun rose or set within that hour.
- **No column yet:** depth, slipway, wind and tide. Tide needs a port's measured constants, not a formula (#589).
- **`s1`** rows have no length and no AIS match; both stay empty.

## Evidence and recurrence

- **Excess:** `residual_llr` is the profiled Poisson log-likelihood ratio of a region's looks for "residual above prior" against "prior residual". Ratios add over looks, and a clean look lowers them.
- **Recurrence** (`Returns`, #687): do boats come back to a spot at a regular phase? Every spot of the spell test, and the whole region, for every period of `engine.periods_days`, phase in steps of a day, and window of `engine.fold_windows_days`. The score is the weaker of two: more than the spot's share of the region, and more than the window's share of the spot's own. The busiest cycle is left out (#601), and three cycles must have a boat, so a period needs over two cycles of data: a yearly one starts to count in the third year.
  - Until 27 Dec it folded the region as a whole, and one cove's monthly visitor drowned in everybody else's boats. Boats planted at one cell on real looks and pass times, 60 each, same budget; named as a rhythm, before and now:

    | Planted | all boats | without AIS |
    | --- | --- | --- |
    | weekly, 8 h | 0% → 48% | 18% → 50% |
    | weekly, 16 h | 17% → 80% | 48% → 92% |
    | every 14 days, 16 h | 0% → 87% | 10% → 87% |
    | monthly, 16 h | 5% → 55% | 12% → 55% |
    | monthly, 24 h | 2% → 67% | 22% → 77% |

    The period named is right nearly every time; 14 days no longer comes out as 7 (#575). Repeat visits found at the spot by *any* test: +4.3 points for all boats (3.1 to 5.6), +2.2 without AIS (1.4 to 3.2). Visits of 4 hours or less still leave too few boats for a rhythm.
    The runs above tried 14 days, but the config missed it until #690. Checked in the engine itself, 100 plants on West Cork's real looks near shore, named as a rhythm in either view on 25 Dec, after #687, and with 14 days: every 14 days for 12 h, 3%, 27%, 77%; weekly for 12 h, 33%, 88%, 88%; monthly for 12 h, 4%, 46%, 44%. Found at the spot by any test, 33 repeat plans together: about 1.7 points more than on 25 Dec. The extra period changes none of West Cork's 17 flags.
  - False alarms on seven noise seas with four scrambles: 101 of 2,240, 4.5% where 5% is allowed. *Burst* in the view of all boats stays hot, 83 of 1,120 (7.4%).
  - Searching every spot raises the bar a little for a rhythm a whole region keeps. The working week of Rías Baixas is flagged in 6 region-views, 9 before.
  - West Cork has none, in either view.
- **The moon is tried as a cause, not only as a period** (#589). The periods 14.77 and 29.53 fold on the real moon (`sky.moon_clock`), so their phase counts days from a true new moon, and the `engine.new_moon_days` around each new moon are one more window, for boats that pick any dark night. All of it stays inside the recurrence test, with the same null and budget. A finding then says "keeps time with the moon, not the calendar" and where in its cycle.
  - **Moon or calendar: told apart.** Boats planted at one cell in 44 of West Cork's 80 regions-by-view, real looks, real budget, 264 plants a row, 3-day windows unless said. Found at the spot, before and now (95% by region). Of 1,215 calendar plants found, one was named the moon; of 831 moon plants, one was named the calendar.

    | Boats follow | 6 boats seen | 10 boats seen |
    | --- | --- | --- |
    | the moon, any phase | 66% → 73% (+1.9 to +11.0) | 99% → 99% |
    | spring tides (twice a lunation) | 16% → 21% (+1.5 to +9.1) | 82% → 88% (+2.3 to +9.1) |
    | dark nights, about 9 a month | 2% → 2% | 9% → 33% (+17.4 to +30.3) |
    | every 30.44 days | 78% → 80% | 99% → 99% |
    | the same three dates each month | 61% → 62% | 98% → 99% |
    | every 28 days | 24% → 26% | 94% → 94% |

  - **The real moon or a steady 29.53 days: not told apart in two years.** True new moons stray at most 0.8 day from a steady beat (0.4 on average), and a fixed window still covers 88% to 92% of the moon's. Of the plants found, the right clock scored higher 58% to 67% of the time, where a coin gets 50%. So "the moon" means "a 29.53-day beat": we know of no human schedule with that period.
  - **Darkness is no driver of its own.** Phase alone explains 94% of how much moonlight a night over West Cork gets. A window of the 10 darkest nights, worked out from the moon's height, did better than 10 days around new moon only for boats that choose by exactly that measure (+34 points). Averaged over three other ideas of a dark night it did worse (-5.1, -7.8 to -2.0; better on one of them), so the simpler one stays. Boats spread over every dark night remain hard to find: 11 or 12 nights a month is too wide to stand out.
  - **Tide itself is not tested.** Spring tides follow the moon, a day or two late, and the 14.77-day fold searches every phase, so it finds them without a port's constants. It can't say what the tide does at an hour or a place, and it can't tell springs from anything else that comes twice a lunation. A rhythm at new moon alone fits dark nights better than springs, which come at full moon too. The Marine Institute's predictions were not reachable.
  - **False alarms** stay at the target: 29 of 640 on scrambled seas (two per scramble), 4.5% (3.2 to 6.4) where 4.0% is allowed.
  - On West Cork's two years the same 17 flags stay and no rhythm is flagged. The nearest is at 74% of its bar, around the first quarter.
  - Every 28 days comes out as 14, or is missed: with 28 among the periods, 6 boats are found 80% of the time instead of 24%, and 30.44 and the moon lose about 4 to 5 points. Not adopted here; a question for #690's list.
- **Thresholds come from each region's own null:** its detections redrawn from Poisson(mu) on its own look days (`_deal_places`), at `engine.false_alarms_per_region_year`. They are never set by hand. *Excess* needs no redraws: its total is Poisson, or a negative binomial when traffic is clumpy, so its bar is exact (#651). Redrawn, it was the third largest of 999 and landed anywhere from 3.8 to 6.1 where the exact bar is 4.6. A circular shift does not work here: it keeps the series' rhythm, and the fold searches every phase (#490).
- **Small hotspots:** `scan` looks inside each region for the group of neighbouring cells with the strongest excess (Kulldorff's circular scan), with its own redrawn threshold (`scan_threshold`). Judging a region only as a whole hides them: 3 hot cells in 100 were found 45% of the time that way and 94% with the scan, both at 5% false alarms (#488).
- **Five questions per region and view** (`engine/evidence`, one row each): *excess*, does the region hold more than the known layer plus the sea's average residual, one rate everywhere? *cluster*, does a group of its cells hold more than the region's own average? *burst*, did it hold more than its own average for one stretch of days? *spell*, did a small spot hold more than its share, and more than its own usual, for one stretch of days? *recurrence*, does its activity come back at a regular phase? They share `false_alarms_per_region_year` equally, over both views.
- **Burst and recurrence hold the region's total fixed** (#568, Kulldorff's conditional form). They ask whether a stretch of days, or a phase, holds more than its share of the boats the region had, and redraw the null by dealing those same boats out again. Before, a burst raised the normal it was judged against, and the residual's prior added about one boat to every region (2,789 expected where 2,748 were seen; without AIS 887 against 846).

  Found at 5% false alarms, planted in half to all of West Cork's regions on the real look days (160 to 480 plants each):

  | Planted | all, before | all, now | no AIS, before | no AIS, now |
  | --- | --- | --- | --- | --- |
  | 7 boats in 10 look days | 31% | 40% | 63% | 74% |
  | 14 boats on one weekday | 1% | 31% | 4% | 70% |
  | 14 boats every 29.53 days | 64% | 74% | 88% | 95% |
  | nothing (burst / rhythm) | 3.1% / 2.5% | 5.0% / 6.2% | 2.9% / 1.9% | 3.5% / 4.4% |

  Full noise test, 8 seas per scramble: burst and recurrence together 205 of 3,840 with `poisson`, `clumps` and `step`, 5.3% where 5% is allowed. Planted visits (`validate.power`): places found stay the same, 58% at the spot near shore, but the weekly rhythm is now named for 83% of 24 h stays (14% before) and 28% of 12 h stays (1%).
- **Cluster stays as it was.** The same form gained nothing there once its redraws were clumpy enough to keep to 5% (7 planted boats: 41% against 52%).
- **A rhythm must survive without its best cycle** (#601). `fold(drop_best=True)` leaves each cycle out in turn and keeps the weakest score, and the null does the same. Without it, one busy day passed as a yearly rhythm: 21 June 2026, the Round Ireland Race. `cycles` says how many cycles had a detection. A yearly rhythm in two years of data has at most two, so it is weak evidence.
- **Bursts of any length** (`burst`, part of #592): windows start on a look day and last 1, 2, 4, ... days, up to half the time watched. It works on a whole region, so a burst in a few cells of a large region can still be missed. Against a flat yearly average, a busy summer is a burst until known layers have seasons (#591).
- **A region's day is judged against its neighbours' day** (`same_day`, #673). Rough seas and the satellite's own good and bad days cover several regions at once. Day totals swing by about 22% (all boats) and 46% (without AIS) beyond chance, and regions within 25 km swing together (p 0.005). So burst and recurrence expect more on days the neighbours ran high and less when they ran low, weighted by distance over `engine.same_day_reach_km`. How far to follow them is learned from the data, a region never counts for itself, and its total stays the same. This is the first blueprint's "small boats only on calm passes", without needing weather data.
  - On unseen days it predicts better, 90% by weeks, at both cut-offs: all boats +17.1 (0.9 to 35.9) and +15.0 (4.7 to 28.0), no AIS +25.1 (7.9 to 42.5) and +20.8 (7.6 to 34.1).
  - Simulated seas with shared good days: 62 of 120 false bursts at 5% before, 8 of 120 now, and 12 of 12 local bursts still found.
  - Noise test, 8 seas, 5% allowed: no line moves clearly. Burst for all boats on `days` stays high at 9.1% (6.4 to 12.7; 8.4% before), so shared days are not why that line runs hot. One busy day survives every shuffle (#664), and that is the better explanation.
  - On West Cork's real two years the same 16 flags stay. The Round Ireland Race day (21 June 2026) drops from 67% to 48% of the bar in the region where it scored highest.
  - Not in the forecast: nobody knows next week's factor. Activity that really happens in neighbouring regions on one day is partly explained away.
- **Tested on 27 Dec and left out** (rules fixed first, West Cork, unseen weeks or days):
  - *Following the last weeks' level in the forecast.* 46 weeks: -8.4 for all boats (-23.7 to 2.7), -1.5 without AIS (-2.9 to -0.1). Weeks swing at random; there is no level to follow.
  - *Dawn against dusk.* As many boats at the evening pass as at the morning one (1.01, and 1.06 to 1.08 without AIS). A factor per region predicts worse: -13 to -23 for all boats.
  - *A curve instead of redraws for the bar*, see `chance`.
- **This year against last** (#593): one 10 km block of 110 changed beyond chance after counting all of them, the mouth of Bantry Bay (51.65N 9.77W): 0 boats, then 14, where 6.9 were expected (p 0.0002). Nothing changed without AIS, and no place went quiet beyond chance. A look back, not a test in the engine.
- **Judging again every week breaks the yearly promise** (#569). Quiet seas judged weekly for a year, as the data grows from one year to two: a region flags at some point 2.7 to 4.5 times as often as in one judgement (monthly: 2.4 to 3.9 times), and a false flag stays 11 to 19 weeks. `engine.false_alarms_per_region_year` holds for one run over the whole period. To keep it for a year of weekly runs, read only flags with `chance` under a quarter of the rate, 1 in 2,000: 11 of West Cork's 17 pass. Which of the two is meant is a question for the team.
- **Why *burst* runs hot for all boats** (7.4% where 5% is allowed). Not the test: on simulated seas as clumpy as real traffic it flags 4.8% (4.0 to 5.8), with or without the same-day factor. The rest comes from the few real days with a crowd, which survive every scramble (#664).
- **No sign of boats following a stopped cargo ship** (blueprint principle 1, tested 25 Dec). In the 7 days after a cargo ship stopped within 3 km, radar saw 211 boats where 187 were expected (chance alone, by shifting the ships' dates: p 0.13), 25 against 22 without AIS (p 0.32). Within 1 and 5 km, nothing either. With these few boats only a large effect would show, so this doesn't rule the idea out.
- **A few boats at one spot within a few weeks** (`spell`, `evidence.Visits`, #592). Cluster needs a spot to stay busy and burst needs a whole region to be, so neither sees six boats in one cove in a fortnight. This one scans spots of 1 to 12 cells and stretches of 1 to 128 days together. It shares the same false-alarm budget, so every test's bar rises a little.
  - Boats planted at a 2 x 2 cell spot, real looks, boats as clumpy as real traffic, the real budget (0.01 false alarms per region and year). Found by any test, four tests against five, 150 plants each (measured before the "own usual" rule below):

    | Planted | all boats | without AIS |
    | --- | --- | --- |
    | 6 in 7 days | 36% → 70% | 75% → 89% |
    | 9 in 30 days | 43% → 87% | 85% → 99% |
    | 6 in 30 days | 6% → 20% | 23% → 37% |
    | 4 in 30 days | 2% → 7% | 6% → 11% |

    These count boats radar *saw*, not visits made. Boats arrive in groups; a comparison without that looked far better (4 boats in 30 days without AIS: 31% → 86%), and was wrong for that reason.
  - **It must beat the spot's own usual too.** Judged against the region alone, a spot that is always busy counts as a spell: 71 of the usual 188 boats at the busiest approach. The extra rule costs nothing for stays up to 30 days at a quiet spot, and loses most 90-day ones (9 boats: 57% → 12% without AIS), which are nearer to a cluster.
  - **On West Cork's two years it flags nothing.** The nearest is at 82% of its bar. The smaller share per test costs no flag once the bars are drawn finely (#610).
- **Chance is as clumpy as real traffic** (`clumpiness`, #559). Boats come in groups, so counts scatter more than Poisson: variance (1 + c) x mu, with one c for the whole sea learned from every region's days (0.15 on West Cork). This form fitted better than variance growing with mu squared (log-likelihood -4229 against -4238; Poisson -4250). Excess, burst and recurrence use it; cluster still uses Poisson and stays within budget.
- **What that costs:** 21 June 2026 (9 boats, 1.2 expected, the Round Ireland Race) no longer clears the bar as a burst. Places just below the bar belong on the watch list (#611).
- **Regions are even blocks of nearby cells**, drawn from position alone (#595), never from the detections they are tested on. Using detections raised 6.5 false flags in 40 regions from pure noise, where 0.3 were wanted. Until 24 Dec they were drawn from cargo hours.
- **The simulator's planted drop site is not a test of this engine.** In the default season radar detects none of its pick-ups before the cutoff (0 to 2 in six seasons), so no radar method can find it. Detection power is tested on `sim/worlds.py`, where the planted strength is known.
- **Noise test** (`validate/noise.py`, #566): real looks, scrambled detections, then `engine.judge`, the same chain `run` uses. Re-run it after any change to regions, fit or evidence: `uv run python -m validate.noise --runs 7 --seed 1 --per-region-year 0.1 --shuffles 199`.

  Share of the 40 West Cork regions flagged, 7 scrambled seas each, at a loose budget of 5.0% per kind (95% interval):

  | Scramble | excess | cluster | burst | recurrence |
  | --- | --- | --- | --- | --- |
  | `poisson`: redrawn from the known layer plus one flat rate | 6.1% (3.8-9.5) | 1.8% (0.8-4.1) | 2.9% (1.5-5.5) | 0.4% (0.1-2.0) |
  | `clumps`: the same, but boats arrive in the real same-day groups | 7.9% (5.3-11.6) | 2.9% (1.5-5.5) | **16.1%** (12.2-20.8) | 2.1% (1.0-4.6) |
  | `days`: whole real days swapped among days that looked at the same cells | - | - | **13.6%** (10.1-18.1) | 3.2% (1.7-6.0) |

  At the real budget (0.5% per kind, 160 regions per scramble) `poisson` raised no flags at all; *burst* raised 7 with `clumps` and 8 with `days`, where 0.8 were allowed.

  The code keeps its budget on Poisson noise. Real traffic is clumpier, and *burst* then fires about three times too often: most of those flags are single busy days in large regions. **Fixed in #559:** redraws now scatter as much as real traffic. Burst then flags 4.2% (1.8-9.4) with `clumps`, 5.8% (2.9-11.6) with `days` and 0.8% with `poisson`, 5% allowed (3 seas each). The `days` scramble says nothing about excess or cluster, because each cell keeps its total. Sentinel-1's tracks moved in late June 2026, so days are only swapped within either side of that date and a change between the two can remain.
- **Both views on scrambled seas** (#582; `--runs 3 --seed 1 --per-region-year 0.1005 --shuffles 199`, 2.5% allowed per kind and view, 120 regions each):

  | Scramble | view | excess | cluster | burst | recurrence |
  | --- | --- | --- | --- | --- | --- |
  | `poisson` | `all` | 2.5% | 0% | 1.7% | 0.8% |
  | `poisson` | `no_ais` | 3.3% | 0% | 1.7% | 0% |
  | `clumps` | `all` | 0.8% | 2.5% | 0.8% | 0% |
  | `clumps` | `no_ais` | 1.7% | 0% | 0.8% | 0% |
  | `days` | `all` | - | - | 1.7% | 0% |
  | `days` | `no_ais` | - | - | 2.5% | 0% |

  Together 12, 8 and 5 flags where 24, 24 and 12 were allowed. Three seas are few: each share is known to about 5 points.
- **Satellite rhythm trap:** Sentinel-1 repeats every 6–12 days. Always fold the residual given the looks, never raw counts.
- **Language:** a flag means "unusual: worth checking". Never "smuggling detected".

## Behaviour maps

What boats do and where, from AIS alone (#603). Nothing here enters the fit or the regions (#595).

- **A behaviour** is a vessel type and an activity: `stopped`, `slow` or `under_way`, cut at `engine.behaviours.speed_cuts_kn`. A cut-off that falls inside one of GFW's speed bins raises. Any vessel type in the presence data gets its own behaviours.
- **A shape** is a connected piece (edges or corners touch) of the smallest set of cells holding `shape_share` of a behaviour's hours in a period of `period_days`. Periods count from the first day of data, so later data never renames earlier shapes; the last one is usually short, and `days` says so.
- **Following a shape.** It keeps the id of the shape it shares most cells with one period earlier; `cells` and `moved_m` then show it grow and move. `before` and `after` are `same` only when each overlaps nothing else, and `ambiguous` for a split or a merge. A move clear of the old cells reads as `vanished` and `appeared`. So does a place that skips a period: it returns under a new id.
- **Sparse behaviours need longer periods.** On West Cork cargo, 30 days is enough for stopped ships (about 4 shapes). Ships under way break into about 130 pieces, 60% of them one cell; over a year the main lane is one shape with three quarters of the hours.
- **The three config values are `null`** until Liam decides them, and only this stage raises.

## Flags in words, places in categories

- **`engine/findings`** (#598): one row per flagged test, strongest first, with where, how many boats, how many without AIS, on how many days, the cargo hours there, how far over the bar, and how often chance alone would pass it. It always ends with "worth checking" and never says why the boats were there.
- **`engine/places`** (#611): every looked-at cell gets exactly one category per view, over the whole period. The first that fits:

  | Category | When | Goes to |
  | --- | --- | --- |
  | `unnamed_pattern` | in a flagged cluster, or a region flagged for excess or a rhythm | patrol |
  | `odd_day` | a boat was seen there during its region's flagged burst | analyst |
  | `not_enough_looks` | fewer looks than `min_looks_trusted` | request an image, never a patrol |
  | `named_pattern` | boats seen, and known layers and listed objects explain more than the residual | nobody |
  | `quiet` | looked at often enough, nothing stands out | nobody |

- **A regular visitor can never become "named"**: only a known layer does that.
- **`quiet` is not "empty".** On West Cork 1,511 of 2,748 boats lie in quiet cells: ordinary for their area, not explained. Only 31 are in cells their cargo traffic explains.
- **Not done:** categories per season or month, and a watch list with its own bar. `times_bar` and the scores in `engine/evidence` say what came close.

## Forecast (#612)

`engine/forecast`: per view, cell and day, what a full radar look is expected to hold on each of the next `engine.forecast_days` days.

- **Known layers** go forward by a cell's usual AIS hours, the residual by the cell's rate and the time of year.
- **Neighbours lend evidence** (#609). A cell's rate starts halfway (geometric mean) between its region's rate and what the cells around it hold, its own count left out. How far "around" reaches is learned from the training days: 3 to 6 km on West Cork, 2 to 6 km elsewhere.
- **For planning only.** Never use it for maps or evidence: a busy neighbourhood would explain part of its own hotspot.
- **Held out, against the best forecaster before it** (`engine, cells from region` without a season), all days after the cutoff, 90% by weeks and by cells above 0 in every row but Donegal without AIS by cells (-0.3 to 15):

  | | West Cork, Aug / Nov 2025 / Feb 2026 | Donegal | Rías Baixas | Gibraltar | Holland |
  | --- | --- | --- | --- | --- | --- |
  | All boats | +82 / +68 / +71 | +17 | +214 | +230 | +229 |
  | Without AIS | +22 / +23 / +23 | +7 | +20 | +72 | +76 |

  The form was chosen on West Cork; the other coasts were not looked at before.
- **The next seven days**, 24 starts two weeks apart from 20 Dec 2025, refitted each time, no gap after the cutoff. Log-likelihood ahead of each rival (90% redrawing weeks):

  | Rival | All boats (750 seen) | Without AIS (242 seen) |
  | --- | --- | --- |
  | same as last week, per region | +308 (239 to 382) | +78 (54 to 103) |
  | same week last year, per region | +320 (241 to 401) | +169 (96 to 260) |
  | the old pipeline's EWMA | +875 (695 to 1057) | +526 (385 to 686) |
  | each cell's own average | +37 (20 to 56) | +26 (11 to 42) |

  Knowing each day's real AIS hours would add 45 more for all boats and 3 without AIS.
- **Do its ranges hold?** For one region over one week, yes: 87.5% of 320 region-weeks fall inside a 90% range in both views. **For the whole sea at once, no**: 3 of 8 weeks fell outside it (2 of 8 without AIS), because good and bad weeks hit everywhere together and nothing here knows the weather.

## Held-out scoreboard (#567)

`make score` (`validate/score.py`) fits every model in `MODELS` on the first half of `engine/looks` and scores the second by Poisson log-likelihood. `uv run python -m validate.score 2025-08-28 2026-02-26` tries other cutoffs. **A change to the model must beat the `engine` row**; add the new model as one entry.

- **A model never gets the test detections.** It does get that day's AIS hours, so the score judges what the model makes of the ships, not a forecast of them.
- **Two intervals.** `gain_lo`/`gain_hi` redraw whole weeks, `cells_lo`/`cells_hi` redraw cells. A gain should be above 0 in both: the second is wide when a few cells make all of it.
- **`where_gain`** sets every model's total to the actual one in each week, so more satellites or a busier year can't produce it. Scores are also shown before and after the tracks moved (30 June 2026).

West Cork, fitted before 27 Nov 2025, 1676 boats in 460,314 later looks, with positions corrected by #636 and boats beyond the region's edge left out (#643) (re-run in #644, which also got the *one rate* and *engine* rows from separate code, before #643):

| Model | Expected boats | Gain over the engine | by weeks (90%) | by cells (90%) |
| --- | --- | --- | --- | --- |
| one rate everywhere | 1478 | -619 | -742 to -509 | -930 to -352 |
| rate per region | 1477 | -220 | -308 to -142 | -357 to -90 |
| rate per cell, shrunk to its region | 1488 | +144 | 30 to 255 | -20 to 333 |
| EWMA, frozen at the cutoff (made for a week ahead) | 1297 | -2069 | -2467 to -1708 | -2385 to -1767 |
| engine | 1529 | 0 | | |
| engine, cell map (#629) | 1505 | +77 | 17 to 137 | -58 to 237 |
| **engine, cells from region (#629)** | 1543 | **+205** | 146 to 272 | 66 to 379 |

The boats without AIS alone (537 in the same looks, each model against the engine's own fit of that view):

| Model | Expected boats | Gain over the engine | by weeks (90%) | by cells (90%) |
| --- | --- | --- | --- | --- |
| one rate everywhere | 418 | -16 | -46 to 12 | -69 to 23 |
| rate per region | 419 | -17 | -46 to 10 | -69 to 22 |
| rate per cell, shrunk to its region | 420 | +5 | -21 to 29 | -35 to 40 |
| EWMA | 430 | -1422 | -1680 to -1148 | -1613 to -1233 |
| engine | 474 | 0 | | |
| **engine, cell map** | 416 | **+27** | 8 to 45 | 7 to 45 |
| engine, cells from region | 467 | +16 | 8 to 24 | 6 to 28 |

- **Boats without AIS are spread far more evenly** (#582): one rate for the whole sea does about as well as the engine's regions (every interval includes 0). The cell map predicts them best.
- **One residual per region is too coarse to predict with**: the plain engine loses to each cell's own average, though since #636 that gain no longer holds when cells are redrawn. One cell gives 81 of the 144. Redrawing 10 km blocks instead of cells gives nearly the same intervals (48 to 408 for *cells from region*), so the last row's win is not neighbouring cells counted twice.
- **Each cell gets its own residual, from one learned prior** (`layers.learn_prior`, #629): a gamma whose mean and shape come from all cells at once, the same everywhere, so no cell gets a normal to hide in. The map uses this. With the old set value of 0.5, over 100 times the real average, it predicted 5965 boats.
- **For forecasting only, a cell's residual starts from its region's.** That beats each cell's own average at all three cutoffs (28 Aug 2025: 268 against 205; 27 Nov: 205 against 144; 26 Feb 2026: 210 against 177). The three tests share most of their days, so they are not three separate confirmations. Never use it for the map or the evidence: a busy region would explain its own hotspot.
- **Splitting cargo hours into stopped, slow and under way does not help**: gain -0.1 (-3.1 to 3.0).

## Which regions fire too often? (#615)

`uv run python -m validate.regions --rate 0.05 --periods 4 --runs 40 --seed 615 --shuffles 199` learns "normal" before each cutoff and judges the days after it with the engine's own tests, period after period. It asks which regions have a wrong idea of normal.

- **Held out:** the first year only trains. Cutoffs 27 Nov 2025, 25 Feb, 26 May and 24 Aug 2026, each judged on 83 days after a week's gap. Regions come from positions alone, so they are the same every time. One number per period scales all residuals to the sea's total (0.74 to 1.22), so more satellites or a busy year is no region's flag. Listed buoys are taken out.
- **Budget:** 5% per test instead of the real one, or nobody would expect a flag in three months. 5 tests x 2 views x 4 periods = 40 tests, so **2 flags expected per region**.
- **Flags come in heaps**, because one busy day can be a burst, a spell and a cluster in both views. So a region is compared with 40 empty seas (`clumps` scramble) sent through the same steps: `chance` is how often *any* region of an empty sea gets as many flags. The first rule, fixed beforehand, was a 95% interval that took the 40 tests as independent, plus flags in two periods. It listed 3 to 6 regions in each of the first five *empty* seas, so it was dropped for this stricter one after the real counts were seen.

**Three of 40 regions fire too often.** They hold 34 of the 106 flags. The other 37 have 72 between them, 1.9 each.

| Region centre | Expected | Actual | Periods | excess / cluster / burst / spell / rhythm | Boats seen (its own past says) | Chance |
| --- | --- | --- | --- | --- | --- | --- |
| **51.60N 9.75W**, mouth of Bantry Bay | 2 | **13** | 4 of 4 | 3 / 4 / 3 / 2 / 1 | 85 (63) | 0.02 |
| **51.74N 8.23W**, off Cork Harbour | 2 | **11** | 4 of 4 | 4 / 5 / 1 / 1 / 0 | 300 (291) | 0.05 |
| **51.49N 10.00W**, west of Mizen Head | 2 | **10** | 4 of 4 | 7 / 2 / 0 / 0 / 1 | 124 (131) | 0.05 |
| 51.40N 9.69W, south of Mizen Head | 2 | 6 | 3 of 4 | 0 / 2 / 3 / 1 / 0 | 35 (34) | 0.78 |
| 51.49N 9.01W | 2 | 4 | 1 | 2 / 2 / 0 / 0 / 0 | 47 (42) | 1 |
| 51.60N 8.34W | 2 | 4 | 3 | 0 / 3 / 0 / 1 / 0 | 37 (25) | 1 |
| 51.51N 8.77W | 2 | 4 | 2 | 0 / 4 / 0 / 0 / 0 | 17 (22) | 1 |
| 51.90N 10.48W | 2 | 4 | 2 | 0 / 3 / 1 / 0 / 0 | 18 (13) | 1 |

Every other region expects 2 as well:

- 3 flags: 51.30N 9.93W, 51.76N 7.98W, 51.53N 10.23W, 51.28N 9.57W, 51.20N 10.46W, 51.16N 8.56W, 51.33N 10.20W.
- 2 flags: 51.41N 10.47W, 51.20N 8.35W, 51.16N 9.67W, 51.16N 9.41W, 51.36N 9.27W, 51.73N 10.35W, 51.21N 8.07W, 51.60N 8.05W, 51.33N 8.55W.
- 1 flag: 51.16N 9.94W, 51.42N 9.48W, 51.71N 10.55W, 51.56N 10.47W, 51.32N 9.05W, 51.53N 8.56W, 51.16N 8.81W, 51.35N 8.80W, 51.42N 8.05W, 51.41N 8.33W, 51.72N 10.07W.
- 0 flags: 51.75N 9.54W, 51.85N 9.68W, 51.84N 9.77W (almost never looked at, so they can hardly flag), 51.17N 9.11W, 51.15N 10.19W.

- **How wide chance is:** in an empty sea a region has 0 to 6 flags (95% of them; mean 1.8), and the worst of its 40 regions 4 to 11, so 6 flags say nothing. A whole empty sea has 57 to 90 flags, mean 72; the real one has 106.
- **Off Cork Harbour and west of Mizen Head the count is the usual one for that place.** What fires is *excess*, because its normal is one average for the whole sea. This is a steady lack in the model, not an event.
- **The mouth of Bantry Bay also changed:** about a third more boats than its own past, as #593 found. That part may be real activity, and is worth checking.
- **What is probably missing there, a guess and not a finding.** The known layers hold cargo ships only.
  - *Cork Harbour:* 96% of the boats were on AIS, so most of it is other AIS traffic at the harbour approach: ferries, tankers, pilot and service craft, fishing. An AIS layer of those types is the thing to try first.
  - *Bantry Bay and Mizen:* fishing out of Castletownbere, and tankers and mussel farms in Bantry Bay. Without AIS 27% and 26%, the same as the whole sea's 28%, so nothing there points to hidden boats in particular. Fishing hours (#583) would test it.
  - Leisure boats and unlisted buoys could add to each. Our AIS download has only cargo and carrier ships, so none of this could be checked.
- **Not a region's fault: *cluster* judged on new days runs hot** in empty seas, 10.5% for all boats where 5% is allowed (6.7% without AIS; every other test 1.9 to 4.5%). Its null is plain Poisson and takes a rate learned earlier as exact. In the engine, which judges the days it was fitted on, it keeps to its budget.
- **Limits:** the last two chances are 2 in 41, just at 5%. The four periods are one year of one coast. Without *cluster*, the test that runs hot here, Bantry Bay (9 flags) and west of Mizen Head (8) still stand out at 0.02 and 0.05, Cork Harbour (6) no longer does (0.24). The real counts used the engine's 999 redraws, the empty seas 199 to save time; with 199 the real total is 111 and the same three regions lead. Nothing in the engine was changed. Measured before the rhythm test followed the real moon (#589).

## Which regions? (#595)

**Regions are now plain blocks of nearby cells** (24 Dec). They find planted activity more often than regions drawn from cargo hours ("today" below, as it was then) or from behaviours and distance to coast. No variant uses a detection. To undo it, give `regions.cluster` the ranked cargo hours again in `engine._regions`.

**What settled it.** The first comparison left one doubt: on scrambled seas *excess* for boats without AIS fired 8.8% of the time with blocks, where 5% is allowed. The rule, written before any new run: blocks stay only if every test in both views keeps to 5% (the 95% interval includes it or lies below), and they still find clearly more planted visits at equal false alarms.

- **The 8.8% was mostly chance.** On 42 fresh `clumps` seas, the same seas for both, that test flags 5.1% (± 0.7) with blocks and 4.7% (± 0.9) with cargo regions. It was the worst of 12 tests on 6 seas. The scramble carries no uneven expectation that blocks pick up: per region, boats drawn over boats expected scatters no more than chance.
- **A small part was a real fault, now fixed.** Boats are whole, so 2 to 4% of the *excess* tests without AIS tie exactly with their threshold, and rounding turned a third to a half of the ties into flags. A tie no longer counts: 4.3% (± 0.7) with blocks, 3.5% (± 0.8) with cargo regions. At the real budget this changes almost nothing.
- **Every test keeps to 5%** in full runs of the engine after that fix, on 8 fresh seas per scramble (320 tests each, 5% allowed):

  | Scramble | View | Regions | excess | cluster | burst | recurrence |
  | --- | --- | --- | --- | --- | --- | --- |
  | `clumps` | `all` | blocks | 5.0% (3.1-8.0) | 4.4% (2.6-7.2) | 4.1% (2.4-6.8) | 1.2% (0.5-3.2) |
  | `clumps` | `all` | cargo | 3.4% (1.9-6.0) | 3.4% (1.9-6.0) | 3.8% (2.2-6.4) | 0.9% (0.3-2.7) |
  | `clumps` | `no_ais` | blocks | 4.4% (2.6-7.2) | 3.8% (2.2-6.4) | 2.8% (1.5-5.3) | 1.2% (0.5-3.2) |
  | `clumps` | `no_ais` | cargo | 4.4% (2.6-7.2) | 1.2% (0.5-3.2) | 0.3% (0.1-1.8) | 0.3% (0.1-1.8) |
  | `days` | `all` | blocks | - | - | 4.4% (2.6-7.2) | 0.9% (0.3-2.7) |
  | `days` | `all` | cargo | - | - | 2.8% (1.5-5.3) | 0.6% (0.2-2.2) |
  | `days` | `no_ais` | blocks | - | - | 5.3% (3.3-8.3) | 1.2% (0.5-3.2) |
  | `days` | `no_ais` | cargo | - | - | 2.5% (1.3-4.9) | 0.9% (0.3-2.7) |

- **Blocks find 6.0 points more planted visits** (90% interval 4.6 to 7.4): 66.2% against 60.2%, `validate.power`'s cut-down grid on a new seed, 1,920 plants, the same ones for both.
- **At equal false alarms 2.8 points are left** (1.4 to 4.2). Both keep to the budget, but blocks use more of it: 124 flags against 79 on those scrambled seas. This raises blocks' bar by 12%, which makes them equal at the loose 5% budget. At the real budget about 5% should do, worth 4.9 points; that figure is an estimate. The gain falls to nothing at 20%.
- **The gain is in busy places:** 57% to 71%, or 67% at equal false alarms. In quiet open sea nothing is left at equal false alarms (58% both).
- **The held-out score is level:** log-likelihood 4 lower for all boats and 13 higher for boats without AIS, fitted before 27 Nov 2025.
- **On West Cork itself** 21 of 320 tests are now flagged, 18 before. The new ones are mostly *excess* in the full view (7, was 2), probably stretches of coast busy with boats that cargo hours do not explain.
- **80 regions still look better than 40** (a proposal, `n_regions` is unchanged): on new places and new seas, full view, equal false alarms per sea, 300 places each, hotspots are found 83% against 71% of the time on real looks (+12 ± 4) and bursts 80% against 76% (+4 ± 3). With the engine's own thresholds the hotspot gain is gone (-1 ± 3) and the burst gain is 6 ± 3.

The first comparison, on the engine before #636:

- **Variants**, 40 regions each. *Today*: cargo hours. *Behaviours + coast*: hours stopped, slow and under way (cuts at 2 and 6 knots, a proposal) and distance to coast. *Blocks*: cell position only. *Coast*: distance to coast only. Also tried: behaviours alone, cargo hours + coast, and a size term in the merge for three of them.
- **Rule, written before any result.** Rank all nine on one cutoff and one set of planted places, then confirm the best against today and the two simple baselines on later days and new places. A change must be clearly better than today (90% interval above 0), clearly worse on nothing, and not lose to a simple baseline.
- **Planted:** 3 touching cells at a random place, holding 17 extra boats over two years (hotspot) or 15 within 14 days (burst). Set once so that today's regions find about half.
- **Equal false alarms:** cluster and burst thresholds are rescaled per variant until each raises 0.2 flags per empty simulated sea. Those seas hold real groups of boats dropped on the cargo layer plus a residual smoothed over 10 km. *Excess* is not rescaled, but counting cluster flags alone gives the same order.

Confirmation (400 places per cell; differences from today, 90% interval; fitted before 26 Feb 2026, 1492 later boats):

| | Today | Behaviours + coast | Blocks | Coast |
| --- | --- | --- | --- | --- |
| Hotspot found, real looks | 45% | 59% (+14 ± 5) | **68%** (+23 ± 5) | 21% |
| Hotspot found, simulated | 31% | 61% (+30 ± 4) | **71%** (+40 ± 4) | 21% |
| Burst found, real looks | 58% | 70% (+12 ± 5) | **81%** (+23 ± 4) | 66% |
| Burst found, simulated | 54% | 66% (+13 ± 5) | **75%** (+21 ± 4) | 60% |
| Held-out gain, `engine` | 0 | +20 (-8 to 47) | 0 (-35 to 35) | -16 (-61 to 31) |
| Held-out gain, `engine, cells from region` | 0 | +19 (1 to 36) | +6 (-16 to 29) | -2 (-32 to 27) |

Held-out intervals redraw weeks; redrawing cells, all of them include 0.

- **Even sizes do the work.** Today's largest region has 638 cells and 11 have 4 or fewer; blocks' largest has 142 and one has fewer than 25 (a cell with no neighbours). A burst drowns in a region of 600 cells.
- **Blocks beat behaviours + coast** by 9 to 11 points on every planted test (± 4), and are level on the held-out score.
- **At the engine's own thresholds the hotspot gain mostly goes** (76%, 80% and 80% on real looks): today's regions then raise 2.5 cluster flags per empty simulated sea, blocks 1.5. The burst gain stays (56%, 77%, 87%).
- **Blocks cost burst false alarms.** Per empty simulated sea they raise about 0.8 burst flags, where 0.2 are allowed and today's raise 0.13 to 0.25. In the noise test (loose budget, 5% allowed) burst flags 6.1% with `clumps` (17 of 280, 7 seas) against 3.3% today (4 of 120, 3 seas), and 5.7% against 5.8% with `days`. Every interval includes 5%, too few seas to rule out a small excess.
- **The number of regions matters as much as the shape** (exploratory, 250 new places, not confirmed). Hotspots found on real looks with 20, 40, 80 and 160 regions: blocks 18%, 69%, 85%, 86%; today 32%, 48%, 40%, 40%. With 160 regions, behaviours + coast predict best (`engine` +129, 81 to 178), blocks less (+71, 29 to 111).

**Still open:** `n_regions` 80, judged with both views and `validate.power`. Behaviour regions stay worth another look for forecasting with many regions.

**Checked again on the corrected looks (#646, #649, #650), 24 Dec:**

- Planted visits flagged at the spot, 78 scenarios of 100: near shore 58% with blocks against 55% before, open sea 53% against 52%. Nothing planted, nothing found.
- The held-out score is level: `engine, cells from region` -10,056 against -10,043.
- 16 flags of 320 on West Cork, 15 before.
- **`days` counts the same busy day again and again** (#664). *Burst* for all boats fires 6.9% of the time with blocks and 6.4% with the old regions, 5% allowed, 16 seas each. But 30 of the 44 flags with blocks come from two regions that each had one day with 4 or 5 boats: swapping days moves such a day and never removes it. That is 2 regions of 40, just what 5% allows; the other 38 flag 2.3% of the time. The test is on budget, and its interval is too narrow.

## What it would catch (#574)

`uv run python -m validate.power --seed 574` plants boats in the real looks, in every view, and counts how often `engine.judge` flags the spot when it did not before. Each plant has a place, arrival times and a length of stay; it becomes a detection only if a recovered pass (06:30 or 18:30 UTC, the middle of GFW's hour) falls inside the stay. The questions are in config `validate.plants`. It keeps every finished scenario, so stop and restart it freely, or split it with `--part 1/4`; results land in `reports/power/<stamp>/power.csv`, a new stamp per engine, config and looks.

**These are upper bounds, and none of it is about coves.** GFW reports nothing within 1 km of shore (#646), so plants stand only where it can report a boat: "near shore" is 1 to about 2 km out. Every boat present during a pass counts as detected; in reality small boats are often missed, and nobody has measured here how often. The last row shows what missing half does.

One boat, West Cork, 727 days, both views, on block regions (#595) with #646, #649 and #651 (`--seed 5`), 100 plants each. First the share that raises a new flag on its region (95% interval), then the share flagged **at the spot** itself:

| Stay | Weekly, quiet near shore | Weekly, quiet open sea | Every 29.53 days, quiet near shore | Every 29.53 days, quiet open sea |
| --- | --- | --- | --- | --- |
| 2 h | 48% (38-58); **24%** | 20% (13-29); **14%** | 11% (6-19); **0%** | 2% (1-7); **0%** |
| 6 h | 97% (92-99); **87%** | 90% (83-94); **87%** | 41% (32-51); **11%** | 4% (2-10); **1%** |
| 12 h | 99% (95-100); **96%** | 100% (96-100); **100%** | 62% (52-71); **49%** | 43% (34-53); **37%** |
| 24 h | 100% (96-100); **95%** | 100% (96-100); **98%** | 92% (85-96); **85%** | 89% (81-94); **85%** |
| 12 h, radar misses half | 97% (92-99); **87%** | 88% (80-93); **85%** | 33% (25-43); **12%** | 8% (4-15); **3%** |

- **Use the second number.** A flag on a whole region only says "somewhere in this region".
- **Near shore only looks easier than open sea:** radar sees part of those cells, and the plant always stands in that part.
- **Earlier tables were wrong about coves.** They showed 98% for weekly 12 h visits "in a quiet cove"; 74% of those cells had their centre where GFW reports nothing.
- **Nothing planted, nothing found**: 0 of 100 near shore and in open sea. Before the exact *excess* bar (#651) 5 of 100 near shore were "found", by the redraw alone.

The rest was measured before #646, #649 and #651, with "cove" meaning any quiet cell within 2 km of land:

- **Quiet** means radar saw no boat there in two years; a cove is quiet and within 2 km of land.
- **Every 14 days** in a quiet cove: 3%, 43%, 86% and 99% for 2, 6, 12 and 24 hours.
- **What counts is how many boats radar saw.** In a quiet cove 3 seen are found 7% of the time, 5 seen 42%, 7 or more about 95%. Of 104 weekly visits of 6 h, radar could have seen 9; of 25 monthly ones, 2.
- **Night arrivals change little** over a whole year: both passes are in the dark in winter and in daylight in summer. A 2 h night visit in midsummer is never seen.
- **One-off gatherings are close to hopeless:** four in five 12-hour ones fall between passes. Of the few radar saw (13 to 21 plants each), 12 boats were always found, 6 about three times in four, 3 hardly ever.
- **A busy stretch** (one 12 h visit a day) in a quiet cove is found 11% of the time after 2 weeks, 53% after 4 and 68% after 6.
- **The rhythm figures here are from before #687**, see *Recurrence* above.
- **Mostly found as a place, not as a rhythm.** `cluster` makes most finds and points at a median of one cell. `recurrence` adds the period for a third of 24 h visits and hardly any shorter ones.
- **Places that already have boats are harder**, measured only on the engine with one view: weekly 12 h visits were found 87% of the time in ordinary places (1 or 2 boats seen in two years) and 71% in busy ones (3 or more), against 89% in quiet coves. Re-run `--part 3/4` and `--part 4/4` for today's figures.
- **The fast path** re-tests only the planted region. On the simulator it must agree with a full run in at least 80% of 12 middling plants (`test_power.py`); on real looks it did for 30 of 30 weekly plants in quiet coves, planted by separate code (#644). It refuses to run if it no longer repeats judge's scores.

**Rerun on the engine of 24 Dec** (two views, listed objects, positions corrected by #636), 68 scenarios of 100 plants, today's regions against plain blocks of nearby cells (#595):

| One boat, quiet cove | Today's regions | Blocks |
| --- | --- | --- |
| Weekly, 6 / 12 / 24 h | 85 / 95 / 98% | 92 / 100 / 100% |
| Every 29.53 days, 6 / 12 / 24 h | 5 / 35 / 94% | 9 / 50 / 98% |
| Weekly / monthly, 12 h, radar misses half | 86 / 8% | 95 / 12% |

- **Boats without AIS on their own do the work:** 98% of finds are in the `no_ais` view, 62% in `all`.
- **Blocks find 8.3 points more** (90% interval 7.6 to 9.0) over all plants, most in busy places (+16).
- **Part of that is a looser bar:** see "Which regions?" for the fresh runs, the size of the gain at equal false alarms and the switch to blocks. With nothing planted, 0.5% of plants count as found with the old regions and 1.3% with blocks (0.8% and 0% of 120 on the new seed).

## Reported cases (#642)

Do the places where police reported a case rank higher on the engine's map than comparable places? `python -m validate.cases` scores one area; with the areas' `case_scores.csv` files as arguments it pools them. **The rule below was written before any score was computed.**

- **The list** is `validate/reported_cases.csv`: 13 drug cases and 1 of illegal fishing gear, 28 Nov 2024 to 26 Nov 2026, from public sources, police and government first. Each row holds the place as reported, how its position was derived, an uncertainty radius and the link. Positions come from open or official sources (Spain's and Portugal's survey and hydrographic institutes, Wikipedia, OpenStreetMap through townlands.ie), named in `position_from`. Where none gives the named place, the nearest one that has a position is used and the radius is 3 km plus the distance between them. No vessel, person or nationality.
- **Left out:** 11 events whose report names no usable place ("in the Strait", "off Huelva") and 10 outside the dates. One of the 11 is the boat stopped 12 km off Cork on 1 July 2025: no direction was given, and it belongs to the Broad Strand case anyway. No Irish fishing detention of these two years turned up.
- **Is the place unusual?** The score of a place is the mean over its disc of the map's residual rate, view `no_ais`, all seasons, trusted cells only. It is ranked among the 200 discs of the same radius most alike in distance to coast and number of looks (`validate.case_controls`). 50 is chance.
- **Was the day unusual there?** Boats without AIS per look in the reported days and the day before, against every other stretch as long at the same place. If radar did not look, there is no answer.
- **One test over all cases.** Cases whose discs touch count as one place, their percentiles averaged. The mean over places is compared with uniform draws, one-sided. Drugs and fishing apart.
- **The simplest rivals:** boats without AIS per look, and closeness to the coast. Closeness means nothing among places matched on it, so all three scores are also ranked among every place in the area (`_any`).
- **How many cases are needed:** about 12 separate places if reported places really average the 70th percentile, about 50 if they average the 60th (one-sided 5%, found 80% of the time). The list has 8 separate drug places in all of Europe, and only 4 lie in areas the engine has been set up for.
- **Bias, whatever comes out.** Cases are reported where police already look, near ports and named beaches. A high score can mean "busy", not "smuggling route"; a low one says little, because radar misses most small boats and night landings fall between passes.

**Result (24 Dec): too few cases to conclude anything, the engine does no better than counting boats, and a score can hang on 2 km.** West Cork, Rías Baixas and the Strait of Gibraltar, the last two on #641's runs, all made before #643 left out boats just outside the box. Percentile among 200 comparable places. *Moved*: the lowest and highest engine score when the position moves by 0.01 degree (about 1 km) in any direction. *First list*: the engine's score with the positions used before they were replaced by openly licensed ones, same rule.

| Case | Engine | Moved | First list | Boats per look | Closeness to coast | Day |
| --- | --- | --- | --- | --- | --- | --- |
| Broad Strand, West Cork | 19 | 18-20 | 24 | 9 | 96 | not looked |
| Vilanova de Arousa | 96 | 85-98 | 81 | 96 | 48 | 24 (0 boats) |
| A Pobra do Caramiñal | 95 | 87-95 | 94 | 94 | 81 | not looked |
| Strait: ten miles off Tarifa | 43 | 41-50 | 41 | 40 | 97 | 99 (5 boats) |
| Strait: Torrelapeña to Bolonia | 1 | 1-3 | 1 | 2 | 94 | 50 (0 boats) |
| Strait: off Punta Camarinal | 1 | 1-16 | 1 | 2 | 60 | 50 (0 boats) |
| Strait: one mile off Tarifa | 45 | 13-56 | 24 | 43 | 51 | 47 (0 boats) |
| Bay of Cádiz approach | 93 | 88-96 | 96 | 93 | 89 | no date |
| **Separate places, mean** | **57** (4 places, p 0.31) | | 62 (5 places, p 0.18) | **54** (p 0.38) | **81** (p 0.014) | 43 (2 places, p 0.64) |

- **Fragile where the disc is small.** Vilanova's new position is about 2 km north of the first. With the first radius of 3 km its score falls from 81 to 1.5; with the honest 6 km it is 96. One mile off Tarifa ranges from 13 to 56 within 1 km. A single case with a radius of a few km says nothing by itself.
- **Fewer separate places than before (4, was 5):** the wider discs of Vilanova and A Pobra now touch.
- **The one Irish case ranks below average** (19), and radar did not look there on those days.
- **The engine's map and a plain count agree within 11 points everywhere.** Against every place in the area they average 54 and 46, and closeness to the coast 86 (p 0.005). That says only that reports name beaches and headlands.
- **Matching on distance to coast is not perfect:** reported places are among the closest of all, so their 200 matches lie a little further out.
- **The high Arousa scores may be fixed things.** Of the 128 detections without AIS around Vilanova, 71% sit at spots seen on 5 or more days; in the whole area it is 15%. Mussel rafts and moorings are a guess: none are in `reference/fixed_objects.csv`. The same goes for the fishing case (99.5, one case, a 15 km disc over most of the ría).
- **The one busy day** (6 and 7 February 2025, Tarifa) is one of two places with an answer, in a 20 km disc, and proves nothing.
- **Not scored:** Muxía (two cases), Faro, Vale do Lobo and Watchet lie outside the areas set up so far. With them there would be 8 places, still short of 12.

## How much the starting values matter (#571)

One value changed at a time on West Cork's two years, all data used. A flag "stays" when the same view and question flags a place sharing at least half its cells.

| changed | flags | of today's 16, stay | new |
|---|---|---|---|
| another random draw (two tried) | 16, 15 | 16, 15 | 0 |
| prior rate 5 times lower, higher | 15, 16 | 15, 16 | 0 |
| rhythm windows 1 and 2 days, 5 and 8 days | 16, 16 | 16, 16 | 0 |
| 30 regions | 14 | 13 | 1 |
| 50 regions | 18 | 13 | 4 |
| 80 regions | 24 | 13 | 8 |

Only the number of regions matters. It sets the size of place the engine compares, so some flags near the bar come and go with it.

## Toy evidence (scratch simulation, 8 Dec)

The toy had 190 busy regions and a look every 6–12 days. The old-style rank scoring never found a planted recurring burst. A blind phase-folding search with a null-calibrated threshold (1% false alarms, confirmed at 0.9%) found 40% of bursts at 5× normal and 87% at 10× normal. `test_evidence.py` encodes a looser version of the second result.

## Not in this version

Landscapes and movement, hotspot agents, behaviour cards, the agent-based model and backtest loop, forecast and decision wiring, and retiring U / L / S. They come in a second skeleton once this version holds up on real held-out data.
