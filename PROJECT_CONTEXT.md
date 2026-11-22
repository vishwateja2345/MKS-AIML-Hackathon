# Project context: Celeris demand forecasting and planning control tower

Briefing for a new teammate or an AI agent. Read this first, then `README.md`, `docs/JUDGE_GUIDE.md` and
`docs/METHODOLOGY.md`. Facts were checked against the repository on 2026-11-21. Paths are relative to the repository
root unless a section says otherwise.

## 1. What this project is

A submission to the MKS AIML Hackathon problem "Celeris Automobili Industrial: Demand Forecasting & Planning Control
Tower". It has two parts:

1. A one-command Python pipeline (`python run_pipeline.py`) that cleans a deliberately messy ERP extract, separates
   data errors from real demand events, estimates unconstrained demand, analyses macro drivers, backtests, and forecasts
   19 months of monthly demand (Nov 2026 to May 2028) for every row of `test.csv`.
2. A web control tower (`python -m celeris.web`) for planners. It reads only the pipeline outputs.

The final forecast is an equal-weight stack of four forecasts. In a five-origin out-of-sample backtest it scores 25.3%
WAPE, against 36.7% for the best baseline (seasonal naive). Everything is reproducible and guarded by 100 tests. The
owner wants to win the hackathon, so correctness of the submission, accuracy, a polished dashboard, clear documents and
a clean repository all matter.

## 2. The assignment (from the hackathon brief)

- One-week project, Core / Advanced / Expert tiers in each of five workstreams. Core is mandatory; the higher tiers
  separate the strongest submissions. Part of the grade is telling data errors (fix them) from real events (model them
  or exclude them, and explain).
- Company: Celeris Automobili Industrial, a fictional tier-1 supplier. About 600 SKUs (601), 7 product families, 6
  regions. All names are fictional and the data is synthetic. History Jan 2019 to Oct 2026 (94 months). Forecast window
  Nov 2026 to May 2028 (19 months).
- Tasks: clean the data; find and explain anomalies; predict `Units_Sold` for every row of `test.csv` (non-negative
  integers, no blanks, test order); build a dashboard that planners and managers can use.

| File (in `data/raw/`) | Rows | What it is |
|---|---|---|
| `train.csv` | 248,248 | Raw ERP lines per SKU-region-month, by requested delivery month. Dirty. Target `Units_Sold`. |
| `test.csv` | 58,219 | Rows to forecast, 2026-11 to 2028-05, clean keys (3,068 series). |
| `macro_indicators.csv` | 114 | 8 indicators, 2019-01 to 2028-05 (the forecast window is included). Dirty. |
| `sku_master.csv` | 601 | Product master and lifecycle (launch, EOL, `Replaces_SKU`, powertrain ICE/EV/Universal). |
| `events_calendar.csv` | 68 | Known business events, some inside the forecast window. |
| `inventory_stockouts.csv` | 5,830 | Supply-constrained months (requested, shipped, back-ordered, lost). Known to be incomplete. |
| `sample_submission.csv` | 5 | Format: `Date, SKU_ID, Region, Units_Sold_Forecast`. |

Business rules in the brief: (1) `Date` is authoritative over Year/Month. (2) A repeated `Record_ID` is a double load:
keep the latest `Load_Timestamp`. (3) `Units_Sold = 0` means no order; a missing row is not a zero. (4) Prices are per
SKU, in USD, equal in every region, and change on 1 January apart from listed surcharges. (5) No sales after `EOL_Date`
or before a planned launch. (6) Customers order on their own cycle (monthly, every second month, quarterly) and it can
change. (7) The forecast window has no supply limits: forecast unconstrained demand, not constrained shipments.

Dashboard requirement: one app with two parts (Training data = what happened, Prediction = what will happen) that share
the filters family, SKU, region, channel and customer. History and forecast sit on one timeline with the forecast marked.
Five required views: Executive overview, Data health, Demand explorer, Anomaly monitor, Forecast & accuracy. Seven
optional views: macro lead/lag heatmap, what-if, procurement plan from P90, lifecycle, stockouts and lost sales, planner
exceptions, data download. All twelve are built. `docs/JUDGE_GUIDE.md` maps every Core, Advanced and Expert requirement
to the file or view that meets it.

The brief names WAPE (sum |actual - forecast| / sum actual) for the accuracy view but does not name the scoring metric of
the hidden test. We assume WAPE, so the submission is the integer median (P50). The original brief is a PDF in the workspace
root (see section 9).

## 3. Deliverables and their status

| Deliverable | Where | Status |
|---|---|---|
| Submission | `outputs/submission.csv` (copy in workspace `SUBMISSION/`) | Done. 58,219 rows, integers, test order. sha256 `36af40a0eeecc6137cd2835bfc96465a5b09d1e7965a806b2e7cf51584e0a514` |
| Cleaned data and data-quality report | `outputs/clean/`, `outputs/dq/` | Done |
| Anomaly register and unconstrained demand | `outputs/anomalies/`, `outputs/clean/demand_history.parquet` | Done |
| Driver analysis (lead/lag, stability, EV shift, events) | `outputs/drivers/`, `docs/DRIVERS.md` | Done |
| Forecast with P10/P50/P90, aggregates, procurement, exceptions, lifecycle | `outputs/forecast/` | Done |
| One-command pipeline and tests | `run_pipeline.py`, `tests/` | Done. 100 tests pass |
| Web control tower (12 views) | `web/`, `celeris/web.py`, `celeris/webdata.py` | Done |
| Documents | `README.md`, `docs/` | Done |
| Film about the project (5 min 24 s) | `docs/demo/Celeris_Demo.mp4` (720p copy); 1080p original on the GitHub release `demo-film`; tour script and click path in `VIDEO_SCRIPT.md` | Done |
| Pitch deck (16 slides) | `docs/presentation/Celeris_Demand_Control_Tower.pptx` and `.pdf` | Done |
| Offline dashboard file, QA notes, talk track with answers to likely questions | workspace `PRESENTATION/` | Done, local only |
| Submission package | workspace `SUBMISSION/`: `Celeris_Source_Code.zip` (code and docs only, about 1 MB, the file for the portal's Source Code field) and `celeris_control_tower.zip` (full package with outputs, about 183 MB) | Done; the full package was verified by a rerun |
| GitHub repository | section 11 | Pushed from branch `main` |

## 4. Key numbers (single source of truth)

| Item | Value | Source |
|---|---|---|
| Backtest design | 5 rolling origins (2023-03, 2023-09, 2024-03, 2024-09, 2025-03), each on the full 19 months, SKU x region x month | `celeris/backtest.py` |
| Final WAPE / bias | 25.3% (25.29%) / -4.5% | `outputs/backtest/backtest_metrics.csv` |
| Seasonal naive (baseline 1) | 36.7% | same |
| 12-month moving average (baseline 2) | 49.9% | same |
| Planner level WAPE (forecasts summed first) | family x month 5.4%, region x month 5.0%, total x month 4.7% | same |
| P10 to P90 coverage, last fold | 80.7% (target 80%), 80.4-81.7% in every size bucket | `outputs/forecast/forecast_summary.json` |
| 19-month forecast (P50) | about 2.75 million units, +2.2% on the previous 19 months, about USD 2.46 bn at list price | dashboard overview |
| Series | 3,093 in the panel (3,083 in `train.csv`, 3,068 in `test.csv`) | `docs/DATA_FINDINGS.md` |
| Data issues | 42,219 rows across 41 issue types, fixed or flagged | `outputs/dq/dq_report.json` |
| Revenue = units x price | holds on 100% of rows after cleaning (97.9% before) | `tests/test_cleaning.py` |
| Missing months | 982, kept as missing, never zero | `docs/DATA_FINDINGS.md` |
| Anomaly register | about 20,000 entries (about 8,500 errors fixed, about 11,700 real events) | `outputs/anomalies/` |
| Lost units restored | 96,231 (81,827 from the stockout file, 14,404 inferred for chip-shortage months missing from it) | `outputs/anomalies/anomaly_summary.json` |
| Tests | 100 | `tests/` |

## 5. What the data told us (findings that shaped the solution)

1. `Record_ID`s run in order of SKU, region and month. That recovers every blank region exactly and exposes 982 months
   missing from the extract.
2. Every error type follows an exact pattern: prices in cents (x100), Europe Jan-Mar 2022 invoiced in EUR (x0.89), India
   Jul-Dec 2021 quantities in packs of 10, units or revenue off by a power of ten, negative units, 7 date formats, label
   variants (31 region spellings, 17 channels, 220 customer spellings). The Jul-Dec 2022 +6% price surcharge is real.
3. The stockout file is incomplete. It lists about 69% of the Electrical Assemblies chip-shortage months (Mar 2021 to Sep
   2022). The other months were just as constrained, so their unconstrained demand is estimated from the measured fill rate.
4. Customers order on cycles (zero share 0%, about 50% or about 67%) and the same series skip the same holidays every year
   (Europe August, North America July), then catch up.
5. Demand follows the industrial cycle with a lead: Hydraulic Systems follows ISM PMI by 2-4 months, Electrical Assemblies
   follows new vehicle orders by 2-3 months, Brake / Chassis / Powertrain follow auto production by 2-4 months. The direction
   is stable; the exact lead drifts by 1-2 months between 2019-2022 and 2023-2026. Macro paths are known for the forecast
   window, so the forecast follows them.
6. EV-only SKUs went from 0% to about 10% of demand in step with the EV adoption index (correlation 0.97). ICE-only SKUs
   fell 41% from 2019 to 2025. EV-only SKUs follow the index in the forecast.
7. Real events to keep and model or exclude: COVID (units halve in Apr-May 2020), the chip shortage, the pre-buy before
   the 9% price rise announced Nov 2022 (about +14% in Nov-Dec 2022, about -9% in Jan-Feb 2023), the Nexon strike, one-off
   bulk orders, customer switches (23), lost accounts (16, forecast at 0), the Helios capacity step, the Middle East &
   Africa opening (Jan 2022), the Orion Driveline retooling in Jul-Aug 2027 (inside the forecast window).
8. Master data contradicts transactions in places (BSS-018 sells before its launch date, PMP-004 has the wrong business
   unit). They are flagged, not silently changed.

Details: `docs/DATA_FINDINGS.md`, `docs/DRIVERS.md`.

## 6. The pipeline

`python run_pipeline.py` runs five stages, then pytest. Flags: `--from <stage>` (clean | demand | drivers | forecast | web),
`--no-tests`, `--fresh` (recompute every backtest). Raw files come from `data/raw/` (override `CELERIS_RAW_DIR`), outputs go
to `outputs/` (override `CELERIS_OUT_DIR`). Output schemas are in `docs/OUTPUT_CONTRACT.md`.

| Stage | Module | Main outputs |
|---|---|---|
| clean | `celeris/cleaning.py` | `outputs/clean/*`, `outputs/dq/*` (issue-level log, summary, before/after profiles) |
| demand | `celeris/demand.py` | anomaly register, series profiles, `demand_history.parquet` with `Demand_Unconstrained` and the model target |
| drivers | `celeris/drivers.py` | macro lead/lag, stability, sensitivities, seasonality, EV shift, event effects |
| forecast | `celeris/forecast.py`, `celeris/models/` | backtest, final forecast, P10/P50/P90, lifecycle rules, reconciliation, procurement plan, exceptions, `submission.csv` |
| web | `celeris/webdata.py` | `outputs/web/data.json` and `arrays.bin` (the dashboard's data pack; git-ignored) |
| tests | `tests/` | 100 tests |

Timing: about 3 minutes end to end with the caches (167 s on a fresh clone, of which the tests are about 100 s). `outputs/`
is committed, including the caches (`outputs/backtest/*.parquet`, `ext_fable.parquet`, `ext_astra.parquet`) that make that
possible. `--fresh` takes about 80 minutes plus about 4 minutes for the external forecasts, because it refits six learners
at 21 origins. LightGBM learners are pinned to 6 threads; a `--fresh` run on a machine with fewer cores can differ from the
shipped submission by a fraction of a percent. The external-cache fingerprint hashes the raw CSVs and the vendored code
newline-insensitively, so a Windows and a Linux checkout both reuse the caches.

## 7. The forecast (recipe v4) and why

**Final forecast = equal-weight average (0.25 each) of four forecasts:**

1. Our corrected LightGBM forecast (called v3): six global LightGBM learners trained on every series, direct for
   horizons 1-19, averaged, then a nested correction whose strengths are fitted only on the ensemble's errors at earlier
   origins. The correction moves each family along its leading-indicator path, moves EV-only SKUs with the EV adoption
   index (ICE-only against it) and pulls each series' 19-month level toward its long-run seasonally adjusted level.
   Features: lags, same-month history, each series' ordering pattern and holiday zeros, events, lifecycle, pooled growth of
   related series, macro changes; three learners also see long-window levels and the macro and EV paths and train on origins
   shifted by one month.
2. Fable `Structural`: structural order-cycle model.
3. Astra `DynamicFactors`: latent SKU-month factors.
4. Astra `Lab_Mixed`: cadence model (probability of an order times a median order size).

Fable and Astra are two independent solutions supplied to the team. Their code is vendored unchanged in `external/` and
run per origin on data known at that origin (`celeris/models/external.py`, `external/README.md`). The recipe is defined once
in `celeris/models/recipe.py` and `celeris/models/stack.py`.

**Rules applied on top**
- Planned launches (PTC-029, PMP-020, THM-012): predecessor's regional level x a launch ramp learned from six past
  `Replaces_SKU` transitions. Predecessors run down, then are 0 after EOL (PTC-005, PMP-003, THM-001 have post-EOL test rows).
- Lost accounts: 0. Orion Driveline North America retooling (EV-062, Jul-Aug 2027): scaled by x0.17, the effect of the Nexon
  strike (EV-038) on our own backtest forecasts, applied to the corrected LightGBM member only.
- Integer submission: WAPE is minimised by the median, so forecasts below 2.5 units a month become 0 and the rest is rounded
  half up (`celeris/models/lastmile.py`). Event, launch and rule rows are rounded without the threshold.
- Ranges: P10 and P90 from residual quantiles of (actual+1)/(forecast+1) on the stack's backtest, by intermittency class,
  horizon bucket and forecast size; aggregates have their own tighter calibrated bands.
- Hierarchy: bottom-up from the integer SKU-region forecasts, so family, region, channel, customer and total add up exactly.

**Version history (5-fold WAPE)**: seasonal naive 36.7% -> single global LightGBM 27.3% -> + level and macro features 26.8%
-> v2 26.8% -> v3 nested correction 26.3% -> v4 stack 25.3%.

**Decisions and their reasons**
- Equal weights, no fitted weights: weights fitted on earlier origins scored a worse row WAPE out of sample in every fold.
- Stack independent model families: the four forecasts differ by 8.8-12.7% of units at row level while their errors share
  the order noise; diversity, not more tuning of one family, is what helped. Every further component tried added under 0.05
  points.
- The noise floor: month-to-month order noise (log sd about 0.31) plus a slower level drift (sd about 0.14). A simulation of
  that structure puts the best single model family at about 25.5% to 27% WAPE; an oracle that knew each series' 19-month
  total scores about 24%. The stack reaches 25.3%, so little is left to gain (`docs/METHODOLOGY.md`, "How close is this to
  the limit?", `research/round3/`).
- Forecast unconstrained demand (rule 7): stockouts are corrected to requested units, back-order catch-up is removed so demand
  is not counted twice, pre-buy, one-off bulk orders and the strike stay in history but out of the training target.
- No look-ahead anywhere: features, corrections, fitted coefficients and the external forecasts use only data known at each
  origin. `tests/test_leakage.py` and `tests/test_stack_external.py` perturb every later actual and check that nothing moves.
- What did not help (`research/README.md`): L1 or log targets, two-part models, recency weighting, LightGBM stackers,
  fixed effects by region or customer, extra rounding rules, other level windows, series-specific trends.

## 8. The dashboard

React 18, TypeScript (strict), Vite 5, d3 modules (no chart library), zustand, lucide icons, IBM Plex fonts. Custom SVG
charts and a canvas series map. It replaced an earlier Streamlit app at the owner's request for a much more interactive,
less generic interface.

- Data flow: `celeris/webdata.py` exports `outputs/web/data.json` (tables) and `arrays.bin` (float32 arrays: history,
  forecast P10/P50/P90, backtest) from the pipeline outputs. The browser computes filters, totals and accuracy client-side
  (`web/src/data.ts`). `celeris/web.py` serves `web/dist/` and `/data`, binds to 127.0.0.1:8765, rebuilds the pack when an
  input is newer, and writes a single-file offline build (`--offline FILE`, about 11.6 MB, works from `file://`).
- Views: Executive overview, Data health, Demand explorer, Anomaly monitor, Stockouts and lost sales, Macro drivers,
  Forecast and accuracy, What-if, Procurement plan (P90), Lifecycle, Planner exceptions, Data download.
- Interaction: cascading filter popovers with counts, Ctrl+K search over views, filters, SKUs and actions, URL-hash state
  (shareable links), brush-zoom with a navigator strip, synced crosshair and arrow keys, a canvas map of all series
  (click to filter, Shift-drag to select), live what-if, a lag scrubber, an exception drawer with reviewed marks, CSV
  downloads, a 15-step guided tour (`g`), dark and light themes (`t`), keys `1`-`9`, `[` `]`, `/`, `?`.
- Design: graphite surfaces, one orange accent, seven family hues, weights 400/500 only, text sizes 11 to 28 px, the
  forecast zone hatched, one entrance animation, reduced motion respected, WCAG AA contrast checked in both themes.
- Source map: see `web/README.md`. The compiled app in `web/dist/` is committed, so Node is not needed to run it. After
  editing `web/src`, run `cd web && npm install && npm run build` and commit `web/dist/`.
- Tests: `tests/test_web.py` checks that the data pack reconciles with the pipeline files, that the offline build is
  self-contained, and (when Chrome or Edge and Playwright exist) that all 12 views render under 3 filter states with no
  console errors.
- Guide: `docs/DASHBOARD.md`. Screenshots: `docs/screenshots/` (12 PNGs, 1440 x 900, dark).
- Video: `docs/demo/Celeris_Demo.mp4` is a film about the project (5 min 24 s) with animated charts, live dashboard clips
  and word-by-word captions. The repository holds a 720p copy of about 29 MB: GitHub refuses files over 100 MB in a
  repository and a `git push` over this network fails above about 30 MB. The 1080p original (246 MB) is attached to the
  GitHub release `demo-film` (release uploads work here: 246 MB in 2 minutes), and is `Celeris_Film_web.mp4` in the
  workspace root and `PRESENTATION/Celeris_Demo.mp4`. `docs/demo/VIDEO_SCRIPT.md` is a separate script and click path
  for recording the guided tour live.

## 9. Repository and workspace map

```
run_pipeline.py            one-command runner
PROJECT_CONTEXT.md         this file
celeris/                   config, data, cleaning, demand, drivers, panel, backtest, forecast, webdata, web,
                           models/ (baselines, features*, ensemble*, gbm, correction, postprocess, lastmile, launch,
                           macro_adjust, structural, stack, external, recipe)
external/                  vendored Fable and Astra model code (do not edit)
web/                       dashboard source (src/), compiled app (dist/), package files
tests/                     cleaning, drivers, forecast, leakage, stack_external, web (100 tests)
docs/                      METHODOLOGY, DRIVERS, DATA_FINDINGS, OUTPUT_CONTRACT, JUDGE_GUIDE, DASHBOARD,
                           PRESENTATION_SUMMARY, demo/ (film, tour script), presentation/ (pitch deck,
                           pptx and pdf), screenshots/
research/                  archived experiments, rounds 1-4 (production imports nothing from it)
data/raw/                  the seven CSVs as supplied
outputs/                   every intermediate and final file, plus the caches
```

Outside the repository, in the workspace folder that contains `celeris_control_tower/` (local only, not on GitHub):

| Folder or file | What it is |
|---|---|
| `Problem_Statement_Extended (4)....pdf` | The original brief |
| `student_data (6).../student_data/` | The raw CSVs as downloaded (same as `data/raw/`) |
| `SUBMISSION/` | `Celeris_Source_Code.zip` (code and docs only: no data, outputs, film, deck or screenshots; what the portal's Source Code field takes, limit 50 MB), `celeris_control_tower.zip` (full package with outputs, about 183 MB) and `submission.csv` |
| `PRESENTATION/` | Local packaging folder: copies of the pitch deck (pptx, pdf), the film (1080p original) and the tour script, plus the offline dashboard, `DEMO_SCRIPT.md` (talk track and answers to likely questions), `QA/`, `STATUS.txt`, and `previous/` (the earlier screen-recording demo and its subtitles) |
| `copilot_lab/` | Independent QA and the deck generator: validators for the submission and the cleaning, `build_deck.py`, `refresh_presentation.ps1`. `static_dashboard/` there is obsolete. |
| `astra/`, `fable/`, `_ext/` | The two independent solutions as received (kits, reports, submissions, work folders) |
| `new method/`, `_ref_new_method/` | Reference kit of an alternative solution kept for comparison; not used by the pipeline |
| `demo_video_tools/` | Scripts and audio that regenerate the earlier screen-recording demo (a synthetic voice reading the guided tour); not the film |
| `_verify_package/` | An old extraction used for verification; stale |

## 10. Verification state (2026-11-21)

- Fresh clone, LF checkout: `python -m pytest tests -q` gives 100 passed. Fresh clone, default checkout: `python
  run_pipeline.py` exits 0 and regenerates a byte-identical `submission.csv`.
- `SUBMISSION/celeris_control_tower.zip` was extracted and run with `python run_pipeline.py`; the submission matched.
- 12 dashboard views render under 3 filter states with no console errors; the offline build works from `file://`; the
  interaction suite (palette, filters, brush, map, what-if, drawer, downloads, tour) passed.
- A scan of the committed files found no organisation names, user ids, absolute user paths or personal emails.

## 11. Git and GitHub

- Remote: `origin` = `https://github.com/vishwateja2345/MKS-AIML-Hackathon.git` (private; the repository was created
  under another account and then transferred, so the old address still redirects). Branch `main` is a chain of commits,
  one per group of files (code and documents, the web control tower, raw data, outputs in parts, the demo film), all
  authored with a GitHub no-reply address. The code and data are identical to the tree verified in a fresh clone
  (section 10); only documents, the pitch deck and the demo film were added or replaced afterwards.
- Why not one commit: the network here resets a `git push` that runs longer than about 30 to 40 seconds ("curl 55,
  Connection was reset"), so one push of about 200 MB fails. The history was therefore built as commits of about 20 MB,
  pushed one by one. Push future large changes the same way (20 to 30 MB per commit); small changes push normally.
  Uploads of release assets are not affected (246 MB took 2 minutes), so put big binaries on a release, not in git.
- The earlier history was dropped on purpose because it carried a work email address. It is kept only as a local
  branch, `backup-history-private`, on the author's machine. Never push it.
- `.gitattributes` has `* text=auto` and marks binary types, so files are stored with LF and the repo works on Linux.
- Ignored: `outputs/web/`, `web/node_modules/`, `scratch/`, `research/backtest_preds/`, caches. Tracked on purpose: `outputs/`
  (including the caches), `web/dist/`, `data/raw/`.
- Size: about 350 MB of files. The largest is `outputs/clean/history_clean.csv` (57 MB), which GitHub warns about but allows.

## 12. How the project got here

1. Stages 1-4 (cleaning, anomalies and unconstrained demand, drivers, forecasting) and the tests were built first, with
   research rounds 1-4 run in parallel by several AI coding agents (`research/`).
2. Recipe v2 -> v3 (nested correction) -> v4 (stack with the two independent solutions after the owner supplied their
   outputs). The stack beat v3 in every fold; weights were kept equal.
3. Dashboards: a Streamlit app in the repository and, in parallel, a static offline page in `copilot_lab/`; both were
   replaced by the React control tower described above.
4. Documents, judge guide, deck, QA notes, the SUBMISSION package, the demo film (it replaced an earlier screen-recording
   video), and the GitHub clean-up.

## 13. Working rules for an agent

- Do not edit anything under `outputs/` by hand. Change code, then run `python run_pipeline.py` (or `--from <stage>`).
- Do not edit `external/`. Its caches are fingerprinted against the raw CSVs and that code.
- After any model, panel or feature change, run `tests/test_leakage.py` and `tests/test_stack_external.py`, then the full suite.
- If the forecast changes, the following carry the numbers and must be updated: `README.md`, `docs/METHODOLOGY.md`,
  `docs/PRESENTATION_SUMMARY.md`, `docs/JUDGE_GUIDE.md`, the deck (rebuild with `copilot_lab/build_deck.py`, then copy
  the pptx and pdf to `docs/presentation/` and `PRESENTATION/`), the video narration
  (`demo_video_tools/script_data.py`) and `SUBMISSION/` (rebuild the zip with the author's local, git-ignored
  `scratch/make_package.py`: it zips the project without `.git`, `scratch/`, `node_modules/`, `outputs/web/`,
  `outputs/external/` and the research prediction archives; `scratch/make_source_zip.py` builds the code-only
  `Celeris_Source_Code.zip` from the tracked files: code and docs, no data, outputs, film, deck or screenshots). The
  dashboard captions and
  figures are read from the data pack and update themselves.
- After editing `web/src`, rebuild `web/dist/` and run `tests/test_web.py`. Keep `web/package-lock.json` pointing at
  `registry.npmjs.org`.
- Keep the one-command promise: `python run_pipeline.py` must still finish with all tests green.
- Do not commit `outputs/web/`, `web/node_modules/`, `scratch/` or large archives. Do not put names, emails or machine paths
  of the author into files.
- Windows notes: run `python -m celeris.web` and `python -m pytest tests -q` from the repository root (not with `python -P`).
  Run jobs longer than a minute detached and read their log files.

## 14. Limits, risks and open items

- The hidden test metric is not named; WAPE is assumed. The stack under-forecasts by 4.5% on the backtest. A subset or a
  scale-up improves aggregates or bias but costs SKU-level WAPE (`PRESENTATION/DEMO_SCRIPT.md` has the numbers); no uplift is
  applied.
- The EV adoption index flattens in the forecast window, so EV-only SKUs are the first thing to review each month.
- The macro lead is stable for only 3 of 7 families, so the correction applies about half of each measured effect.
- About 1,100 dips have no event and are not in the stockout file. They may be unrecorded stockouts; they are kept as demand
  and listed for review.
- The five backtest folds overlap by 13 months, so they are not independent tests of the stack.
- Interval coverage is calibrated at row level; series with structural changes can fall outside their band more often.
- The procurement view values P90 units at selling price because standard cost is not in the data.
- Not yet decided by the owner: a licence for the repository; whether `data/raw/` and the vendored Fable and Astra code may
  be redistributed publicly.
- Not done: a hosted deployment of the dashboard (it runs locally and as a single offline file).

## 15. Environment

Python 3.10 or newer (tested on 3.12). `requirements.txt`: pandas, numpy 2, scipy, scikit-learn, threadpoolctl, lightgbm,
statsmodels, pyarrow, pytest; Playwright is optional and enables the browser test. Node 18 or newer is needed only to
rebuild `web/dist/`. Ports: the dashboard uses 127.0.0.1:8765.

## 16. Glossary

- **WAPE**: sum |actual - forecast| / sum actual. **Bias**: sum (forecast - actual) / sum actual.
- **P10 / P50 / P90**: forecast quantiles. P50 is the submission; P90 drives the procurement plan.
- **Unconstrained demand**: what customers asked for, as opposed to what was shipped.
- **Origin**: the last month of data a backtest forecast may use. **Rolling-origin**: several origins, each scored forward.
- **SKU-region series**: one product in one region; the unit of forecasting (3,068 in the test window).
- **EOL**: end of life. **Replaces_SKU**: the predecessor of a new SKU. **ICE / EV / Universal**: powertrain application.
- **ISM PMI**: purchasing managers index; above 50 means expansion.
- **Intermittent demand**: many zero months; classed smooth, erratic, intermittent or lumpy (Syntetos-Boylan).
- **Stack**: the equal-weight average of the four forecasts. **Fable**, **Astra**: the two independent solutions.

## 17. Reading order

`README.md` -> `docs/JUDGE_GUIDE.md` -> `docs/METHODOLOGY.md` -> `docs/DATA_FINDINGS.md` -> `docs/DRIVERS.md` ->
`docs/OUTPUT_CONTRACT.md` -> `docs/DASHBOARD.md` -> `web/README.md` -> `research/README.md` -> `external/README.md`.
