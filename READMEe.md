# Karachi AQI 3-Day Hourly Forecasting System

AI-based system that predicts Karachi, Pakistan's **US AQI 72 hours ahead, hour by hour** (Day 1 / Day 2 / Day 3, 24 hourly predictions each), built on free [Open-Meteo](https://open-meteo.com) weather and air-quality data, with **Feast** as the feature store powering both training and the live dashboard.

## Overview

This is an internship-level, end-to-end machine learning project covering:

- Robust, chunked, cached data collection from Open-Meteo (historical weather + air quality)
- Leakage-safe feature engineering (lags, rolling stats, time/cyclical features, weather-interaction features) — defined once in `feature_engineering.py` and reused by both training and serving
- **A real Feast Feature Store**: processed features are written to Feast's offline store, registered via `feast apply`, materialized via `feast materialize`, and retrieved via Feast's historical (training) and online (serving) APIs — not read directly from a DataFrame
- Chronological (never random) train/validation/test splitting, with justification
- Multiple model families: naive/seasonal persistence baselines, Ridge Regression, Random Forest, Extra Trees, Gradient Boosting / HistGradientBoosting, LightGBM, XGBoost, CatBoost, and an LSTM
- Optuna-based hyperparameter optimization (with a `FAST_MODE` switch for laptop-friendly runtimes)
- A validation-optimized weighted ensemble that only keeps models that actually help
- Full evaluation (MAE / RMSE / R² / MedAE / MAPE), error analysis by hour/AQI-range/day-night, and feature importance (incl. SHAP)
- **Recursive 72-hour forecasting**, validated with an **offline walk-forward backtest** that measures how accuracy degrades from Day 1 → Day 3
- An interactive **Streamlit dashboard** that retrieves its current feature vector from Feast's online store, not from a CSV

## Feature Store Architecture

```
Open-Meteo APIs
       │
       ▼
Raw Data → Data Cleaning → Feature Engineering (feature_engineering.py)
       │
       ▼
Processed Feature DataFrame
       │
       ▼
   Feast Feature Store  (feature_store/ + feast_utils.py)
   offline: Parquet  ·  online: SQLite  ·  provider: local (no cloud, no Docker)
       │
   ┌───┴────────────────────────────┐
   ▼                                ▼
Historical Retrieval           Online Retrieval
(point-in-time correct,        (latest materialized
 targets joined separately)     feature vector)
   │                                │
   ▼                                ▼
Model Training                 Dashboard (Streamlit)
   │                                │
   ▼                                ▼
Trained Model  ──────loaded by────► Forecast
```

**Why Feast:** it enforces point-in-time-correct feature retrieval structurally (not by convention), so a future value can never leak into a training example; it gives training and serving a single shared feature definition (`FeatureView`/`FeatureService`) instead of two hand-maintained copies of feature logic; and it separates "data available to the model" (features) from "what the model predicts" (targets) at the API level.

**Leakage prevention with Feast:** target columns (`AQI_t+1` ... `AQI_t+72`) are never written to Feast's offline source and never appear in the `FeatureView` schema — they physically cannot be requested as a feature. They're supplied on the `entity_df` passed into `get_historical_features()`, Feast's own recommended pattern for labels, and Feast performs the point-in-time join of *features* onto that `entity_df`.

**Local, no-cloud setup:** offline store = **DuckDB** reading a Parquet file (`feature_store/data/karachi_features.parquet`), online store = SQLite (`feature_store/data/online_store.db`), registry = a local file (`feature_store/data/registry.db`), provider = `local`. No Docker, Kubernetes, AWS, GCP, Azure, Hopsworks, or Vertex AI.

> **Why DuckDB and not Feast's default "file" offline store:** Feast's plain `file` offline store performs its point-in-time join as a pandas `merge` on the entity join key *first*, then filters by `event_timestamp` *second*. This project's entity is a single constant value (`location_id="karachi"` — one location, every row), so that merge matches every row of `entity_df` against every row of the offline source before the timestamp filter ever runs: an O(n·m) cross product. On the full multi-year hourly dataset that reliably **runs out of memory** (confirmed: it OOMs above roughly 7,000 rows on a typical machine, and a full ~4-year dataset triggers exactly this in practice — `MemoryError: Unable to allocate 8.80 GiB...`). Feast's **DuckDB** offline store compiles the same point-in-time join into a single SQL query that DuckDB executes without ever materializing that cross product. Same local/no-cloud setup, same Parquet file underneath — just a join engine that doesn't blow up at this project's scale. This is configured in `feature_store/feature_store.yaml` (`offline_store: type: duckdb`) and requires `duckdb`, `ibis-framework[duckdb]`, and `pyarrow_hotfix` (all in `requirements.txt`).
>
> One more DuckDB-specific detail worth knowing: its offline store resolves a `FileSource`'s `path` relative to the *calling process's* working directory, not relative to `feature_store/` the way the plain `file` store does — so `feast_utils.generate_feature_views_file()` writes an **absolute** path into the generated `feature_store/feature_views.py` rather than a relative one, to avoid that ambiguity regardless of whether Feast is invoked from the notebook, the dashboard, or the `feast` CLI directly.

### Requirement traceability

| Internship Requirement | Implementation | File / Function |
|---|---|---|
| Store processed features in a Feature Store | `write_offline_source()` writes the processed DataFrame to Feast's Parquet offline source; `generate_feature_views_file()` + `apply_feast_definitions()` register the real schema via `feast apply` | `feast_utils.py`, `feature_store/feature_views.py` (generated), notebook "Register Feature Definitions" section |
| Fetch historical features and targets from the Feature Store before/during training | `load_training_features_from_feast()` builds an entity_df of (entity key, event_timestamp, targets) and retrieves point-in-time-correct features via `get_historical_features()` | `feast_utils.load_training_features_from_feast()`, called in the notebook's "Retrieve Historical Features" section; its output (`training_df`) is what the chronological train/val/test split consumes |
| Load models and features from the Feature Store while showing results on the dashboard | Dashboard loads the saved model from `models/`, retrieves the current feature vector via Feast's online store, and shows a dedicated "Feature Store" status + retrieved-features panel | `feast_utils.get_online_features_for_prediction()`, `dashboard/app.py` |

### Install Feast

Included in `requirements.txt`:
```bash
pip install "feast>=0.65,<0.66"
```
(The notebook's Section 3 "Install Dependencies" cell also installs it automatically if missing.)

### Initialize / apply Feast

The repo definitions already exist in `feature_store/` (`entities.py` is static; `feature_views.py` and `feature_service.py` are regenerated from the real, current feature list every notebook run). Registering them:
```bash
cd feature_store
feast apply
```
This is also done from Python via `feast_utils.apply_feast_definitions()`, called in the notebook's "Register Feature Definitions" section.

### Materialize features

```bash
cd feature_store
feast materialize <start-iso-datetime> <end-iso-datetime>
# or, for incremental updates after new data arrives:
feast materialize-incremental <end-iso-datetime>
```
Also available as `feast_utils.materialize_feast_features(start, end)` / `feast_utils.materialize_incremental(end)`.

### Retrieve historical features (training)

The notebook calls `fu.load_training_features_from_feast(model_df, target_horizons=TARGET_HORIZONS)`, which returns a training-ready DataFrame joined point-in-time-correctly by Feast. This is what feeds the chronological train/val/test split — training never reads `model_df`'s feature columns directly.

### Retrieve online features (dashboard)

`dashboard/app.py` calls `fu.get_online_features_for_prediction(feature_cols)`, which pulls the latest materialized feature vector from Feast's SQLite online store via the `karachi_aqi_service` Feature Service, and reindexes it to the exact column order the model was trained on (recorded in `models/feature_columns.json` / `models/model_metadata.json`).

### Run the dashboard

```bash
streamlit run dashboard/app.py
```
On each load, the dashboard: fetches fresh Open-Meteo data → engineers features via the same `feature_engineering.py` used in training → pushes the latest row into Feast's offline source and runs `materialize-incremental` → retrieves the resulting online feature vector from Feast → loads the saved model → produces the 72-hour forecast. Requires `feature_store/` to already be applied and `models/` to contain a trained model (i.e., run the notebook at least once first).

### Local-development limitations

- Feast's SQLite online store is a single-writer local file — fine for one dashboard instance on a laptop, not a concurrent multi-user production setup.
- The offline store re-reads the entire Parquet file for each historical retrieval; this is adequate for the ~3-4 years of hourly data here but would need a different offline store (e.g. BigQuery/Snowflake) at much larger scale.
- `materialize_incremental` is called once per dashboard page load (roughly every 30 minutes, gated by Streamlit's cache TTL) rather than on a background schedule — acceptable for a demo/internship deployment, not a production ingestion pipeline.

## CI/CD Pipeline (GitHub Actions)

Three automated workflows, all reusing the exact same code paths described above -
nothing in `.github/workflows/` or `scripts/` reimplements data collection, feature
engineering, or Feast logic. See `scripts/feature_pipeline.py`, `scripts/train_pipeline.py`,
and `scripts/verify_setup.py` for the full reasoning in their module docstrings.

```
Hourly:  Open-Meteo -> data_pipeline.py -> feature_engineering.py -> feast_utils.py -> Feast offline -> materialize -> Feast online
Daily:   Feast historical retrieval -> chronological split -> train all model families -> evaluate -> select -> save model
         (this is literally notebooks/Karachi_AQI_Forecasting.ipynb, executed non-interactively via papermill)
Every push/PR: import + syntax + notebook-validity checks, plus a REAL Feast apply -> materialize ->
         online-retrieval smoke test against a throwaway scratch repo + synthetic data
         (never touches the real feature_store/ or models/, needs no network access)
```

### CI validation (every push/PR)

`.github/workflows/ci_validation.yml` runs `scripts/verify_setup.py` on every push and
pull request. This is a genuine smoke test, not a placeholder step: it builds a small
synthetic dataset with the real feature schema, then actually calls
`write_offline_source` -> `generate_feature_views_file` -> `generate_feature_service_file`
-> `apply_feast_definitions` -> `materialize_feast_features` -> `get_online_features_for_prediction`
-> `verify_feast_setup`, all against a temporary scratch Feast repo (never the real
`feature_store/`), proving the Entity/FeatureView/FeatureService definitions are valid
and the whole apply-materialize-retrieve cycle actually works - "verify that Feast
entities, feature views and feature services are valid" from a fresh checkout with no
prior setup. It also validates every project `.py` file's syntax and the training
notebook's structure (`nbformat.validate` + per-cell `ast.parse`).

### Why the pipelines commit their results back to git

This project's Feast setup is **local**: offline store = Parquet, online store =
SQLite, both under `feature_store/data/`. Those are files on disk, not a hosted
database - and a GitHub Actions runner is a fresh, temporary VM for every single run.
**It cannot reach into your personal computer and update files there.** There is no
way around this without either standing up a hosted Feast backend (a cloud database)
or running a permanent agent on your own machine - and the internship requirements
explicitly say not to introduce cloud infrastructure just for this.

The safest, most honest solution that stays within a local Feast architecture: both
scheduled workflows run against the copy of `feature_store/data/` and `models/` checked into
**this git repository**, then commit their updated output (refreshed Feast Parquet/
SQLite files, and for the daily job, the retrained model) back to the repository using
[`stefanzweifel/git-auto-commit-action`](https://github.com/stefanzweifel/git-auto-commit-action).
Git becomes the sync mechanism - the same way it already syncs your code changes.
(`ci_validation.yml` is different - it never commits anything, since it only proves the
code and Feast definitions are valid, using disposable scratch state.)

**What this means in practice:**
- The hourly/daily refresh genuinely runs automatically on GitHub's side, on schedule, with no manual intervention.

- Your **local** Feast online store and `models/` directory only pick up that refresh when you `git pull` on your machine. The dashboard you run locally (`streamlit run dashboard/app.py`) reads local files - it will keep showing whatever was last pulled until you pull again.
- If you want your local dashboard to feel "live" without manually pulling, the simplest addition (not implemented here, since it's outside "add CI/CD only") would be a small scheduled `git pull` on your own machine (Windows Task Scheduler / cron), or eventually migrating Feast to a hosted offline/online store if this ever needs to run as a real multi-user service.

Both `.github/workflows/*.yml` files also upload their raw output (run-log JSON, and
for training, the fully executed notebook with every cell's output) as **GitHub
Actions artifacts** - a secondary, GitHub-native way to inspect a specific run without
touching the repository's git history, per the requirement to use "artifacts or
another appropriate GitHub-native mechanism."

### Feature pipeline (hourly)

`.github/workflows/feature_pipeline.yml` runs `scripts/feature_pipeline.py` every hour
(`cron: "0 * * * *"`, UTC - see the file's inline comments for the Karachi/UTC+5
conversion) and on manual `workflow_dispatch`. It calls, in order: `data_pipeline.
fetch_recent_weather_and_air_quality()` (existing data collection) ->
`data_pipeline.merge_datasets()` (existing merge) -> `feature_engineering.
create_features()` (existing feature engineering) -> `feast_utils.
ingest_latest_observation()` (existing Feast integration - the same function
`dashboard/app.py` calls, so there is exactly one implementation of "push a fresh
observation into Feast," not two). The registered feature schema is read directly from
Feast's applied `FeatureView` (`feast_utils.get_registered_feature_columns()`), not
from `models/feature_columns.json` - so this pipeline works even before any model has
been trained in a given checkout.

### Training pipeline (daily)

`.github/workflows/training_pipeline.yml` runs `scripts/train_pipeline.py` once a day
(`cron: "0 2 * * *"`, UTC - 07:00 PKT) and on manual `workflow_dispatch`. It executes
`notebooks/Karachi_AQI_Forecasting.ipynb` end-to-end via
[papermill](https://papermill.readthedocs.io/) - the exact same notebook a human runs
in Jupyter, with the exact same `FEATURE_COLS`, chronological split, model families,
Optuna tuning, ensembling, evaluation, and model-selection logic already in the
notebook. Nothing about model architecture, feature engineering, target construction,
evaluation methodology, or model-selection strategy changes for CI - it's the same
notebook cells, just triggered non-interactively. Afterward, the script verifies the
expected artifacts (`models/model_config.json`, `model_metadata.json`,
`feature_columns.json`, `scaler.pkl`, plus `best_model.pkl` or
`ensemble_weights.json` depending on what won on validation) actually exist before
reporting success.

### Test both pipelines locally

```bash
# Feature pipeline (fast - a few seconds to a couple minutes)
python scripts/feature_pipeline.py

# Training pipeline (slow - runs the full notebook; FAST_MODE keeps it bounded but
# this can still take a while depending on your machine and date range)
python scripts/train_pipeline.py
```

Both print a clear summary and exit non-zero on failure, so they work as plain CLI
commands outside of GitHub Actions too - useful for testing before pushing.

### Push to GitHub

```bash
git add .github scripts data_pipeline.py feast_utils.py feature_engineering.py \
        notebooks dashboard requirements.txt README.md
git commit -m "Add GitHub Actions CI/CD for the feature and training pipelines"
git push origin main   # or your default branch name
```

The workflows activate automatically once `.github/workflows/*.yml` exists on the
default branch - no additional GitHub configuration is required for the schedules to
start firing. (`workflow_dispatch` runs are available on any branch that has the
workflow file.)

### Manually trigger a workflow

GitHub UI: **Actions** tab -> select **Hourly Feature Pipeline** or **Daily Training
Pipeline** in the left sidebar -> **Run workflow** button -> choose the branch -> **Run
workflow**.

CLI (with [GitHub CLI](https://cli.github.com/) installed and authenticated):
```bash
gh workflow run feature_pipeline.yml
gh workflow run training_pipeline.yml
```

### Verify the hourly feature pipeline ran

- **Actions tab**: each run shows green/red status, full logs, and a downloadable
  `feature-pipeline-run-log-<run_id>` artifact.
- **After a `git pull`**: check `feature_store/data/last_feature_pipeline_run.json` -
  it records `status`, the ingested feature's timestamp, and the run's UTC time.
- **In the dashboard**: the "Feature Store" panel shows "Latest Feature Timestamp" -
  after pulling a fresh commit, this should reflect the most recent hourly run.

### Verify the daily training pipeline ran

- **Actions tab**: green/red status, logs, a downloadable executed notebook
  (`executed-training-notebook-<run_id>`, with every cell's real output/plots), and a
  `training-pipeline-run-log-<run_id>` artifact.
- **After a `git pull`**: check `outputs/metrics/last_train_pipeline_run.json` for the
  run status and selected model name/version, and `models/model_metadata.json` for the
  full training metadata (`training_timestamp`, `model_version`, feature schema).
- **Git history**: look for the daily `chore(training-pipeline): ...` commit.

### Limitations caused by the local Feast setup

- The hourly/daily refresh is real and automatic on GitHub's side; it only reaches
  your **local** machine's Feast store and dashboard after a `git pull` (see "Why the
  pipelines commit their results back to git" above) - it is not a live push to your
  computer.
- Every hourly run appends one row to `feature_store/data/karachi_features.parquet`
  and re-writes the file (Parquet isn't natively appendable), so each hourly commit
  changes a ~tens-of-MB binary file. Git's packfile delta compression (`git gc`, which
  GitHub runs server-side automatically) keeps this from growing linearly forever, but
  a very long-running deployment (many months of hourly commits) would eventually
  benefit from moving the offline store off of plain git-tracked Parquet - e.g. Feast's
  hosted offline stores (BigQuery/Snowflake) - if this ever grows past an internship
  project's scope. Not necessary at the current scale.
- `stefanzweifel/git-auto-commit-action` pushes directly to the branch the workflow ran
  on. If you also make manual commits to that branch around the same time a scheduled
  run fires, you may occasionally need to `git pull` before pushing your own changes
  (a normal git conflict-avoidance step, not a CI/CD bug).
- The daily training pipeline's runtime depends on `FAST_MODE` and the historical date
  range; a very large date range with `FAST_MODE = False` could approach GitHub's
  360-minute job limit. Keep `FAST_MODE = True` for CI unless you've verified a full
  run's timing locally first.

## Project structure

```
karachi-aqi-forecasting/
├── .github/
│   └── workflows/
│       ├── feature_pipeline.yml          <- hourly GitHub Actions workflow
│       └── training_pipeline.yml         <- daily GitHub Actions workflow
├── scripts/
│   ├── feature_pipeline.py               <- hourly pipeline entry point (CI + local)
│   └── train_pipeline.py                 <- daily pipeline entry point (CI + local)
├── notebooks/
│   └── Karachi_AQI_Forecasting.ipynb   <- main deliverable, run this
├── data_pipeline.py                      <- shared data-collection/cleaning logic (training + serving + CI)
├── feature_engineering.py               <- shared feature-engineering logic (training + serving + CI)
├── feast_utils.py                       <- all Feast integration logic (training + serving + CI)
├── feature_store/
│   ├── feature_store.yaml               <- Feast config: local provider, DuckDB offline store, sqlite online store
│   ├── entities.py                      <- the `location_id` entity
│   ├── feature_views.py                 <- generated from the real feature list at notebook runtime
│   ├── feature_service.py               <- generated at notebook runtime
│   └── data/                            <- karachi_features.parquet (offline), online_store.db, registry.db
├── data/
│   ├── raw/                              <- cached Open-Meteo downloads
│   └── processed/                        <- cleaned + feature-engineered data
├── models/                               <- saved model(s), scaler, feature list, model_metadata.json
├── outputs/
│   ├── figures/                          <- all saved charts (PNG + one interactive HTML)
│   ├── predictions/                      <- forecast CSVs, backtest results
│   └── metrics/                          <- model comparison table, data quality report, final metrics
├── dashboard/
│   └── app.py                            <- Streamlit dashboard (Feast online retrieval)
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone <this-repo>   # or just unzip the project folder
cd karachi-aqi-forecasting
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The notebook's first code cell (Section 3, "Install Dependencies") also self-checks and installs anything missing (including Feast), and reports which optional libraries are available — the project degrades gracefully if any of them can't install in your environment. On environments with a PEP 668 "externally managed" system Python, it automatically retries with `--break-system-packages`.

## Running in Jupyter

```bash
jupyter lab notebooks/Karachi_AQI_Forecasting.ipynb
```

Then **Run All**. The notebook is fully sequential — every cell only depends on cells above it, uses relative paths (no `__file__`, no Colab/VS Code assumptions), and caches downloaded data to `data/raw/` so re-running doesn't re-download everything (set `FORCE_DOWNLOAD = True` in the config cell for a fresh pull). It now also writes to and reads from `feature_store/` as part of that same sequential run — nothing about "Run All" changes from the Feast integration.

First run on the default ~4-year window will take a while (data download + feature engineering + Feast registration/materialization + training all model families + hyperparameter search + LSTM + walk-forward backtest). Set `FAST_MODE = True` (default) for a laptop-friendly runtime.

### How to (re)train

Re-run the notebook top to bottom (`Kernel → Restart & Run All`). This regenerates `feature_store/feature_views.py`/`feature_service.py` from the current feature list, re-applies them, re-writes the offline Parquet source, re-materializes, and re-trains on Feast's historical retrieval output. To retrain on a different date range, edit `START_DATE`/`END_DATE` and set `FORCE_DOWNLOAD = True` for that run.

### How to generate a forecast without retraining

Once `models/` and `feature_store/` are populated (after one full notebook run), restart the kernel and run only: imports/config → the Feast Feature Store Setup/Register/Materialize cells (so the online store is fresh) → the model-loading cell → then:

```python
forecast = forecast_next_72_hours()
display(forecast)
```

### How to launch the dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`. Requires `feature_store/` to be applied and `models/` to contain a trained model (run the notebook at least once first), plus live internet access to Open-Meteo.

## Example output

```
timestamp           | predicted_aqi | aqi_category | forecast_day | forecast_hour
2026-08-15 00:00     | 82.4          | Moderate      | Day 1         | 00:00
2026-08-15 01:00     | 79.8          | Moderate      | Day 1         | 01:00
...
2026-08-16 00:00     | 91.2          | Moderate      | Day 2         | 00:00
...
2026-08-17 23:00     | 145.7         | Unhealthy for Sensitive Groups | Day 3 | 23:00
```

## Evaluation metrics

The notebook reports, per model: **MAE, RMSE, R², Median Absolute Error, MAPE (AQI>10 only), Explained Variance, Training Time**, sorted by validation MAE (`outputs/metrics/model_comparison.csv`). The final selected model's test-set metrics are in `outputs/metrics/final_model_test_metrics.json`. Recursive 72-hour performance by day (Day 1/2/3) from the walk-forward backtest is in `outputs/metrics/recursive_forecast_horizon_performance.csv`.

**These numbers are whatever the data and validation actually produced — they are not hand-picked or inflated.** Expect Day 3 accuracy to be measurably worse than Day 1; that degradation is expected for a 72-hour recursive forecast and is reported plainly rather than hidden.

## Troubleshooting

### `no such table: <project>_karachi_aqi_features` or `Feature view ... is in state 'MATERIALIZING' and cannot serve features`

The dashboard now runs `feast_utils.verify_feast_setup()` automatically before attempting any retrieval, and shows a clear in-app diagnostic + exact fix commands instead of crashing - if you're seeing this as a raw traceback rather than a dashboard message, make sure you're running the latest `dashboard/app.py`.

Both errors mean Feast's local registry/online-store state got left inconsistent -
almost always because `apply`/`materialize` ran once under a different Python/Feast
installation than the one now reading `feature_store/data/online_store.db` (very
common on Windows with multiple Python installs or conda environments where a
terminal's active environment doesn't match the one running Streamlit/Jupyter).

As of this version, `feast_utils.py` calls the Feast **Python SDK directly**
(`FeatureStore.apply()` / `.materialize()` / `.materialize_incremental()`) instead of
shelling out to the `feast` CLI as a subprocess, specifically to prevent this - it now
always runs in the same interpreter that imported `feast_utils`, so a fresh setup
shouldn't hit this. If you're recovering from a *previously* corrupted local state
(e.g. you saw this error before pulling the fix), the local registry/online-store
files still need a clean rebuild - there's no way to "repair" a stuck SQLite file in
place. Recovery:

```python
import feast_utils as fu
fu.reset_feast_online_state()        # deletes registry.db + online_store.db only -
                                      # your historical data in karachi_features.parquet
                                      # is untouched
fu.apply_feast_definitions()
fu.materialize_feast_features(start_date, end_date)   # or materialize_incremental()
```

Then restart the dashboard. If you have multiple copies of this project nested inside
each other (e.g. an extracted zip placed inside a folder with the same name, producing
a path like `.../karachi-aqi-forecasting/karachi-aqi-forecasting/...`), double check
you're consistently running the notebook and the dashboard from the **same** copy -
`feast_utils.PROJECT_ROOT` is computed from `feast_utils.py`'s own file location, so
print `fu.FEAST_REPO_PATH` from both places if in doubt; they must match exactly.

### `Entity location_id does not exist in project ...` or `Feature service karachi_aqi_service does not exist in project ...`

This means the registry (`feature_store/data/registry.db`) that this process just
opened does **not** currently contain your project's Entity/FeatureView/FeatureService
- even though it did a moment earlier in the same session (you may see the dashboard's
"Feature Store: Connected" panel succeed, then this error later in the same run). The
registry got reset or overwritten by something else *while your session was running*.
The most common causes, roughly in order of likelihood:

- **Multiple copies of this project on disk**, each with their own `feature_store/`,
  being run interchangeably (e.g. folders like `AQI Project version 4/` and
  `last version/` both containing a full project copy) - the dashboard in one folder
  reads a registry that a notebook in a *different* folder never touched.
- **A second process re-running `apply_feast_definitions()`** against the same
  `repo_path` while the dashboard is already running (e.g. you re-ran the notebook's
  "Register Feature Definitions" cell in a separate Jupyter session at the same time).
  `apply()` fully rewrites the registry - if the dashboard was mid-session, its next
  read reflects whatever the *other* process most recently applied.
- **A `git pull`** landing mid-session (if you've set up the CI/CD pipelines, which
  commit refreshed Feast state back to the repo) - this replaces local
  `feature_store/data/*.db` files with whatever GitHub Actions produced.
- A sync tool (OneDrive/Dropbox/etc.) silently restoring an older version of
  `feature_store/data/` while both are "syncing" the same folder.

**Fix:** as of this version, this specific error is caught and translated into a clear
`FeastConfigError` wherever it can occur (`get_latest_features_from_feast()`,
`get_online_features_for_prediction()`, `materialize_feast_features()`,
`materialize_incremental()`, and `verify_feast_setup()`) - you should see an actionable
dashboard message rather than a raw `FeatureServiceNotFoundException` traceback. The
recovery is the same as above:

```python
import feast_utils as fu
fu.apply_feast_definitions()
fu.materialize_feast_features(start_date, end_date)   # or materialize_incremental()
```

Then **make sure only one process/session (one project folder, one notebook kernel, one
dashboard) touches `feature_store/` at a time** going forward - this class of error is
fundamentally a symptom of two things writing to the same local Feast state
concurrently, which a single local SQLite/Parquet-based Feast deployment was never
designed to handle. If you're intentionally running the CI/CD pipelines, expect a
`git pull` to occasionally require restarting the dashboard afterward.

### `The online store table exists but has no data for this entity yet`

This is the normal, expected state right after `apply_feast_definitions()` if
`materialize_feast_features()` hasn't run yet - `apply()` creates the table, but only
`materialize()` fills it with data. As of this version, both the dashboard and the
hourly feature pipeline (`scripts/feature_pipeline.py`) detect exactly this state and
**self-heal it automatically**: `feast_utils.bootstrap_materialize_if_needed()` reads
the actual date range out of your offline Parquet source and materializes it, then
retries - no manual command needed in the common case. You'll see a one-time "Feast
online store was empty - automatically materialized..." message in the dashboard when
this happens, or a `bootstrap_materialize_if_needed` log line in the feature
pipeline's output.

This auto-heal is narrowly scoped on purpose: it only fires when the table exists and
apply()/the registry are otherwise healthy - it will never try to paper over a missing
table, a stuck `MATERIALIZING` state, or a registry mismatch, all of which still
surface as an actionable error (see the sections above) rather than being silently
"fixed" in a way that could mask a deeper problem.

If you ever want to trigger it manually (or with a specific date range instead of the
full offline history):
```python
import feast_utils as fu
fu.materialize_feast_features(start_date, end_date)   # or materialize_incremental()
```

### `ModuleNotFoundError: No module named 'feast'`

You're running Python from an environment that doesn't have this project's
`requirements.txt` installed. Confirm the terminal/IDE running `streamlit run
dashboard/app.py` (or the Jupyter kernel running the notebook) has the same
environment where you ran `pip install -r requirements.txt` - e.g. activate the
correct conda environment (`conda activate aqi_project`, or whatever you named it)
*before* launching Streamlit or Jupyter, in that same terminal session.

## Limitations

- Future pollutant features (PM2.5, PM10, etc.) are held at their last observed value during recursive forecasting, since no ground-truth future pollutant readings exist — this is a real source of long-horizon error.
- Open-Meteo's air-quality data for Karachi comes from the CAMS reanalysis/forecast model, not a dense local ground-sensor network, so the system inherits that data source's inherent accuracy limits.
- The walk-forward backtest uses true historical weather as a stand-in for "the forecast that would have been available" at each point in the past (historical weather-forecast snapshots aren't retrievable in hindsight), making the backtest slightly optimistic versus live deployment.
- Feast's local SQLite online store and file-based offline store are appropriate for this project's scale and a single-laptop deployment, not a production multi-user service (see "Local-development limitations" above).
- The CI/CD pipelines refresh Feast's state and the trained model automatically on GitHub's side, but your local machine only receives that refresh on `git pull` - see "CI/CD Pipeline" above for the full explanation of why (a GitHub-hosted runner cannot write to your personal computer's local Feast files directly).

## Future work

- Genuine per-hour direct multi-horizon models (72 separate models) or a sequence-to-sequence/Transformer architecture.
- Incorporate satellite AOD or additional ground-sensor pollutant sources.
- Log every live forecast against what actually happened to build a self-monitoring accuracy dashboard over time.
- Move Feast's offline/online stores to a hosted backend (e.g. BigQuery/Snowflake offline, Redis/DynamoDB online) if this ever needs to scale beyond a single-laptop internship deployment.

## AQI standard

All AQI values and categories in this project use the **US EPA AQI (0–500)** standard, matching Open-Meteo's `us_aqi` field. No other country's AQI standard is used anywhere in this project.
