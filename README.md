# DriftLedger

A small FastAPI and SQLite service that records and compares numeric feature distributions. It reports **input drift**, not changes in model accuracy, fairness, or business outcomes. It does not need labels and does not train or run a model.

## Start locally

Use Python 3.10 or newer. From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app:app
```

Open `http://127.0.0.1:8000/docs` for the API. The default database is `drift.db` in the working directory; set `DRIFT_DB` to use a different file. The API is intended for local use and does not have authentication.

## Try an end-to-end comparison

With the server running against a fresh database:

```sh
python -c 'import json; print(json.dumps({"edges":[100],"values":[80]*20}))' | \
  curl -fsS http://127.0.0.1:8000/features/latency/baseline \
    -H 'Content-Type: application/json' -d @-
python -c 'import json; print(json.dumps({"values":[140]*20}))' | \
  curl -fsS http://127.0.0.1:8000/features/latency/windows/shifted \
    -H 'Content-Type: application/json' -d @-
curl -fsS http://127.0.0.1:8000/features/latency/windows/shifted
```

Delete a feature, its baseline and all its windows with
`curl -X DELETE http://127.0.0.1:8000/features/latency` (204 on success, 404 if
the feature has no baseline). The baseline endpoint refuses to overwrite an
existing key, so this is how a feature gets rebaselined.

This synthetic example produces `baseline_counts: [20, 0]`, `window_counts: [0, 20]`, `distance: 1.0`, and `status: "drift"`. A repeated baseline or window identifier gets HTTP 409; use a new feature key for a new baseline or a new window identifier for another observation.

## How it works

- **Ingest:** FastAPI validates one feature batch at a time: finite numeric values, strictly increasing bin edges, bounded batch size, and safe feature/window identifiers.
- **Persist:** SQLite stores immutable baseline configuration and histogram counts, not raw values. A window always uses its baseline's bin edges. An edge belongs to the bin on its right. IDs are scoped to the feature, and a database constraint rejects duplicates.
- **Compare:** `metrics.py` converts counts to distributions and computes base-2 Jensen-Shannon distance. Zero means the binned distributions match; one means their bins do not overlap. `app.py` returns `insufficient_data` below the sample floor, otherwise `drift` at or above the threshold and `stable` below it. `stable` means no alert for these bins and this threshold, not proof of no drift.

Fixed bins keep reports comparable and storage bounded per window, but they can hide movement within a bin. The default threshold (0.2) and sample floor (20) are demo defaults, not statistically calibrated guarantees. Reports include both histograms and the rule used so the caller can inspect the alert. Raw rows are not persisted, so old windows cannot be re-binned.

## Tests and limitations

Run `python -m pytest -q`, `ruff check .`, and `ruff format --check .`. Tests cover known metric values, bucket edges, duplicate submissions, report states, malformed inputs, and persistence after reopening the app. CI runs on push and pull request.

Not built: categorical or multivariate drift, streaming ingestion, access control, retention policies, dashboard, or model-performance monitoring. No performance claims are made.

References: [SciPy's Jensen-Shannon distance definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html) and [Google's model-monitoring overview](https://cloud.google.com/vertex-ai/docs/model-monitoring/overview). The histogram, metric and service implementation were written for this project.

Built from scratch with AI assistance.
