# The Loan Officer's Dilemma

**Machine Learning II, RK2, variant 5**  
Student: **Қанатбек Нұрдос Сатжанұлы**  
Instructor: **Kaussylkhanova A.T.**  
GitHub profile: https://github.com/to1enbekov  
Public repository: https://github.com/to1enbekov/rk2-loan-officer-dilemma  
Thesis: **Removing the gender column does not remove gender.**

This educational research project uses the historical German Credit benchmark.
It examines customer segmentation, conditional generative models, credit-label
prediction, fairness, privacy diagnostics and deployment. The scoring demo is
not approved for real lending. A predicted historical label is not a calibrated
probability of default.

## Start here

- **Ready defense:** run `START_DEFENSE.cmd`, or open http://127.0.0.1:8000/defense/ when the service is running.
- `SHOW_ORDER_RU.txt`: Russian explanation of the show order and key claims.
- The defense page contains measured tables, speaker notes, offline notebook/PDFs, a live score, invalid-input examples and a reproducible drift demonstration. It does not retrain models.

- `reports/RK2_Report.pdf`: eight-page English report, including the case study and 2030 essay.
- `reports/Model_Card.pdf`: one-page Model Card.
- `reports/Defense_Guide_RU_EN.pdf`: English opening speech, Russian explanation, viva questions and demo script.
- `notebooks/RK2_Research.ipynb`: executed research walkthrough with saved outputs.
- `results/`: complete machine-readable measurements, figures, split indices and manifest.
- `models/credit_model.joblib`: fitted baseline used by the API; trusted artifact generated here.
- `AI_USE.md`: transparent description of AI assistance and student handover.

## Install and inspect

Use **Python 3.12** and a new environment. CPU execution is supported.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check creditlab tests
```

On Linux/macOS replace `.venv\Scripts\python` with `.venv/bin/python`.
Do not load joblib or PyTorch files received from untrusted sources.

## Reproduce every experiment

```powershell
.\.venv\Scripts\python -m creditlab.experiment
.\.venv\Scripts\python scripts/build_deliverables.py
.\.venv\Scripts\python scripts/build_notebook.py
.\.venv\Scripts\python scripts/build_showcase.py
```

The first command trains every VAE/GAN and regenerates empirical tables and
plots. The notebook reads these saved measurements by default; setting
`RK2_RETRAIN=1` reruns the full pipeline from its first analysis cell. The notebook
is a research walkthrough, with the reusable training code in `creditlab/`.
`scripts/build_notebook.py` creates and executes it. Report values are computed
from CSV/JSON, not manually entered. Report construction needs a Unicode TrueType
font: Arial on Windows or DejaVu Sans on Linux (`fonts-dejavu-core`).

The locked split is 600 train / 200 validation / 200 test, stratified by recorded
sex and outcome with split seed 2026. Every transformation is fitted on training
only. Seeds 11,22,33,44,55 measure initialization/generation variability on this
fixed split. A zero baseline SD reflects a deterministic logistic solver, not
certainty about future borrowers. Test-set row-bootstrap confidence intervals
and fairness intervals address sampling uncertainty conditional on the fixed fit.
They do not establish performance in another country, time or lending system.

Model selection uses validation data: VAE beta minimizes normalized numerical
Wasserstein distance plus categorical total variation; reweighing lambda maximizes
balanced accuracy minus 0.25 times each fairness gap, with ties favouring smaller
lambda. The fixed threshold is 0.5. No test-set threshold tuning is performed.
The UCI 5:1 error cost is reported, but this threshold is not claimed cost-optimal.

### Data provenance and integrity

See `data/README.md` and `data/raw/german.doc`. Source label 1 becomes `good=1`;
source label 2 becomes `good=0`. The entire `personal_status_sex` field is excluded
from scoring, clustering and generation. Recorded binary sex is used for audit
only. Age and other potential proxies remain. The raw data SHA256 and model hash
are in `results/data_summary.json` and `results/run_manifest.json`.

## Run the live demo

For a light install use `requirements-runtime.txt` rather than all research dependencies.

```powershell
.\.venv\Scripts\python -m uvicorn creditlab.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the form, http://127.0.0.1:8000/docs for OpenAPI,
and http://127.0.0.1:8000/health for model version and artifact hash. On Windows
`start_demo.ps1` creates a runtime environment if needed and starts this server.
For the prepared defense view, `START_DEFENSE.cmd` checks the service and starts
the dedicated `rk2-defense-demo` container (or a Python runtime when Docker is
unavailable). On this handover machine the new container replaces the old live
demo on port 8000; the old container was stopped and retained. Stop the active
showcase with `docker stop rk2-defense-demo`.
Category codes are explained in the original dictionary. No inputs are saved.
The response always requires human review and reports linear contributions to
log-odds relative to zero encoded features; these are not causal explanations.

```powershell
docker build -t loan-officer:rk2-v1 .
docker run --rm --name loan-officer-demo -p 127.0.0.1:8000:8000 loan-officer:rk2-v1
```

The supplied two-minute demo script is in the defense guide. A local live demo
satisfies the assignment's live-demo option; no public deployment is claimed.

## Monitoring and rollback

```powershell
.\.venv\Scripts\python -m creditlab.monitor --simulate
.\.venv\Scripts\python -m creditlab.monitor --input current_batch.csv
```

Input batches need at least 100 rows and `amount,duration` columns. PSI uses
training quantile bins with 0.5-count smoothing. Alert if PSI > 0.20 or KS p <
0.025 (Bonferroni for these two features). These are demonstration thresholds,
not universal significance or business-impact guarantees. Monitor validation
errors, missing/unknown categories, latency, score distributions and subgroup
error rates as well. The extra signals are an operations plan, not an already
connected production monitoring system.

PSI/KS detect changes in P(X), not changes in P(Y|X). First check units, schema,
data ingestion and sampling. Pause automatic decisions; collect delayed outcomes
to distinguish population drift from concept drift. Review calibration, errors,
cost and fairness before any retraining. Never retrain on an alert alone.

Rollback procedure:

1. Before any release, retain the last passing container image by immutable digest,
   its model artifact, input schema and manifest together. Do not overwrite it.
2. Record the new image digest, data hash, model version, test report and approval.
   Run shadow/canary evaluation before replacing a real service.
3. On schema failures, unapproved drift or unacceptable subgroup harm, stop the
   candidate and restore that known-good image digest, not a mutable `latest` tag.
4. Verify `/health`, artifact hash, a saved valid prediction and invalid-input
   rejection, then compare monitored distributions and errors with its reference.
5. If no validated release exists, disable scoring and use human review. This
   initial academic package has no previous production release to restore.

The API permits `CREDIT_MODEL_PATH` for an alternate trusted artifact. Loading is
cached per process: changing a file or this variable requires a process restart.
Roll back the full image and environment, not only a serialized estimator.

## Experiment tracking and CI

MLflow logs parameters and metrics for each seed to `mlruns/`; CSV files are the
portable record. File-store metadata contains original artifact locations. For a
fresh location rerun the experiment or import the portable tables with
`python scripts/replay_mlflow.py`. The local file store requires
`MLFLOW_ALLOW_FILE_STORE=true` (the pipeline sets it). No remote tracking account
is required. `mlflow-skinny` provides the tracking API; install full `mlflow` in
a separate environment if a tracking UI/server is desired.

GitHub Actions runs Ruff, pytest, a Docker build and container health smoke test.
The original model/API suite has 14 cases; three additional defense-view tests
check material availability and exact reproduction of the seed-11 drift result.
CI does not rerun neural training, certify fairness/privacy, validate actual bank
data or prove legal compliance. `VALIDATION.json` records observed local checks;
configured GitHub Actions must not be confused with an observed remote CI run.

## Rubric map

| Requirement | Evidence |
|---|---|
| EDA, two clustering methods, two reductions | `results/figures/eda.png`, `segments.png`; KMeans/GMM, PCA/t-SNE |
| Three cluster-selection criteria | `results/cluster_grid.csv`: silhouette, Calinski-Harabasz, Davies-Bouldin |
| 20 bootstrap ARIs, five seeds | `results/cluster_bootstrap.csv`: 20 per method per seed |
| Cluster profiles and null experiment | `results/cluster_profiles.csv`, `null_model.csv`; report page 2 |
| VAE, GAN, beta sweep, interpolation | `creditlab/generative.py`, `beta_sweep.csv`, `borrower_interpolation.csv`, latent figure |
| Collapse test and negative control | `results/collapse.csv`: occupancy, entropy, diversity, single-row control |
| Quality, TSTR, augmentation versus SMOTE | `generator_quality.csv`, `performance.csv`; mixed-data SMOTENC |
| Nearest-neighbour privacy | `generator_quality.csv`; no DP or privacy guarantee is asserted |
| Fairness with 95% CIs and intersection | `fairness_ci.json`, `intersectional.csv` |
| Proxy and mitigation trade-off | `proxy.csv`, `tradeoff_validation.csv`, `fairness_runs.csv` |
| One-page Model Card | `reports/Model_Card.pdf` |
| FastAPI, Pydantic, Docker, tests, CI | `creditlab/api.py`, `Dockerfile`, `tests/`, `.github/workflows/ci.yml` |
| MLflow, PSI/KS, rollback | `mlruns/`, `creditlab/monitor.py`, instructions above |
| Case study and 2030 essay | report pages 7 and 8 |
| Opening statement and live demo | `reports/Defense_Guide_RU_EN.pdf`; local web form |

## Limits that matter

The dataset is small and historical. Its labels may encode past decision bias.
Euclidean one-hot clustering is exploratory; a diagonal Gaussian is an imperfect
model for categorical indicators. A high null silhouette and unstable GMM fit
would weaken any claim of natural borrower types. Small intersectional cells
yield uncertain rates. The nearest-neighbour check is a diagnostic with unequal
train/test reference sizes, not a membership-inference proof. Passing the collapse
heuristic does not establish full coverage or joint realism. There is no
differential privacy. Current institutional requirements, modern local data,
prospective validation and a reviewed decision policy are needed for any use
beyond teaching.
