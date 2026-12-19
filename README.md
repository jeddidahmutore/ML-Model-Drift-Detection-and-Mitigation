# DriftGuard: ML Model Drift Detection and Mitigation

![CI](https://github.com/jephtahmutore/ML-Model-Drift-Detection-and-Mitigation/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)

Machine learning models in production quietly get worse as the world changes. DriftGuard watches a deployed **credit default model** month by month, detects **data drift** and **concept drift**, and compares four **retraining strategies** to decide when, and how, to update the model.

I built it around a problem I see at work: a small lender in Zimbabwe makes credit decisions for civil servants, students and people without bank accounts, and the economy changes fast (inflation, new products, salary arrears). A model trained last year can become dangerous without anyone noticing.

![Concept drift dashboard](docs/screenshots/concept.png)

## What it does

| Stage | How |
|---|---|
| **Simulate production** | A synthetic loan application stream (income, loan amount, age, tenure, debt to income, employment type, collateral) with four drift scenarios |
| **Detect data drift** | Population Stability Index (the credit industry standard), Kolmogorov Smirnov test, chi square test, Jensen Shannon distance, per feature and per month |
| **Detect concept drift** | Page Hinkley change detector on the model's AUC loss once labels arrive |
| **Mitigate** | Replays the stream with four strategies: static, periodic retraining, drift triggered retraining, and drift triggered retraining with recency weighting |
| **Report** | An HTML dashboard per scenario with AUC curves, PSI bars, a PSI heatmap and strategy tables |

```mermaid
flowchart LR
    A[Monthly loan batch] --> B[Drift monitor]
    R[(Reference window)] --> B
    B -->|PSI, KS, chi square| C{Data alarm?}
    A --> M[Credit model] --> P[AUC when labels arrive]
    P -->|Page Hinkley| D{Concept alarm?}
    C -->|yes| T[Retrain on recent window]
    D -->|yes| T
    T --> M
    T --> R
    B --> H[HTML dashboard]
```

## Drift scenarios

| Scenario | What changes from month 6 | Type |
|---|---|---|
| `stable` | Nothing | Control |
| `covariate` | Incomes and loan sizes inflate a little more each month | Covariate drift |
| `segment` | A guarantor backed student loan product launches, and students default by different rules | Sudden population and concept shift |
| `concept` | A salary arrears shock makes civil servants risky while debt to income matters less | Concept drift with no visible data drift |

## Results

Mean AUC over 12 months (number of retrains in brackets), seed 7, 1,500 applications per month:

| Scenario | Static | Periodic | Drift triggered | Weighted |
|---|---|---|---|---|
| stable | 0.732 (0) | 0.722 (4) | 0.732 (0) | 0.732 (0) |
| covariate | 0.726 (0) | 0.722 (4) | 0.727 (1) | 0.727 (1) |
| segment | 0.692 (0) | 0.692 (4) | 0.699 (2) | 0.698 (2) |
| concept | 0.640 (0) | 0.659 (4) | 0.665 (1) | 0.665 (1) |

**What the results show**

1. **Concept drift is invisible to data monitoring.** In the `concept` scenario every feature's PSI stays below 0.03, yet the static model's AUC falls from 0.72 to 0.45, worse than guessing. Only the performance monitor (Page Hinkley) catches it, which is why both kinds of monitoring are needed.
2. **Not every data drift alarm needs a retrain.** In the `covariate` scenario PSI on income passes the 0.25 alert line, but the model barely loses accuracy (AUC 0.726 against 0.732 when stable) because debt to income is a ratio. Alerting on PSI alone would trigger expensive retrains for little gain.
3. **Retraining on a schedule can hurt.** Periodic retraining on a three month window lowers AUC in the `stable` scenario, because it throws away data for no reason.
4. **Drift triggered retraining matched or beat every other strategy in each drifting scenario,** with one or two retrains instead of four.

## Dashboard pages

| Stable | Covariate drift |
|---|---|
| ![stable](docs/screenshots/stable.png) | ![covariate](docs/screenshots/covariate.png) |
| **New segment** | **Concept drift** |
| ![segment](docs/screenshots/segment.png) | ![concept](docs/screenshots/concept.png) |

## Run it

```bash
git clone https://github.com/jephtahmutore/ML-Model-Drift-Detection-and-Mitigation.git
cd ML-Model-Drift-Detection-and-Mitigation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m driftguard                    # all scenarios, dashboards in reports/
python -m driftguard --scenario concept --months 18
pytest -q                               # 12 tests
```

Open `reports/concept.html` in a browser. Every push runs the tests and builds the dashboards in GitHub Actions, and the dashboards are attached to each run as an artifact.

## Project structure

```
driftguard/
  data.py         synthetic loan stream and drift scenarios
  detectors.py    PSI, KS, chi square, Jensen Shannon, Page Hinkley
  model.py        scikit-learn pipeline (scaling, one hot encoding, gradient boosting)
  monitor.py      per batch drift report and concept alarm
  mitigation.py   replay of the four retraining strategies
  report.py       HTML dashboard with charts
  __main__.py     command line interface
tests/            unit and end to end tests
```

## Design choices

* **PSI thresholds of 0.10 and 0.25** follow common credit risk practice: below 0.10 is stable, 0.10 to 0.25 is worth watching, above 0.25 is a significant shift.
* **Quantile bins come from the reference data,** so a new month is always measured against what the model was trained on.
* **Labels arrive with a delay of one month,** so each model is scored on a month before it may learn from it. This avoids the common mistake of measuring a model on data it was trained on.
* **The data is synthetic on purpose.** Real loan records are private. The generator makes every type of drift controllable and reproducible, so each strategy can be compared fairly.

## Next steps

* Faster reaction to gradual concept drift (adaptive windows such as ADWIN)
* Prediction drift monitoring for months where labels are not yet available
* A FastAPI service that scores applications and logs batches for monitoring

## Author

**Jeddidah Mutore Jephtah**, software engineer, Zimbabwe. [github.com/jephtahmutore](https://github.com/jephtahmutore)
