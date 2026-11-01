# Pdoctor: Sleep Disorder Classification

A full-stack machine-learning web application that screens lifestyle and health details for **insomnia** and **sleep apnea** patterns. It implements the project *"Applying Machine Learning Algorithms for the Classification of Sleep Disorders"* and extends it with ideas from the reference paper (Alshammari, *IEEE Access*, 2024).

![Home](docs/home.png)

> **Educational screening aid, not a medical diagnosis.**

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
flask --app app seed-demo      # optional: creates demo / Demo1234 for local demos
python app.py                  # open http://127.0.0.1:5000
```

Trained models ship with the project, so it starts instantly. Run `python train.py` to retrain (about 2.5 minutes).

### Use the real dataset

The training data in `data/` is a **synthetic stand-in** with the same 13 columns as the Kaggle
[Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)
(it could not be downloaded when this project was built). To use the real file:

```bash
# put Sleep_health_and_lifestyle_dataset.csv in data/ (overwrite), delete data/SYNTHETIC_DATA.txt
python train.py
python tools/build_notebook.py     # refresh the notebook outputs
```

Every metric, chart and table in the app updates, and the "demo dataset" notices disappear.

## Features

| Area | What it does |
|---|---|
| **Accounts** | Register, log in, log out, change password, **forgot/reset password** (single-use, expiring links), hashed passwords, CSRF protection, login rate limiting |
| **Prediction** | 12-input form with validation, sample profiles, choice of model, optional note |
| **Result** | Outcome, per-class probabilities, **vote of all 7 models**, **"what influenced this result"** explanation, health-indicator review, advice, **PDF report** |
| **History** | Saved assessments with filter, sort, delete, **CSV export**, "edit and re-run" |
| **Batch** | Upload a CSV (also accepts the raw Kaggle file), predict every row, download results |
| **Graph / analytics** | Interactive model comparison, confusion matrices, per-class metrics, ROC, cross-validation, tuning comparison, GA convergence, feature selection and importance, dataset explorer |
| **Notebook** | Executed Jupyter notebook embedded in the app, downloadable |
| **API** | `POST /api/predict`, `GET /api/metrics` with Bearer tokens created on the Profile page |
| **UX** | Light and dark themes, responsive down to phones, keyboard accessible, reduced-motion aware |

## Machine-learning pipeline (`ml/`)

1. **Cleaning**: missing values (median / mode), duplicates, blood-pressure split, label unification
2. **Encoding and scaling inside each pipeline**, so no test-set leakage
3. **Feature selection**: recursive feature elimination + one-standard-error rule
4. **Models**: SVM, KNN, Decision Tree, Random Forest, ANN-MLP, **Voting Classifier** (Decision Tree + Bagging(Random Forest)), plus an all-model ensemble
5. **Tuning**: defaults vs. grid search vs. a **genetic algorithm** (`ml/ga.py`: population, tournament selection, crossover, mutation, elitism)
6. **Evaluation**: 80/20 stratified split; accuracy, precision, recall, F1, AUC, sensitivity, specificity, Wilson confidence intervals, repeated 5-fold CV, paired t-tests
7. **Model choice** uses cross-validation on the training split only, so the test set never influences it

Results on the bundled synthetic data (held-out test set, 80 records):

| Model | Accuracy | F1 |
|---|---|---|
| SVM | 0.938 | 0.936 |
| Ensemble (All Models) *(in use)* | 0.938 | 0.936 |
| KNN / Random Forest / ANN-MLP | 0.925 | 0.922 to 0.924 |
| Voting Classifier | 0.825 | 0.820 |
| Decision Tree | 0.787 | 0.784 |

The reference project reports a Voting Classifier at 0.973 on the real data. On this synthetic data the Voting Classifier does **not** come out on top, and the app reports that honestly. Retrain on the real CSV to compare like for like.

![Analytics](docs/analytics.png)

## Project layout

```
app.py               Flask application (routes, auth, API)
db.py                SQLite layer          report.py   PDF reports
train.py             retrain everything    tools/build_notebook.py   build the notebook
ml/                  schema, data cleaning + pipeline, GA, explanations, predictor, advice
templates/ static/   UI (HTML, CSS, JS; Chart.js is bundled so the app works offline)
models/              trained models + metrics.json
notebooks/           Pdoctor_Model_Training.ipynb
tests/               51 automated tests  ->  pytest
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Covers authentication and lockout, CSRF, password reset, access control between users, validation, the prediction flow, PDF/CSV export, batch upload, the API, the genetic algorithm and the model bundle.

## Deployment notes

* Set `SECRET_KEY` and `PDOCTOR_SHOW_RESET_LINK=0` in production, and configure `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` so reset emails are actually sent. Without SMTP, links are written to `instance/outbox.log`.
* `docker build -t pdoctor . && docker run -e SECRET_KEY=... -p 8000:8000 pdoctor`
* Serve behind HTTPS.

## Future work

Deep-learning models (CNN/LSTM) on raw EEG/ECG signals, wearable-device integration, larger and more diverse datasets, probability calibration.
