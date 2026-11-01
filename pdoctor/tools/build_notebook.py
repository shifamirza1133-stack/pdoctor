"""Build, execute and export the analysis notebook.

    python tools/build_notebook.py

Writes notebooks/Pdoctor_Model_Training.ipynb (executed) and the HTML shown on the app's Notebook page.
"""
import shutil
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks" / "Pdoctor_Model_Training.ipynb"
STATIC = ROOT / "static" / "notebook"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
md("""# Pdoctor: classifying sleep disorders with machine learning

This notebook walks through the analysis behind the Pdoctor web app, step by step:

1. Load and clean the *Sleep Health and Lifestyle* dataset
2. Explore it with charts
3. Encode, scale and split the data
4. Train six models (SVM, KNN, Decision Tree, Random Forest, ANN-MLP and a Voting Classifier)
5. Evaluate them (accuracy, precision, recall, F1, AUC, sensitivity, specificity, confusion matrices, cross-validation)
6. Tune hyper-parameters with a **genetic algorithm** (after Alshammari, *IEEE Access*, 2024)
7. Compare with the full training run that powers the app

> Educational screening tool, **not** a medical diagnosis."""),
code("""import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # project root, so `ml` can be imported
warnings.filterwarnings('ignore')

import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)

from ml import schema
from ml.pipeline import load_and_clean, pipe, evaluate, DATA_PATH, ensure_dataset
from ml.ga import GeneticTuner

sns.set_theme(style='whitegrid'); RS = 42
SYNTHETIC = ensure_dataset()
print('Using synthetic demo data' if SYNTHETIC else 'Using the real Kaggle dataset')"""),
md("## 1. Load and clean the data\n\nCleaning handles missing values, duplicate rows, the `Blood Pressure` string (split into systolic and diastolic) and the two spellings of *Normal* BMI."),
code("""raw = pd.read_csv(DATA_PATH, keep_default_na=False)
display(raw.head())
print(raw.shape)"""),
code("""df, info = load_and_clean(DATA_PATH)
print(info)
df.head()"""),
md("## 2. Explore the data"),
code("""fig, ax = plt.subplots(1, 3, figsize=(15, 4))
order = ['None', 'Insomnia', 'Sleep Apnea']
pal = {'None': '#2bb5a0', 'Insomnia': '#7c6cf0', 'Sleep Apnea': '#f0a04b'}
sns.countplot(data=df, x=schema.LABEL, order=order, hue=schema.LABEL, palette=pal, legend=False, ax=ax[0]); ax[0].set_title('Outcome distribution')
sns.boxplot(data=df, x=schema.LABEL, y='Sleep Duration', order=order, hue=schema.LABEL, palette=pal, legend=False, ax=ax[1]); ax[1].set_title('Sleep duration')
sns.boxplot(data=df, x=schema.LABEL, y='Stress Level', order=order, hue=schema.LABEL, palette=pal, legend=False, ax=ax[2]); ax[2].set_title('Stress level')
plt.tight_layout(); plt.show()"""),
code("""enc = df[schema.NUM_COLS].copy()
enc['Gender'] = (df['Gender'] == 'Male').astype(int)
enc['BMI'] = df['BMI Category'].map({b: i for i, b in enumerate(schema.BMI_ORDER)})
enc['Disorder'] = LabelEncoder().fit_transform(df[schema.LABEL])
plt.figure(figsize=(9, 6.5)); sns.heatmap(enc.corr(), cmap='vlag', center=0, annot=True, fmt='.2f', annot_kws={'size': 7})
plt.title('Correlation matrix'); plt.show()"""),
code("""pd.crosstab(df['BMI Category'], df[schema.LABEL], normalize='index').round(2)"""),
md("""Reading the charts: people with sleep apnea tend to have a higher BMI and blood pressure, while insomnia goes with shorter sleep and higher stress.

## 3. Encode, scale and split

*Label encoding* turns text into numbers. The target is label-encoded; Gender and BMI category use ordered encodings; occupation is one-hot encoded; numbers are standardised. All of this sits **inside each model's pipeline**, so the scaler only ever learns from training data (no leakage). The split is a stratified 80/20."""),
code("""le = LabelEncoder(); y = pd.Series(le.fit_transform(df[schema.LABEL])); classes = list(le.classes_)
X = df[schema.FEATURES]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=RS)
print(classes, X_tr.shape, X_te.shape)"""),
md("## 4. Train the six models\n\nThe **Voting Classifier** combines a Decision Tree with a bagged Random Forest by soft voting, as described in the project report."),
code("""models = {
    'SVM': SVC(probability=True, random_state=RS),
    'KNN': KNeighborsClassifier(),
    'Decision Tree': DecisionTreeClassifier(random_state=RS),
    'Random Forest': RandomForestClassifier(random_state=RS),
    'ANN-MLP': MLPClassifier(max_iter=3000, random_state=RS),
    'Voting Classifier': VotingClassifier([
        ('dt', DecisionTreeClassifier(random_state=RS)),
        ('bagging_rf', BaggingClassifier(RandomForestClassifier(n_estimators=60, random_state=RS), n_estimators=10, random_state=RS))], voting='soft'),
}
fitted = {n: pipe(m).fit(X_tr, y_tr) for n, m in models.items()}
results = {n: evaluate(m, X_te, y_te, classes) for n, m in fitted.items()}
table = pd.DataFrame({n: {k: r[k] for k in ['accuracy', 'precision', 'recall', 'f1', 'auc', 'sensitivity', 'specificity']} for n, r in results.items()}).T
table.round(3)"""),
code("""ax = table[['accuracy', 'precision', 'recall', 'f1']].plot.bar(figsize=(11, 4.2), rot=15, width=.8, color=['#6c8cf5', '#2bb5a0', '#f0a04b', '#7c6cf0'])
ax.set_ylim(.5, 1.02); ax.set_title('Default settings, held-out test set'); ax.legend(loc='lower center', ncol=4, frameon=False); plt.show()"""),
md("## 5. Confusion matrices and cross-validation"),
code("""fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, (n, m) in zip(axes.ravel(), fitted.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_te, m.predict(X_te)), display_labels=classes).plot(ax=ax, cmap='GnBu', colorbar=False, xticks_rotation=20)
    ax.set_title(n)
plt.tight_layout(); plt.show()"""),
code("""cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RS)
cvs = {n: cross_val_score(pipe(m), X_tr, y_tr, cv=cv, scoring='f1_weighted', n_jobs=-1) for n, m in models.items()}
pd.DataFrame({n: {'CV F1 mean': s.mean(), 'CV F1 std': s.std()} for n, s in cvs.items()}).T.round(3)"""),
md("""## 6. Genetic-algorithm tuning

A genetic algorithm searches for good hyper-parameters the way evolution searches for fit organisms:

1. Start with a random **population** of parameter sets
2. Score each one (**fitness** = cross-validated F1)
3. **Select** the better ones as parents; keep the best unchanged (**elitism**)
4. **Crossover**: children inherit each parameter from one of two parents
5. **Mutate**: occasionally replace a parameter at random
6. Repeat for several generations

The implementation is in `ml/ga.py`. Here it tunes the K-Nearest Neighbours model on a small budget so the notebook runs quickly."""),
code("""cv3 = StratifiedKFold(3, shuffle=True, random_state=RS)
fitness = lambda p: cross_val_score(pipe(KNeighborsClassifier(**p)), X_tr, y_tr, cv=cv3, scoring='f1_weighted', n_jobs=-1).mean()
space = {'n_neighbors': ('int', 1, 25), 'weights': ('choice', ['uniform', 'distance']), 'p': ('choice', [1, 2])}
ga = GeneticTuner(space, fitness, pop_size=10, generations=5, seed=RS).run()
print('Best parameters:', ga.best_params, '| CV F1: %.3f' % ga.best_score, '| evaluations:', ga.evaluations)
h = pd.DataFrame(ga.history)
plt.figure(figsize=(6, 3.6)); plt.plot(h.generation, h.best, 'o-', label='best'); plt.plot(h.generation, h['mean'], 's--', label='population mean')
plt.xlabel('Generation'); plt.ylabel('CV F1'); plt.title('GA convergence (KNN)'); plt.xticks(h.generation); plt.legend(); plt.show()"""),
code("""tuned = pipe(KNeighborsClassifier(**ga.best_params)).fit(X_tr, y_tr)
print('KNN default  test F1: %.3f' % results['KNN']['f1'])
print('KNN GA-tuned test F1: %.3f' % f1_score(y_te, tuned.predict(X_te), average='weighted'))"""),
md("## 7. The full training run that powers the app\n\n`python train.py` repeats the steps above for every model, adds feature selection (RFE), grid search, the genetic algorithm with a larger budget, an all-model ensemble and paired t-tests. Its results are saved in `models/metrics.json`."),
code("""meta = json.load(open(Path.cwd().parent / 'models' / 'metrics.json'))
print('Trained:', meta['trained_at'], '| synthetic data:', meta['synthetic_data'], '| recommended model:', meta['best'])
rows = {n: {'strategy': m['strategy'], 'accuracy': m['accuracy'], 'f1': m['f1'], 'auc': m['auc'], 'CV F1': m['cv_mean']} for n, m in meta['models'].items()}
pd.DataFrame(rows).T.round(3)"""),
code("""tune = {n: {'defaults': m['tuning']['baseline']['cv'], 'grid search': m['tuning']['grid']['cv'], 'genetic algorithm': m['tuning']['ga']['cv']} for n, m in meta['models'].items() if m.get('tuning')}
pd.DataFrame(tune).T.plot.bar(figsize=(9, 4), rot=0, color=['#b8bfd8', '#6c8cf5', '#2bb5a0']); plt.ylim(.5, 1); plt.ylabel('3-fold CV F1'); plt.title('Tuning strategies'); plt.show()"""),
md("""## Conclusions

* Every model separates the three outcomes far better than chance, and blood pressure, sleep duration and BMI carry most of the signal.
* Tuning helps some models and not others; the paired t-tests in the app show which gains are larger than chance.
* Choose models by **cross-validation on the training split**, never by peeking at the test set.
* The data here is small, so treat the figures as a demonstration of the method. Retrain on the real dataset with `python train.py` and re-run this notebook to refresh everything.

**Next steps:** more data and more diverse populations, wearable-device signals, and calibrated probabilities."""),
]


def main():
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    print("Executing notebook ...")
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    NB.parent.mkdir(exist_ok=True)
    nbf.write(nb, NB)
    STATIC.mkdir(parents=True, exist_ok=True)
    shutil.copy(NB, STATIC / NB.name)
    body, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
    (STATIC / "pdoctor_notebook.html").write_text(body, encoding="utf-8")
    print("Wrote", NB, "and", STATIC / "pdoctor_notebook.html")


if __name__ == "__main__":
    sys.exit(main())
