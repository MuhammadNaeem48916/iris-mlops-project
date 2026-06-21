# Iris MLOps Pipeline

> A production-style reproducible ML pipeline using Git + DVC.
> Built as Skill 1 of a structured MLOps learning path.

---

## Architecture
┌─────────────────────────────────────────────────┐

│                  Git Repository                  │

│                                                  │

│  train.py          ← source code                │

│  iris.csv.dvc      ← data pointer (MD5 hash)    │

│  model.pkl.dvc     ← model pointer (MD5 hash)   │

│                                                  │

└──────────────┬──────────────────────────────────┘

│ pointer references

▼

┌─────────────────────────────────────────────────┐

│              DVC Remote Storage                  │

│         (S3 / GCS / local in this demo)         │

│                                                  │

│  a8/c5b3f921de7...  ← actual iris.csv (4 MB)   │

│  ff/2d9e1a0384...   ← actual model.pkl          │

│                                                  │

└─────────────────────────────────────────────────┘

---

## What this demonstrates

| Concept | Implementation |
|---|---|
| Data versioning | DVC tracks datasets by MD5 hash |
| Model versioning | DVC tracks model artifacts |
| Experiment isolation | One Git branch per experiment |
| Reproducibility | `git checkout` + `dvc pull` = exact experiment |
| Clean Git history | No binary blobs, only pointer files |
| Content-addressable storage | Files stored by hash, not name |

---

## Experiments

| Branch | Model | Accuracy | F1 |
|---|---|---|---|
| `experiment/logistic-regression` | LogisticRegression | 1.0000 | 1.0000 |
| `experiment/random-forest` | RandomForestClassifier | 1.0000 | 1.0000 |

**Winner:** Random Forest → merged to `main`

---

## Quickstart

```bash
# 1. clone
git clone https://github.com/MuhammadNaeem48916/iris-mlops-project
cd iris-mlops-project

# 2. install
pip install dvc scikit-learn pandas

# 3. get data
curl -o data/raw/iris.csv \
  https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv

# 4. train
python src/train.py random_forest

# 5. reproduce any experiment
git checkout experiment/logistic-regression
python src/train.py logistic
```

---

## Key files

| File | Purpose |
|---|---|
| `src/train.py` | Training script — supports logistic, random_forest, svm |
| `data/raw/iris.csv.dvc` | DVC pointer to dataset |
| `models/model.pkl.dvc` | DVC pointer to trained model |
| `metrics/scores.json` | Experiment metrics |
| `.dvc/config` | DVC remote configuration |

---

## Skills demonstrated

`MLOps` `Git` `DVC` `Data Versioning` `Experiment Tracking`
`Reproducible ML` `Python` `Scikit-learn`

---

*Part of a full MLOps → LLMOps → AgentOps learning path.*

