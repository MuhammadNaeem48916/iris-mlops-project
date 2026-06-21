# src/train.py
import pandas as pd
import pickle
import sys
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


def load_data(path):
    df = pd.read_csv(path)
    X = df.drop("species", axis=1)
    y = df["species"]
    return X, y


def get_model(model_type):
    if model_type == "logistic":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=200, random_state=42)

    elif model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )

    elif model_type == "svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", C=1.0, random_state=42)

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train(model_type="logistic"):
    # --- load ---
    X, y = load_data("data/raw/iris.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- train ---
    model = get_model(model_type)
    model.fit(X_train, y_train)

    # --- evaluate ---
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    f1    = f1_score(y_test, preds, average="weighted")

    # --- report ---
    print("=" * 45)
    print(f"  Model     : {model_type}")
    print(f"  Train     : {len(X_train)} samples")
    print(f"  Test      : {len(X_test)} samples")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print("=" * 45)
    print(classification_report(y_test, preds))

    # --- save model ---
    os.makedirs("models", exist_ok=True)
    model_path = "models/model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # --- save metrics as JSON (useful for comparing later) ---
    metrics = {
        "model_type": model_type,
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test)
    }
    os.makedirs("metrics", exist_ok=True)
    with open("metrics/scores.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved  → {model_path}")
    print(f"Metrics saved → metrics/scores.json")
    return metrics


if __name__ == "__main__":
    model_type = sys.argv[1] if len(sys.argv) > 1 else "logistic"
    train(model_type)