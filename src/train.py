from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline

DATA_PATH = Path("data/transactions.csv")
MODEL_PATH = Path("model.joblib")
N_FOLDS = 5


def build_model():
    # Character n-grams handle abbreviations and typos better than whole words.
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True),
        LogisticRegression(max_iter=1000),
    )


def main():
    df = pd.read_csv(DATA_PATH)
    X = df["description"]
    y = df["category"]

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    # Accuracy on each fold. Every row is in a test fold exactly once.
    scores = cross_val_score(build_model(), X, y, cv=cv, scoring="accuracy")
    print(f"Rows: {len(df)}, folds: {N_FOLDS}")
    print("Fold accuracy: " + ", ".join(f"{s:.3f}" for s in scores))
    print(f"Mean accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})\n")

    # Out-of-fold predictions for all rows, used for the per-category report.
    predictions = cross_val_predict(build_model(), X, y, cv=cv)
    print(classification_report(y, predictions, zero_division=0))

    # Retrain on all the data for the saved model.
    model = build_model()
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()