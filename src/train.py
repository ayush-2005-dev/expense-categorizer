from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA_PATH = Path("data/transactions.csv")
MODEL_PATH = Path("model.joblib")


def build_model():
    # Character n-grams handle abbreviations and typos better than whole words.
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True),
        LogisticRegression(max_iter=1000),
    )


def main():
    df = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["description"], df["category"],
        test_size=0.2, random_state=42, stratify=df["category"],
    )

    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}\n")
    print(classification_report(y_test, predictions, zero_division=0))

    # Retrain on all the data for the saved model. The test score above is the honest estimate.
    model = build_model()
    model.fit(df["description"], df["category"])
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()