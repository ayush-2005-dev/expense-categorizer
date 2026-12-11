from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from train import DATA_PATH, build_model

pd.set_option("display.max_colwidth", 60)
pd.set_option("display.width", 200)


def main():
    df = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["description"], df["category"],
        test_size=0.2, random_state=42, stratify=df["category"],
    )

    model = build_model()
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    results = pd.DataFrame({
        "description": X_test.values,
        "true": y_test.values,
        "predicted": predicted,
    })
    wrong = results[results["true"] != results["predicted"]]

    print(f"Wrong predictions: {len(wrong)} of {len(results)}\n")
    print(wrong.to_string(index=False))

    print("\nMistakes by true category:")
    print(wrong["true"].value_counts().to_string())


if __name__ == "__main__":
    main()