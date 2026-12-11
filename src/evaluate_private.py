from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from train import DATA_PATH, build_model

PRIVATE_PATH = Path("data/private_test.csv")


def main():
    train_df = pd.read_csv(DATA_PATH)
    private_df = pd.read_csv(PRIVATE_PATH)

    model = build_model()
    model.fit(train_df["description"], train_df["category"])
    predictions = model.predict(private_df["description"])

    print(f"Training rows: {len(train_df)}, private rows: {len(private_df)}")
    print(f"Accuracy on private rows: {accuracy_score(private_df['category'], predictions):.3f}\n")
    print(classification_report(private_df["category"], predictions, zero_division=0))

    wrong = private_df[private_df["category"] != predictions].copy()
    wrong["predicted"] = predictions[wrong.index.map(private_df.index.get_loc)]
    print("Wrong predictions:")
    print(wrong.to_string(index=False))


if __name__ == "__main__":
    main()