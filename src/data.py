"""Shared data loading for every approach.

Everyone loads the data through this file so all four approaches see the
exact same train / validation / test splits.
"""
from datasets import load_dataset

LABEL_NAMES = {0: "non_irony", 1: "irony"}


def load_irony():
    """Return {"train", "validation", "test"} -> pandas DataFrame with columns text, label."""
    ds = load_dataset("cardiffnlp/tweet_eval", "irony")
    return {split: ds[split].to_pandas() for split in ("train", "validation", "test")}


if __name__ == "__main__":
    data = load_irony()
    for split, df in data.items():
        counts = df["label"].value_counts().sort_index().to_dict()
        print(f"{split:<11} n={len(df):>5}  non_irony={counts.get(0, 0):>5}  irony={counts.get(1, 0):>5}")
    print("\nExample tweets:")
    print(data["train"].sample(5, random_state=0).to_string(index=False))
