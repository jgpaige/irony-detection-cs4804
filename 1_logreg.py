"""Approach 1: TF-IDF + Logistic Regression

Owner: ____________

Run:  python 1_logreg.py
"""
from src.data import load_irony
from src.evaluate import save_results


def main():
    data = load_irony()
    train, val, test = data["train"], data["validation"], data["test"]

    # TODO: train on `train`, tune on `val`
    # TODO: predict on `test` -> preds (list/array of 0 = non-irony, 1 = irony)

    preds = ...
    save_results("logreg", test["text"], test["label"], preds,
                 extra={"approach": "TF-IDF + Logistic Regression"})


if __name__ == "__main__":
    main()
