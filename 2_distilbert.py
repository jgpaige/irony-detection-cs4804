"""Approach 2: fine-tuned DistilBERT

Owner: ____________

Run:  python 2_distilbert.py
"""
from src.data import load_irony
from src.evaluate import save_results


def main():
    data = load_irony()
    train, val, test = data["train"], data["validation"], data["test"]

    # TODO: train on `train`, tune on `val`
    # TODO: predict on `test` -> preds (list/array of 0 = non-irony, 1 = irony)

    preds = ...
    save_results("distilbert", test["text"], test["label"], preds,
                 extra={"approach": "fine-tuned DistilBERT"})


if __name__ == "__main__":
    main()
