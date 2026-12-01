"""Shared scoring so every approach reports numbers the same way.

Every approach calls save_results(...) once per run. That writes:
  results/<run_name>_metrics.json   - accuracy, macro-F1, precision/recall/F1 per class
  results/<run_name>_preds.csv      - one row per test tweet (text, label, pred)
5_compare.py reads these files to build the combined table and plots.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def compute_metrics(y_true, y_pred):
    """y_pred may contain -1 (an LLM answer that was not a valid label); it counts as wrong."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f.mean()),
        "precision_irony": float(p[1]),
        "recall_irony": float(r[1]),
        "f1_irony": float(f[1]),
        "precision_non_irony": float(p[0]),
        "recall_non_irony": float(r[0]),
        "f1_non_irony": float(f[0]),
        "compliance": float(np.isin(y_pred, [0, 1]).mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "n": int(len(y_true)),
    }


def save_results(run_name, texts, y_true, y_pred, extra=None, extra_columns=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = compute_metrics(y_true, y_pred)
    metrics["run"] = run_name
    if extra:
        metrics.update(extra)

    with open(os.path.join(RESULTS_DIR, f"{run_name}_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    preds = pd.DataFrame({"text": list(texts), "label": list(y_true), "pred": list(y_pred)})
    for col, values in (extra_columns or {}).items():
        preds[col] = list(values)
    preds.index.name = "idx"
    preds.to_csv(os.path.join(RESULTS_DIR, f"{run_name}_preds.csv"))

    print(
        f"[{run_name}] accuracy={metrics['accuracy']:.3f}  macro_f1={metrics['macro_f1']:.3f}  "
        f"P(irony)={metrics['precision_irony']:.3f}  R(irony)={metrics['recall_irony']:.3f}"
        + (f"  compliance={metrics['compliance']:.3f}" if metrics["compliance"] < 1 else "")
    )
    return metrics
