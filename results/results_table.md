| Approach | Accuracy | Macro-F1 | P (irony) | R (irony) | F1 (irony) | Compliance |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.629 | 0.615 | 0.531 | 0.550 | 0.540 | 1.000 |
| DistilBERT | 0.668 | 0.665 | 0.565 | 0.711 | 0.630 | 1.000 |
| BERTweet | 0.820 | **0.819** | 0.705 | 0.939 | 0.806 | 1.000 |
| LLM definition (wording 1) | 0.795 | 0.786 | 0.737 | 0.749 | 0.743 | 1.000 |
| LLM definition (wording 2) | 0.467 | 0.412 | 0.425 | 0.974 | 0.592 | 1.000 |
| LLM few-shot (wording 1) | 0.583 | 0.581 | 0.498 | 0.945 | 0.653 | 0.966 |
| LLM few-shot (wording 2) | 0.519 | 0.487 | 0.453 | 0.981 | 0.619 | 0.991 |
| LLM zero-shot (wording 1) | 0.740 | 0.729 | 0.675 | 0.669 | 0.672 | 0.997 |
| LLM zero-shot (wording 2) | 0.657 | 0.656 | 0.541 | 0.897 | 0.675 | 1.000 |
