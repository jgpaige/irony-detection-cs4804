# Irony Detection in Tweets: Comparing NLP Approaches

Our final project compares four NLP approaches for detecting irony in tweets. All four use
the TweetEval irony dataset (Barbieri et al., 2020) and are scored on the same test set.

| # | Approach | File | Owner |
|---|---|---|---|
| 1 | TF-IDF + Logistic Regression | `1_logreg.py` | Harin Kellampalli |
| 2 | Fine-tuned DistilBERT | `2_distilbert.py` | Rushil Nagulapati |
| 3 | Fine-tuned BERTweet | `3_bertweet.py` | Anson Jiang |
| 4 | LLM prompting (zero-shot / few-shot / definition) | `4_llm_prompting.py` | Joshua Paige |

Put your name in the Owner column and on the `Owner:` line at the top of your file.

---

## How the project fits together

```
src/data.py        Loads the dataset. Everyone uses this, so we all get identical splits.
src/evaluate.py    Scores predictions. Everyone calls save_results(), so all numbers are comparable.
1_logreg.py        ┐
2_distilbert.py    │  One file per person. This is the only file you need to edit.
3_bertweet.py      │
4_llm_prompting.py ┘
5_compare.py       Reads everyone's results and makes the tables + plots for the report.
results/           Where every script writes its output.
```

The flow is: **your file → `save_results()` → `results/` → `5_compare.py` → report.**

---

## Rules (please read: if anyone breaks these, the comparison stops being fair)

1. **Only edit your own approach file.** Don't change `src/` or anyone else's file without
   telling the group.
2. **Load data only with `load_irony()`.** Don't download the dataset yourself or make your own
   split. It returns three pandas DataFrames, each with a `text` column and a `label` column:
   - `train` (2,862 tweets): fit your model on this.
   - `validation` (955 tweets): choose settings on this (learning rate, C, number of epochs, prompts).
   - `test` (784 tweets): predict on this **once**, at the end. Never tune anything by looking at test scores.
3. **Labels:** `0` = non-irony, `1` = irony. For the LLM, an answer that isn't a valid label
   is recorded as `-1`, and it counts as wrong.
4. **Finish with exactly this call** (it's already at the bottom of your file):
   ```python
   save_results(run_name, test["text"], test["label"], preds)
   ```
   `preds` must be a list or array with one prediction per test tweet, in the same order as `test`.
5. **Use these run names exactly**, because `5_compare.py` looks for them:
   `logreg`, `distilbert`, `bertweet`, and for the LLM `llm_<strategy>_v<wording>`
   (`llm_zero_shot_v1`, `llm_zero_shot_v2`, `llm_few_shot_v1`, ...).
6. **LLM few-shot examples come from `train` only.** Putting test tweets in a prompt is cheating.
7. **Set a random seed** (e.g. `42`) so you get the same numbers if you rerun.
8. **Commit your `results/` files** when you're done. The report is built from them.

---

## Running it on your own computer

### 1. One-time setup

You need Python 3.10 or newer. Check with `python --version`.

```bash
git clone <repo-url>
cd irony-detection

python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Activate the venv in every new terminal before running anything. Your prompt shows `(.venv)` when it's on.

### 2. Check that it works

Run this from the project folder:

```bash
python src/data.py
```

It should print the size of each split and a few example tweets. The first run downloads
the dataset, which takes a few seconds. After that it's cached.

### 3. Run your approach

```bash
python 1_logreg.py        # replace with your file
```

Always run scripts **from the project folder** (the one containing this README), not from
inside `src/`. Otherwise `from src... import` fails.

When it finishes, a summary line like this prints:

```
[logreg] accuracy=0.68  macro_f1=0.67  P(irony)=0.61  R(irony)=0.70
```

It also writes two files to `results/`: `<run_name>_metrics.json` and `<run_name>_preds.csv`.

### 4. Build the comparison

After any results exist:

```bash
python 5_compare.py
```

It works with whatever results are there so far, so you can run it before everyone finishes.

---

## Do I need a GPU?

| Approach | Laptop CPU | NVIDIA GPU |
|---|---|---|
| 1. Logistic Regression | under a minute | not needed |
| 2. DistilBERT | roughly 20–40 min | about 5 min |
| 3. BERTweet | roughly 30–60 min | about 10 min |
| 4. LLM (7–8B model) | too slow, don't try | 30–60 min, needs about 8 GB+ of VRAM in 4-bit |

If you have an NVIDIA GPU, install the CUDA version of PyTorch **before** running
`pip install -r requirements.txt`. Get the exact command at https://pytorch.org/get-started/locally/.
Check it with:

```bash
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

Macs: DistilBERT and BERTweet will run on CPU. `bitsandbytes` (4-bit LLM loading) needs an NVIDIA GPU.

### No GPU? Use Google Colab (free)

Colab is Google's free hosted Jupyter notebook, and it comes with a GPU. Go to https://colab.research.google.com,
create a new notebook, set **Runtime → Change runtime type → T4 GPU**, and run these in cells:

```
!git clone <repo-url>
%cd irony-detection
!pip install -q -r requirements.txt
!python 2_distilbert.py
```

Colab deletes its files when the session ends. Download your `results/` files
(folder icon on the left) or push them to the repo before you close the tab.

---

## LLM notes (approach 4)

- **Llama 3.1 is gated** on Hugging Face, and access approval can take hours. Use
  `Qwen/Qwen2.5-7B-Instruct`, which needs no approval, and update the model name in the report.
- Load it in 4-bit with `bitsandbytes` so it fits on an 8–16 GB GPU.
- Use greedy decoding (`do_sample=False`) so results are reproducible. Ask for a one-word answer
  ("ironic" or "literal") so the output is easy to parse.
- Test on 20 tweets first (`test.head(20)`) before running all 784.

---

## Output of `5_compare.py` (for the report)

All of these are written to `results/`:

| File | Use it for |
|---|---|
| `results_table.tex` | Main results table. Paste into the report; needs `\usepackage{booktabs}` |
| `results_table.md` | Same table, readable on GitHub |
| `llm_strategy_table.tex` | LLM results per prompt strategy |
| `macro_f1.png` | Bar chart of every approach vs. the majority-class baseline |
| `confusion_matrices.png` | Best run of each approach |
| `analysis.json` | McNemar test: is the gap between the top two approaches real or noise? |

---

## Git workflow

```bash
git pull                                   # get everyone's latest work first
# ...edit your file, run it...
git add 1_logreg.py results/logreg_*       # your file + your results only
git commit -m "Logistic regression results"
git pull --rebase && git push
```

Each person only touches their own file and their own results, so there should be no merge conflicts.

---

## Submission (due Dec 2, noon)

One person submits a zip on Canvas containing:
- this repo (code + `results/`)
- the final report: PDF **and** the LaTeX source
