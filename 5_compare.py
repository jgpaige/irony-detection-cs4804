"""Combine everyone's results into the tables, plots, and analysis for the report.

Run after the approaches have run (any subset works):  python 5_compare.py
Writes to results/:
  results_table.md / results_table.tex   - all approaches + prompts, ready for the report
  llm_strategy_table.tex                 - LLM results averaged per prompt strategy
  macro_f1.png                           - macro-F1 of every run vs. majority baseline
  confusion_matrices.png                 - best run of each approach
  analysis.json                          - McNemar test + LLM-instability error overlap
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import binomtest

from src.evaluate import RESULTS_DIR

FAMILIES = ["logreg", "distilbert", "bertweet", "llm"]
FAMILY_LABEL = {"logreg": "TF-IDF + LogReg", "distilbert": "DistilBERT", "bertweet": "BERTweet", "llm": "LLM prompting"}
FAMILY_COLOR = {"logreg": "#257de0", "distilbert": "#f47230", "bertweet": "#00b894", "llm": "#f2a600"}
STRATEGY_LABEL = {"zero_shot": "zero-shot", "definition": "definition", "few_shot": "few-shot"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe", "#84b9f3", "#2370cd", "#0e3d7e"])


def family_of(run):
    return "llm" if run.startswith("llm_") else run


def display_name(run):
    if run.startswith("llm_"):
        strategy, wording = run[4:].rsplit("_v", 1)
        return f"LLM {STRATEGY_LABEL.get(strategy, strategy)} (wording {wording})"
    return FAMILY_LABEL.get(run, run)


def load_runs():
    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "*_metrics.json"))):
        m = json.load(open(path))
        run = m["run"]
        if run.startswith("smoke_") or family_of(run) not in FAMILIES:
            continue
        m["family"] = family_of(run)
        m["name"] = display_name(run)
        rows.append(m)
    if not rows:
        raise SystemExit("No results yet. Run 1_logreg.py / 2_distilbert.py / 3_bertweet.py / 4_llm_prompting.py first.")
    df = pd.DataFrame(rows)
    df["family_order"] = df["family"].map(FAMILIES.index)
    return df.sort_values(["family_order", "run"]).reset_index(drop=True)


def load_preds(run):
    return pd.read_csv(os.path.join(RESULTS_DIR, f"{run}_preds.csv"))


def write_tables(df):
    cols = ["accuracy", "macro_f1", "precision_irony", "recall_irony", "f1_irony", "compliance"]
    heads = ["Accuracy", "Macro-F1", "P (irony)", "R (irony)", "F1 (irony)", "Compliance"]
    best = df["macro_f1"].max()

    md = ["| Approach | " + " | ".join(heads) + " |", "|---" * (len(cols) + 1) + "|"]
    for _, r in df.iterrows():
        cells = [f"**{r[c]:.3f}**" if c == "macro_f1" and r[c] == best else f"{r[c]:.3f}" for c in cols]
        md.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    open(os.path.join(RESULTS_DIR, "results_table.md"), "w").write("\n".join(md) + "\n")

    tex = [r"\begin{table}[t]", r"\centering", r"\small",
           r"\caption{Test-set results for all approaches (best macro-F1 in bold).}",
           r"\label{tab:results}", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           "Approach & " + " & ".join(heads) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = [rf"\textbf{{{r[c]:.3f}}}" if c == "macro_f1" and r[c] == best else f"{r[c]:.3f}" for c in cols]
        tex.append(f"{r['name']} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(RESULTS_DIR, "results_table.tex"), "w").write("\n".join(tex) + "\n")

    llm = df[df["family"] == "llm"]
    if len(llm):
        agg = llm.groupby("strategy")[["accuracy", "macro_f1", "compliance"]].agg(["mean", "min", "max"])
        tex = [r"\begin{table}[t]", r"\centering", r"\small",
               r"\caption{LLM results per prompt strategy (mean over wordings, range in brackets).}",
               r"\label{tab:llm}", r"\begin{tabular}{lccc}", r"\toprule",
               r"Strategy & Accuracy & Macro-F1 & Compliance \\", r"\midrule"]
        for s in [s for s in STRATEGY_LABEL if s in agg.index]:
            cells = [f"{agg.loc[s, (c, 'mean')]:.3f} [{agg.loc[s, (c, 'min')]:.2f}--{agg.loc[s, (c, 'max')]:.2f}]"
                     for c in ["accuracy", "macro_f1", "compliance"]]
            tex.append(f"{STRATEGY_LABEL[s]} & " + " & ".join(cells) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        open(os.path.join(RESULTS_DIR, "llm_strategy_table.tex"), "w").write("\n".join(tex) + "\n")
    print("\n".join(md))


def majority_baseline_f1(df):
    labels = load_preds(df.iloc[0]["run"])["label"].to_numpy()
    majority = np.bincount(labels).argmax()
    share = (labels == majority).mean()
    f1_majority = 2 * share / (1 + share)  # precision=share, recall=1
    return f1_majority / 2  # the other class has F1 = 0


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)


def plot_macro_f1(df):
    d = df.iloc[::-1]  # first row on top
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(d) + 1.2))
    ax.barh(d["name"], d["macro_f1"], height=0.6, color=[FAMILY_COLOR[f] for f in d["family"]],
            edgecolor="white", linewidth=2)
    for y, v in enumerate(d["macro_f1"]):
        ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=8.5, color=TEXT)
    base = majority_baseline_f1(df)
    ax.axvline(base, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(base + 0.008, len(d) - 0.45, "majority-class baseline", fontsize=8, color=TEXT2, va="bottom")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 (test set)", color=TEXT2, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    present = [f for f in FAMILIES if f in set(df["family"])]
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in present]
    ax.legend(handles, [FAMILY_LABEL[f] for f in present], frameon=False, fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(present), labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "macro_f1.png"), dpi=200)
    plt.close(fig)


def plot_confusion(df):
    best = df.loc[df.groupby("family")["macro_f1"].idxmax()].sort_values("family_order")
    fig, axes = plt.subplots(1, len(best), figsize=(2.6 * len(best), 2.9), squeeze=False)
    for ax, (_, r) in zip(axes[0], best.iterrows()):
        cm = np.array(r["confusion_matrix"])
        ax.imshow(cm, cmap=BLUES, vmin=0, vmax=cm.sum(1).max())
        for i in range(2):
            for j in range(2):
                dark = cm[i, j] > 0.55 * cm.sum(1).max()
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                        color="white" if dark else TEXT)
        ax.set_xticks([0, 1], ["non-irony", "irony"])
        ax.set_yticks([0, 1], ["non-irony", "irony"])
        ax.set_xlabel("predicted", color=TEXT2, fontsize=8.5)
        ax.set_ylabel("true", color=TEXT2, fontsize=8.5)
        ax.set_title(r["name"], fontsize=9.5, color=TEXT)
        ax.tick_params(colors=TEXT2, labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"), dpi=200)
    plt.close(fig)


def mcnemar(run_a, run_b):
    a, b = load_preds(run_a), load_preds(run_b)
    correct_a = a["pred"] == a["label"]
    correct_b = b["pred"] == b["label"]
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"run_a": run_a, "run_b": run_b, "only_a_correct": only_a, "only_b_correct": only_b,
            "p_value": float(p), "significant_at_0.05": bool(p < 0.05)}


def instability_overlap(df):
    """Are the tweets the LLM flip-flops on also the ones the supervised models get wrong?"""
    path = os.path.join(RESULTS_DIR, "llm_stability_preds.csv")
    if not os.path.exists(path):
        return None
    stab = pd.read_csv(path)
    unstable = stab["unstable"].astype(bool).to_numpy()
    out = {"n_unstable": int(unstable.sum()), "n_stable": int((~unstable).sum()),
           "irony_share_unstable": float(stab.loc[unstable, "label"].mean()) if unstable.any() else None,
           "irony_share_stable": float(stab.loc[~unstable, "label"].mean()),
           "supervised_error_rates": {}}
    for run in df.loc[df["family"] != "llm", "run"]:
        p = load_preds(run)
        wrong = (p["pred"] != p["label"]).to_numpy()
        out["supervised_error_rates"][run] = {
            "error_on_unstable": float(wrong[unstable].mean()) if unstable.any() else None,
            "error_on_stable": float(wrong[~unstable].mean()),
        }
    return out


def main():
    df = load_runs()
    write_tables(df)
    plot_macro_f1(df)
    plot_confusion(df)

    analysis = {}
    top = df.sort_values("macro_f1", ascending=False)
    top_two = top.drop_duplicates("family").head(2)["run"].tolist()  # best two different approaches
    if len(top_two) == 2:
        analysis["mcnemar_best_two_approaches"] = mcnemar(*top_two)
    stab_path = os.path.join(RESULTS_DIR, "llm_stability.json")
    if os.path.exists(stab_path):
        analysis["llm_stability"] = json.load(open(stab_path))
    overlap = instability_overlap(df)
    if overlap:
        analysis["llm_instability_vs_supervised_errors"] = overlap
    json.dump(analysis, open(os.path.join(RESULTS_DIR, "analysis.json"), "w"), indent=2)

    print("\n" + json.dumps(analysis, indent=2))
    print("\nWrote results_table.md/.tex, macro_f1.png, confusion_matrices.png, analysis.json to results/")


if __name__ == "__main__":
    main()
