"""Approach 4: LLM prompting (zero-shot / few-shot / definition-based)

Owner: Joshua Paige

Three prompt strategies with two wordings measuring:
  - accuracy / macro-F1 per prompt
  - compliance: how often the model answers with a valid label
  - stability: how often the label stays the same when only the wording changes

Model: Qwen2.5-7B-Instruct in 4-bit

Run:
  python 4_llm_prompting.py --limit 20   # small test (about 1-2 min)
  python 4_llm_prompting.py              # full test set (about 30-60 min on a T4)

Finished prompts are skipped on rerun
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data import load_irony
from src.evaluate import RESULTS_DIR, save_results

SYSTEM = "You are an expert annotator of social media posts."
ANSWER_RULE = "Answer with exactly one word: ironic or literal."
DEFINITION = (
    "Irony is when the intended meaning of a statement differs from, and is often the "
    "opposite of, its literal meaning, for example praising something in order to criticize it."
)

# Two wordings per strategy: same meaning, different phrasing
PROMPTS = {
    "zero_shot": [
        "Is the following tweet ironic?\n" + ANSWER_RULE + "\n\nTweet: {tweet}",
        "Read this tweet and decide whether the author is being ironic. "
        "Reply with only one word, either ironic or literal.\n\nTweet: {tweet}",
    ],
    "definition": [
        DEFINITION + "\nUsing this definition, is the following tweet ironic?\n"
        + ANSWER_RULE + "\n\nTweet: {tweet}",
        "Definition: " + DEFINITION + "\nApply the definition above to this tweet. "
        "Reply with only one word, either ironic or literal.\n\nTweet: {tweet}",
    ],
    "few_shot": [
        "Classify each tweet as ironic or literal. " + ANSWER_RULE + "\n\n{examples}\n\nTweet: {tweet}\nLabel:",
        "Below are example tweets labeled for irony.\n\n{examples}\n\n"
        "Now label this tweet. Reply with only one word, either ironic or literal.\n"
        "Tweet: {tweet}\nLabel:",
    ],
}


def pick_few_shot(train, k, seed):
    """k balanced, short examples from the TRAIN split only"""
    short = train[train["text"].str.len() <= 120]
    half = k // 2
    picks = pd.concat([
        short[short["label"] == 1].sample(half, random_state=seed),
        short[short["label"] == 0].sample(k - half, random_state=seed),
    ]).sample(frac=1, random_state=seed)
    return "\n\n".join(
        f"Tweet: {t}\nLabel: {'ironic' if y == 1 else 'literal'}"
        for t, y in zip(picks["text"], picks["label"])
    )


def parse_label(output):
    """First 'ironic' / 'literal' / 'not ironic' anywhere in the answer. Nothing found = -1."""
    m = re.search(r"\b(not[\s-]+ironic|non[\s-]?ironic|literal|ironic)\b", output.lower())
    if m is None:
        return -1
    return 1 if m.group(1) == "ironic" else 0

def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16),
    )
    model.eval()

    # greedy decoding
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return tokenizer, model


@torch.no_grad()
def generate(tokenizer, model, user_prompts, batch_size, max_new_tokens=8):
    chats = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True)
        for p in user_prompts
    ]
    outputs = []
    for i in range(0, len(chats), batch_size):
        enc = tokenizer(chats[i:i + batch_size], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        outputs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {min(i + batch_size, len(chats))}/{len(chats)}", end="\r")
    print()
    return outputs


def fleiss_kappa(label_matrix):
    """Agreement across prompts, label_matrix (n_tweets, n_prompts) with values in {-1, 0, 1}."""
    n_raters = label_matrix.shape[1]
    counts = np.stack([(label_matrix == c).sum(1) for c in (-1, 0, 1)], axis=1)
    p_i = ((counts ** 2).sum(1) - n_raters) / (n_raters * (n_raters - 1))
    p_j = counts.sum(0) / counts.sum()
    p_e = (p_j ** 2).sum()
    return float((p_i.mean() - p_e) / (1 - p_e)) if p_e < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--k-shot", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test tweets (smoke test)")
    ap.add_argument("--overwrite", action="store_true", help="rerun prompts that already have results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = load_irony()
    test = data["test"] if args.limit is None else data["test"].head(args.limit)
    prefix = "llm" if args.limit is None else "smoke_llm"  # 5_compare.py ignores smoke_ runs
    examples = pick_few_shot(data["train"], args.k_shot, args.seed)

    tokenizer = model = None
    all_preds = {}
    for strategy, wordings in PROMPTS.items():
        for v, template in enumerate(wordings, start=1):
            run_name = f"{prefix}_{strategy}_v{v}"
            preds_path = os.path.join(RESULTS_DIR, f"{run_name}_preds.csv")
            if os.path.exists(preds_path) and not args.overwrite:
                print(f"[{run_name}] already done, loading saved predictions")
                all_preds[run_name] = pd.read_csv(preds_path)["pred"].to_numpy()
                continue
            if model is None:
                print(f"Loading {args.model} in 4-bit ...")
                tokenizer, model = load_model(args.model)

            print(f"[{run_name}] classifying {len(test)} tweets")
            prompts = [template.format(tweet=t, examples=examples) for t in test["text"]]
            raw = generate(tokenizer, model, prompts, args.batch_size)
            preds = np.array([parse_label(o) for o in raw])
            save_results(
                run_name, test["text"], test["label"], preds,
                extra={"approach": f"LLM ({strategy}, wording {v})", "model": args.model,
                       "strategy": strategy, "wording": v,
                       "k_shot": args.k_shot if strategy == "few_shot" else 0,
                       "prompt_template": template},
                extra_columns={"raw_output": raw},
            )
            all_preds[run_name] = preds

    # checking if label changes when only the prompt changes
    runs = list(all_preds)
    matrix = np.stack([all_preds[r] for r in runs], axis=1)
    unstable = ~(matrix == matrix[:, :1]).all(1)
    stability = {
        "model": args.model,
        "n_tweets": int(len(test)),
        "prompts": runs,
        "all_prompts_agree": float((~unstable).mean()),
        "fleiss_kappa_all_prompts": fleiss_kappa(matrix),
        "per_strategy": {},
    }
    for strategy in PROMPTS:
        sub = matrix[:, [i for i, r in enumerate(runs) if f"_{strategy}_v" in r]]
        stability["per_strategy"][strategy] = {
            "wordings_agree": float((sub == sub[:, :1]).all(1).mean()),
            "fleiss_kappa": fleiss_kappa(sub),
        }
    pd.DataFrame({"text": test["text"].values, "label": test["label"].values, "unstable": unstable,
                  **{r: all_preds[r] for r in runs}}).to_csv(
        os.path.join(RESULTS_DIR, f"{prefix}_stability_preds.csv"), index_label="idx")
    with open(os.path.join(RESULTS_DIR, f"{prefix}_stability.json"), "w") as fh:
        json.dump(stability, fh, indent=2)

    print(f"\nAll {len(runs)} prompts agree on {stability['all_prompts_agree']:.1%} of tweets "
          f"(Fleiss kappa = {stability['fleiss_kappa_all_prompts']:.3f})")
    for s, d in stability["per_strategy"].items():
        print(f"  {s:<11} wordings agree {d['wordings_agree']:.1%}  kappa={d['fleiss_kappa']:.3f}")


if __name__ == "__main__":
    main()