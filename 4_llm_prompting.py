"""Approach 4: LLM prompting (zero-shot / few-shot / definition-based)

Owner: ____________

Save one result per prompt so 5_compare.py can compare them, named
llm_<strategy>_v<wording>, e.g. llm_zero_shot_v1, llm_few_shot_v2.
Few-shot examples must come from `train` only, never `test`.

Run:  python 4_llm_prompting.py
"""
from src.data import load_irony
from src.evaluate import save_results

PROMPTS = {
    "zero_shot": ["TODO wording 1", "TODO wording 2"],
    "few_shot": ["TODO wording 1", "TODO wording 2"],
    "definition": ["TODO wording 1", "TODO wording 2"],
}


def main():
    data = load_irony()
    train, test = data["train"], data["test"]

    for strategy, wordings in PROMPTS.items():
        for v, prompt in enumerate(wordings, start=1):
            # TODO: ask the LLM about each test tweet using `prompt`
            # TODO: parse answers -> preds (0 = non-irony, 1 = irony, -1 = invalid answer)
            preds = ...
            save_results(f"llm_{strategy}_v{v}", test["text"], test["label"], preds,
                         extra={"approach": f"LLM {strategy}", "strategy": strategy, "wording": v})


if __name__ == "__main__":
    main()
