"""Data of the fixed-KL task's behaviour measures (plans/archive/2026-12-03-fixed-kl-and-task-behaviour.md, step 5), made once
on the laptop with the Qwen3 tokenizer (Qwen3-0.6B, Qwen3-1.7B and Qwen3-1.7B-Base share it) and shipped to machines:

    python scripts/prepare_behaviour_data.py            -> data/behaviour/

- ``wikitext103-test-c256.npy``: the second text. WikiText-103 (raw) test split, lines joined as they are, tokenized
  without special tokens and cut into contexts of 256 tokens (at most 1,000). No arm trained on it (they trained on
  OpenWebText).
- ``arc_easy.json``: ARC-Easy test, every question. lm-evaluation-harness's format: "Question: <q>\\nAnswer:" and
  each choice as " <choice>"; accuracy by the summed log-probability of the choice's tokens.
- ``hellaswag.json``: HellaSwag validation, 1,000 rows drawn with seed 0; the harness's preprocessing; accuracy by
  the log-probability divided by the ending's length in characters (``acc_norm``).
- ``mmlu.json``: MMLU test (all 57 subjects), 1,000 rows drawn with seed 0; zero-shot in the harness's format; the
  answer is the letter among " A" to " D" with the highest log-probability at the last position.
- ``ioi.json``, ``mcqa.json``: MIB's rows (IOI's test split; MCQA's three splits, 210 rows, as nothing is chosen on
  them here and its test split alone has 50) as ``lsae.experiments.circuits.examples`` keeps them (clean prompt,
  counterfactual prompt, correct token, incorrect token).
- ``manifest.json``: counts and the sha256 of every file.
"""

import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

OUT = Path("data/behaviour")
TOKENIZER = "Qwen/Qwen3-0.6B"
SEED = 0


def ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False).input_ids


def hellaswag_preprocess(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def main() -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from lsae.experiments import circuits

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"tokenizer": TOKENIZER, "seed": SEED}

    wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    stream = np.array(ids(tok, "".join(wiki["text"])), dtype=np.uint32)
    n = min(1000, len(stream) // 256)
    np.save(OUT / "wikitext103-test-c256.npy", stream[:n * 256].reshape(n, 256))
    manifest["wikitext103"] = {"contexts": n, "tokens_in_split": int(len(stream))}

    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    rows = []
    for x in arc:
        rows.append({"context": ids(tok, f"Question: {x['question']}\nAnswer:"),
                     "choices": [ids(tok, f" {c}") for c in x["choices"]["text"]],
                     "chars": [len(f" {c}") for c in x["choices"]["text"]],
                     "label": x["choices"]["label"].index(x["answerKey"])})
    (OUT / "arc_easy.json").write_text(json.dumps(rows))
    manifest["arc_easy"] = {"rows": len(rows), "chance": float(np.mean([1 / len(r["choices"]) for r in rows]))}

    hs = load_dataset("Rowan/hellaswag", split="validation")
    picked = sorted(random.Random(SEED).sample(range(len(hs)), 1000))
    rows = []
    for i in picked:
        x = hs[i]
        query = hellaswag_preprocess(x["activity_label"] + ": " + x["ctx_a"] + " " + x["ctx_b"].capitalize())
        endings = [hellaswag_preprocess(e) for e in x["endings"]]
        rows.append({"context": ids(tok, query), "choices": [ids(tok, " " + e) for e in endings],
                     "chars": [len(" " + e) for e in endings], "label": int(x["label"])})
    (OUT / "hellaswag.json").write_text(json.dumps(rows))
    manifest["hellaswag"] = {"rows": len(rows), "chance": 0.25}

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    picked = sorted(random.Random(SEED).sample(range(len(mmlu)), 1000))
    letters = [ids(tok, f" {letter}") for letter in "ABCD"]
    assert all(len(x) == 1 for x in letters), letters
    rows = []
    for i in picked:
        x = mmlu[i]
        subject = x["subject"].replace("_", " ")
        prompt = (f"The following are multiple choice questions (with answers) about {subject}.\n\n{x['question'].strip()}\n"
                  + "".join(f"{letter}. {c}\n" for letter, c in zip("ABCD", x["choices"])) + "Answer:")
        rows.append({"context": ids(tok, prompt), "label": int(x["answer"]), "subject": x["subject"]})
    (OUT / "mmlu.json").write_text(json.dumps({"letters": [x[0] for x in letters], "rows": rows}))
    manifest["mmlu"] = {"rows": len(rows), "chance": 0.25, "subjects": len({r["subject"] for r in rows})}

    for task, splits in (("ioi", ("test",)), ("mcqa", ("train", "validation", "test"))):
        kept = [row for split in splits for row in circuits.load_examples(task, split, tok)]
        (OUT / f"{task}.json").write_text(json.dumps(kept))
        manifest[task] = {"rows": len(kept), "splits": list(splits)}

    manifest["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=2))


if __name__ == "__main__":
    main()
