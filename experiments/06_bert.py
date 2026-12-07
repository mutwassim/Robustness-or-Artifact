"""Experiment 6 - BERT-base per-class robustness (GPU; run on Colab).

Same host-disjoint split, same attack code and same per-class metrics as
experiment 03, for a fine-tuned bert-base-uncased (the research notebook's
settings: 1 epoch, lr 2e-5, batch 32, max length 64).

    pip install torch transformers accelerate
    python 06_bert.py              # full run: ~25 min on a T4, ~30-45 min on an RTX 3050 laptop GPU
    python 06_bert.py --quick      # 20k training URLs, for a smoke test
"""
import argparse
import random

import numpy as np

from common import MAIN_SEED, Timer, load_urls, metrics, save, split
from attacks import DEPTHS, FAMILIES, IDENTITY, host_only, mutate_url  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--view", choices=["original", "host_only"], default="original")
    args = ap.parse_args()

    import torch
    if torch.cuda.is_available():
        print(f"Training on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no CUDA GPU visible to PyTorch; training on CPU will take many hours.\n"
              "Install the CUDA build of PyTorch (see experiments/README.md).")
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)

    df = load_urls()
    train, _, test = split(df, MAIN_SEED)
    if args.quick:
        train = train.sample(20_000, random_state=MAIN_SEED)
    view = (lambda s: s) if args.view == "original" else (lambda s: s.map(host_only))

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")

    class DS(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.enc = tok(list(texts), truncation=True, max_length=64)
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = int(self.labels[i])
            return item

    model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="bert_out", num_train_epochs=1, learning_rate=2e-5,
                               per_device_train_batch_size=32, per_device_eval_batch_size=256,
                               fp16=torch.cuda.is_available(), save_strategy="no",
                               report_to="none", seed=MAIN_SEED),
        train_dataset=DS(view(train["URL"]), train["label"].to_numpy()),
        data_collator=DataCollatorWithPadding(tok),
    )
    with Timer("Fine-tuning BERT"):
        trainer.train()

    y = test["label"].to_numpy()

    def predict(urls):
        logits = trainer.predict(DS(view(urls), y)).predictions
        return np.asarray(logits).argmax(1)

    rng = random.Random(MAIN_SEED)
    rows = [{"family": "clean", "depth": 0, **metrics(y, predict(test["URL"]))}]
    for fam in FAMILIES:
        for d in DEPTHS:
            with Timer(f"{fam} d{d}"):
                urls = test["URL"].map(lambda u: mutate_url(u, fam, d, rng))
                rows.append({"family": fam, "depth": d, "identity": IDENTITY[fam], **metrics(y, predict(urls))})
    urls = test["URL"].map(lambda u: mutate_url(u, "template", 1, rng))
    rows.append({"family": "template", "depth": 1, "identity": "preserving", **metrics(y, predict(urls))})

    save(f"06_bert_{args.view}" + ("_quick" if args.quick else ""),
         {"view": args.view, "train_n": int(len(train)), "rows": rows,
          "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    for r in rows:
        print(f"  {r['family']:9s} d{r['depth']} acc={r['accuracy']} phR={r['phish_recall']} bA={r['benign_acc']}")


if __name__ == "__main__":
    main()
