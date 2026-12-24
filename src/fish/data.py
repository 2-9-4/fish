"""Prepare a small byte- or GPT-2-BPE-tokenized corpus with held-out validation."""
import argparse
import json
from pathlib import Path
import urllib.request

import numpy as np

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def tokenizer(name):
    if name == "byte":
        return lambda text: list(text.encode("utf-8")), 256
    if name == "gpt2":
        try:
            import tiktoken
        except ImportError as exc:
            raise RuntimeError("GPT-2 tokenizer needs pip install -e '.[data]'") from exc
        enc = tiktoken.get_encoding("gpt2")
        return lambda text: enc.encode_ordinary(text), enc.n_vocab
    raise ValueError(f"unknown tokenizer {name}")


def prepare(dataset, output, tokenization="byte", max_docs=20000):
    output.mkdir(parents=True, exist_ok=True)
    encode, vocab_size = tokenizer(tokenization)
    if dataset == "tinyshakespeare":
        with urllib.request.urlopen(SHAKESPEARE_URL, timeout=60) as r:
            content = r.read().decode("utf-8")
        cut = int(len(content) * 0.9)
        texts = (content[:cut], content[cut:])
    elif dataset == "tinystories":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("TinyStories needs pip install -e '.[data]'") from exc
        if max_docs < 100:
            raise ValueError("max_docs must be >= 100")
        stream = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        train, val = [], []
        for i, item in enumerate(stream):
            if i >= max_docs:
                break
            (val if i % 20 == 0 else train).append(item["text"])
        texts = ("\n\n".join(train), "\n\n".join(val))
    else:
        raise ValueError("choose tinyshakespeare or tinystories")
    counts = []
    for split, text in zip(("train", "val"), texts):
        tokens = encode(text)
        if len(tokens) < 128:
            raise ValueError(f"{split} split too small")
        np.asarray(tokens, dtype=np.uint16).tofile(output / f"{split}.bin")
        counts.append(len(tokens))
    metadata = {"dataset": dataset, "tokenizer": tokenization, "vocab_size": vocab_size,
                "train_tokens": counts[0], "val_tokens": counts[1],
                "max_docs": max_docs if dataset == "tinystories" else None}
    (output / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["tinyshakespeare", "tinystories"], default="tinyshakespeare")
    p.add_argument("--out", type=Path, default=Path("data/tinyshakespeare"))
    p.add_argument("--tokenizer", choices=["byte", "gpt2"], default="byte")
    p.add_argument("--max-docs", type=int, default=20000)
    a = p.parse_args()
    prepare(a.dataset, a.out, a.tokenizer, a.max_docs)


if __name__ == "__main__":
    main()
