import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
torch.set_num_threads(3)
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


def location(name):
    root = os.getenv("MODEL_ROOT")
    return str(Path(root, name.split("/")[-1])) if root else name


@lru_cache(maxsize=1)
def language_model():
    name = location(QWEN)
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    return tok, model


@torch.inference_mode()
def generate(messages, limit, batch_size=8):
    tok, model = language_model()
    results = []
    for start in range(0, len(messages), batch_size):
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": s}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in messages[start : start + batch_size]
        ]
        inputs = tok(chats, padding=True, return_tensors="pt", add_special_tokens=False)
        ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=limit,
            pad_token_id=tok.pad_token_id
        )
        results.extend(
            tok.batch_decode(
                ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
        )
    return results


@torch.inference_mode()
def choose(messages, options, batch_size=8):
    """Greedy decoding constrained to one label token."""
    tok, model = language_model()
    labels = [tok.encode(s, add_special_tokens=False) for s in options]
    assert all(len(l) == 1 for l in labels)
    out = []
    for start in range(0, len(messages), batch_size):
        chats = [
            tok.apply_chat_template(
                [{"role": "user", "content": s}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in messages[start : start + batch_size]
        ]
        x = tok(chats, padding=True, return_tensors="pt", add_special_tokens=False)
        scores = model(**x, logits_to_keep=1).logits[:, -1, [l[0] for l in labels]]
        out.extend(options[i] for i in scores.argmax(1).tolist())
    return out
