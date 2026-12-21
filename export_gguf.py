#!/usr/bin/env python
"""Export the final adapter to GGUF and check the files."""

import glob
import os
import subprocess
import sys
import time

VERIFY_ONLY = os.environ.get("VERIFY_ONLY") == "1"
FINAL_ADAPTER = os.environ.get("FINAL_ADAPTER", "qwen3-1.7b-final-lora")
OUT_DIR = os.environ.get("OUT_DIR", "qwen3-1.7b-agent-gguf")
QUANTS = ["q8_0", "q4_k_m"]

if os.environ.get("HF_TOKEN"):
    from huggingface_hub import login

    login(token=os.environ["HF_TOKEN"])

START_TIME = time.time()
if not VERIFY_ONLY:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=FINAL_ADAPTER, max_seq_length=4096, load_in_4bit=False
    )
    try:
        model.save_pretrained_gguf(OUT_DIR, tokenizer, quantization_method=QUANTS)
    except TypeError:
        for q in QUANTS:
            model.save_pretrained_gguf(OUT_DIR, tokenizer, quantization_method=q)
else:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(FINAL_ADAPTER)

cands = []
for pat in (f"{OUT_DIR}/**/*.gguf", f"{OUT_DIR}_gguf/**/*.gguf", f"{OUT_DIR}*/*.gguf", "*.gguf"):
    cands += glob.glob(pat, recursive=True)
cands = sorted(
    {os.path.abspath(p) for p in cands if VERIFY_ONLY or os.path.getmtime(p) >= START_TIME - 5}
)
found = {
    q: [p for p in cands if q in os.path.basename(p).lower().replace("-", "_")] for q in QUANTS
}

try:
    from gguf import GGUFReader
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    from gguf import GGUFReader


def read_string(r, k):
    f = r.fields.get(k)
    return None if f is None else bytes(f.parts[f.data[0]]).decode("utf-8")


def read_int(r, k):
    f = r.fields.get(k)
    return None if f is None else int(f.parts[f.data[0]][0])


def read_token(r, i):
    f = r.fields["tokenizer.ggml.tokens"]
    return bytes(f.parts[f.data[i]]).decode("utf-8")


def verify(path):
    r, ok = GGUFReader(path), True
    tpl = read_string(r, "tokenizer.chat_template")
    ok &= bool(tpl) and all(
        x in tpl for x in ("<tool_call>", "<tools>", "<think>", "enable_thinking", "tool_response")
    )
    hf_tpl = tokenizer.chat_template if isinstance(tokenizer.chat_template, str) else None
    ok &= bool(hf_tpl) and bool(tpl) and hf_tpl.strip() == tpl.strip()
    ok &= read_int(r, "tokenizer.ggml.eos_token_id") == tokenizer.convert_tokens_to_ids(
        "<|im_end|>"
    )
    for tok in (
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "<think>",
        "</think>",
        "<|im_start|>",
        "<|im_end|>",
    ):
        tid = tokenizer.convert_tokens_to_ids(tok)
        ok &= read_token(r, tid) == tok
    print(
        f"{os.path.basename(path)}: {'OK' if ok else 'CHECK'} ({os.path.getsize(path) / 1e9:.2f} GB)"
    )
    return ok


results = {p: verify(p) for v in found.values() for p in v}
print("SUMMARY:", results)
missing = [q for q in QUANTS if not found[q]]
if missing:
    print("MISSING quants:", missing)
if missing or not all(results.values()):
    sys.exit(1)
