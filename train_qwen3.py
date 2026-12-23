#!/usr/bin/env python
"""Train the LoRA adapter. STAGE=1 trains the main mix, STAGE=2 polishes it."""

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import dataclasses
import glob
import json
import os
import re
import time
import torch
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, login, snapshot_download
from transformers import DataCollatorForSeq2Seq, TrainerCallback
from trl import SFTConfig, SFTTrainer

if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"])

STAGE = int(os.environ.get("STAGE", "1"))
assert STAGE in (1, 2)
# defaults to wherever build_dataset.py put it
DATASET_REPO = (
    os.environ.get("DATASET_REPO") or os.environ.get("HF_OUTPUT_REPO") or "./qwen3_human_agent_mix"
)
HUB_PREFIX = os.environ.get("HUB_PREFIX", "YOUR_USERNAME/qwen3-1.7b-agent-chat-lora")
BASE_MODEL = "unsloth/Qwen3-1.7B"
MAX_LEN = 4096

MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))
TIMING = MAX_STEPS > 0
PUSH = (
    os.environ.get("PUSH", "1") == "1"
    and not TIMING
    and not HUB_PREFIX.startswith("YOUR_USERNAME/")
)
RESUME = os.environ.get("RESUME", "0") == "1"
COLLATOR = os.environ.get("COLLATOR", "seq2seq")
MAX_HOURS = float(os.environ.get("MAX_HOURS", "10.5"))
EVAL_ROWS = int(os.environ.get("EVAL_ROWS", "800"))
SANITY = os.environ.get("SANITY", "1") == "1"

STAGES = {
    1: dict(
        train="stage1_train",
        eval="stage1_eval",
        lr=1.5e-4,
        epochs=1,
        eval_steps=1000,
        save_steps=int(os.environ.get("SAVE_STEPS", "400")),
        out="./out-stage1",
        final="qwen3-1.7b-stage1-lora",
        hub=f"{HUB_PREFIX}-stage1",
    ),
    2: dict(
        train="stage2_polish",
        eval="stage2_eval",
        lr=3e-5,
        epochs=int(os.environ.get("S2_EPOCHS", "1")),
        eval_steps=250,
        save_steps=int(os.environ.get("SAVE_STEPS", "250")),
        out="./out-stage2",
        final="qwen3-1.7b-final-lora",
        hub=f"{HUB_PREFIX}-stage2",
    ),
}
CFG = STAGES[STAGE]
STAGE1_ADAPTER = os.environ.get("STAGE1_ADAPTER", STAGES[1]["final"])

local_rank = int(os.environ.get("LOCAL_RANK", 0))
world = int(os.environ.get("WORLD_SIZE", 1))
is_main = local_rank == 0
grad_accum = max(1, 16 // world)


def log(*a):
    if is_main:
        print(*a, flush=True)


_ASST = "<|im_start|>assistant\n"
_THINK = "<think>\n\n</think>\n\n"


def align_think(text: str) -> str:
    return re.sub(re.escape(_ASST) + r"(?!<think>)", lambda _: _ASST + _THINK, text)


load_kw = dict(
    max_seq_length=MAX_LEN, dtype=torch.float16, load_in_4bit=False, device_map={"": local_rank}
)

if STAGE == 1:
    model, tokenizer = FastLanguageModel.from_pretrained(model_name=BASE_MODEL, **load_kw)
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=64,
        lora_dropout=0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
else:
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=STAGE1_ADAPTER, use_gradient_checkpointing="unsloth", **load_kw
        )
    except TypeError:
        model, tokenizer = FastLanguageModel.from_pretrained(model_name=STAGE1_ADAPTER, **load_kw)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) == 0:
        from peft import PeftModel

        base, tokenizer = FastLanguageModel.from_pretrained(model_name=BASE_MODEL, **load_kw)
        model = PeftModel.from_pretrained(base, STAGE1_ADAPTER, is_trainable=True)
    try:
        FastLanguageModel.for_training(model)
    except Exception:
        pass

n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
dtypes = {p.dtype for p in model.parameters() if p.requires_grad}
log(
    f"[stage {STAGE}] trainable: {n_train / 1e6:.1f}M | dtypes: {dtypes} | world={world} grad_accum={grad_accum}"
)
assert n_train > 0 and dtypes == {torch.float32}


def load_split(name: str):
    ds = (
        load_from_disk(DATASET_REPO)[name]
        if os.path.isdir(DATASET_REPO)
        else load_dataset(DATASET_REPO, split=name)
    )
    return ds.remove_columns([c for c in ds.column_names if c not in {"text", "mask_turns"}])


train_ds = load_split(CFG["train"])
eval_ds = load_split(CFG["eval"]).shuffle(seed=3407)
eval_ds = eval_ds.select(range(min(EVAL_ROWS, len(eval_ds))))
train_mask_turns = list(train_ds["mask_turns"])
eval_mask_turns = list(eval_ds["mask_turns"])
train_ds = train_ds.remove_columns(["mask_turns"]).map(lambda r: {"text": align_think(r["text"])})
eval_ds = eval_ds.remove_columns(["mask_turns"]).map(lambda r: {"text": align_think(r["text"])})

sft_fields = {f.name for f in dataclasses.fields(SFTConfig)}
extra = {"warmup_ratio": 0.03} if "warmup_ratio" in sft_fields else {"warmup_steps": 0.03}

args = SFTConfig(
    output_dir=CFG["out"],
    max_length=MAX_LEN,
    dataset_text_field="text",
    dataset_num_proc=4,
    packing=False,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=grad_accum,
    per_device_eval_batch_size=1,
    learning_rate=CFG["lr"],
    lr_scheduler_type="cosine",
    num_train_epochs=CFG["epochs"],
    max_steps=MAX_STEPS,
    fp16=True,
    bf16=False,
    optim="adamw_8bit",
    weight_decay=0.01,
    max_grad_norm=1.0,
    logging_steps=5 if TIMING else 25,
    disable_tqdm=True,
    eval_strategy="no" if TIMING else "steps",
    eval_steps=CFG["eval_steps"],
    save_strategy="no" if TIMING else "steps",
    save_steps=CFG["save_steps"],
    save_total_limit=2,
    push_to_hub=PUSH,
    hub_model_id=CFG["hub"] if PUSH else None,
    hub_private_repo=True,
    hub_strategy="checkpoint",
    ddp_find_unused_parameters=False,
    report_to="none",
    seed=3407,
    **extra,
)

collator = DataCollatorForSeq2Seq(tokenizer=tokenizer) if COLLATOR == "seq2seq" else None
trainer_kw = dict(
    model=model, processing_class=tokenizer, train_dataset=train_ds, eval_dataset=eval_ds, args=args
)
if collator is not None:
    trainer_kw["data_collator"] = collator
trainer = SFTTrainer(**trainer_kw)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n<think>\n\n</think>\n\n",
)

asst_header_ids = tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
user_header_ids = tokenizer("<|im_start|>user\n", add_special_tokens=False).input_ids


def _find_starts(ids, pat):
    plen = len(pat)
    return [i for i in range(len(ids) - plen + 1) if ids[i : i + plen] == pat]


def _mask_with_list(mask_list):
    def _fn(ex, idx):
        mturns = mask_list[idx]
        if not mturns or "labels" not in ex:
            return ex
        ids, labels = ex["input_ids"], list(ex["labels"])
        a_starts, u_starts = _find_starts(ids, asst_header_ids), _find_starts(ids, user_header_ids)
        for turn_i in mturns:
            if turn_i < len(a_starts):
                s = a_starts[turn_i]
                nb = [u for u in u_starts if u > s] + [a for a in a_starts if a > s]
                e = min(nb) if nb else len(labels)
                for j in range(s, e):
                    labels[j] = -100
        ex["labels"] = labels
        return ex

    return _fn


assert len(trainer.train_dataset) == len(train_mask_turns)
sample_masked_idx = next((i for i, mt in enumerate(train_mask_turns[:3000]) if mt), None)
trainer.train_dataset = trainer.train_dataset.map(
    _mask_with_list(train_mask_turns), with_indices=True
)
if trainer.eval_dataset is not None:
    assert len(trainer.eval_dataset) == len(eval_mask_turns)
    trainer.eval_dataset = trainer.eval_dataset.map(
        _mask_with_list(eval_mask_turns), with_indices=True
    )


class TimeLimit(TrainerCallback):
    def __init__(self, hours: float):
        self.deadline = time.time() + hours * 3600

    def on_step_end(self, args, state, control, **kw):
        stop = time.time() > self.deadline
        if args.parallel_mode.value == "distributed":
            import torch.distributed as dist

            t = torch.tensor([int(stop)], device=args.device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            stop = bool(t.item())
        if stop:
            control.should_save = control.should_training_stop = True
        return control


if not TIMING:
    trainer.add_callback(TimeLimit(hours=MAX_HOURS))


def sanity_check(tr, tok, n_scan: int = 3000) -> None:
    ids = {
        t: tok.convert_tokens_to_ids(t) for t in ("<tool_call>", "<tool_response>", "<|im_end|>")
    }
    ds, picked = tr.train_dataset, {}
    for i in range(min(n_scan, len(ds))):
        trained = [t for t in ds[i]["labels"] if t != -100]
        picked.setdefault("tool_turn" if ids["<tool_call>"] in trained else "plain_chat", i)
        if len(picked) == 2:
            break
    if sample_masked_idx is not None:
        picked["masked_prose_tool"] = sample_masked_idx
    for key, i in picked.items():
        ex = ds[i]
        trained = [t for t in ex["labels"] if t != -100]
        frac = len(trained) / max(1, len(ex["input_ids"]))
        print(
            f"\n===== sanity [{key}] row {i}: {len(trained)}/{len(ex['input_ids'])} ({frac:.0%}) ====="
        )
        print(tok.decode(trained)[:900])
        assert (
            0.01 < frac < 0.98
            and ids["<tool_response>"] not in trained
            and ids["<|im_end|>"] in trained
        )
    ev = tr.eval_dataset
    if ev is not None:
        ex = ev[0]
        print(
            "eval labels OK"
            if ("labels" in ex and not all(t == -100 for t in ex["labels"]))
            else "!! eval unmasked"
        )


if SANITY and is_main:
    sanity_check(trainer, tokenizer)


def _step(d: str) -> int:
    try:
        need = ("optimizer.pt", "scheduler.pt", "adapter_model.safetensors")
        if not all(os.path.isfile(os.path.join(d, f)) for f in need):
            return -1
        with open(os.path.join(d, "trainer_state.json")) as fh:
            return int(json.load(fh)["global_step"])
    except (OSError, KeyError, ValueError):
        return -1


def find_resume() -> str:
    dl = CFG["out"].rstrip("/") + "-resume"
    with trainer.args.main_process_first(desc="resume download"):
        if is_main:
            try:
                snapshot_download(CFG["hub"], allow_patterns=["last-checkpoint/*"], local_dir=dl)
            except Exception as e:
                print(f"hub checkpoint download failed: {e}")
    cands = glob.glob(f"{CFG['out']}/checkpoint-*") + [f"{dl}/last-checkpoint"]
    best = max(cands, key=_step)
    if _step(best) < 0:
        raise RuntimeError(
            "RESUME=1 but no complete checkpoint found; refusing to overwrite hub copy."
        )
    return best


resume_path = find_resume() if RESUME else None
log(f"resume from: {resume_path}")
result = trainer.train(resume_from_checkpoint=resume_path)

if TIMING:
    if os.environ.get("SAVE_TEST") == "1" and is_main:
        model.save_pretrained("qwen3-50-test")
        tokenizer.save_pretrained("qwen3-50-test")
    m = result.metrics
    ps = m["train_runtime"] / MAX_STEPS
    ts = (len(train_ds) * CFG["epochs"]) // (2 * grad_accum * world)
    log(f"TIMING: {ps:.1f}s/step | total ~{ts:,} steps -> est {ts * ps / 3600:.1f}h")
else:
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        trainer.save_model()
        model.save_pretrained(CFG["final"])
        tokenizer.save_pretrained(CFG["final"])
        if PUSH:
            trainer.push_to_hub()
            if trainer.state.global_step >= trainer.state.max_steps:
                HfApi().upload_file(
                    path_or_fileobj=json.dumps(
                        {
                            "global_step": trainer.state.global_step,
                            "max_steps": trainer.state.max_steps,
                        }
                    ).encode("utf-8"),
                    path_in_repo="last-checkpoint/trainer_state.json",
                    repo_id=CFG["hub"],
                    repo_type="model",
                )
    trainer.accelerator.wait_for_everyone()
