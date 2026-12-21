"""Combine all sources into the stage 1 and stage 2 datasets."""

import gc
import os
import random
from collections import Counter
from typing import Any, Dict, List

from datasets import Dataset, DatasetDict, Features, Sequence, Value
from transformers import AutoTokenizer

from . import utils
from .config import HF_OUTPUT_REPO, MODEL_ID, SEED
from .loaders import (
    load_agentforge,
    load_agentlans,
    load_bst,
    load_data_agent,
    load_discord,
    load_empathetic,
    load_fc,
    load_jupyter,
    load_nemotron,
    load_no_robots,
    load_oasst2,
    load_pyromind,
    load_retool,
    load_shp,
    load_shp_long,
    load_synth_file,
    load_toolmind,
    load_toucan_both,
    load_two_spk_repo,
    load_zhangdw,
)


def run_build(preset: Dict[str, Any], synth_path: str) -> None:
    """Load every source, split into stages, then save or push the dataset."""
    random.seed(SEED)
    utils._seen_first_user.clear()
    utils.FAILED.clear()
    utils.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    low_ram = utils._is_low_ram()
    print(f"Memory mode: {'LOW_RAM (Colab safe)' if low_ram else 'HIGH_RAM'}", flush=True)
    caps, sub, scans, s2_t = preset["caps"], preset["sub"], preset["scans"], preset["s2"]

    by_src: Dict[str, List[Dict[str, Any]]] = {}
    print("→ Loading Studio synthetic rows first ...", flush=True)
    for src, rows in load_synth_file(synth_path).items():
        by_src[src] = rows

    jobs = [
        ("samsum", lambda: load_two_spk_repo("knkarthick/samsum", "samsum", caps["samsum"])),
        (
            "dialogsum",
            lambda: load_two_spk_repo("knkarthick/dialogsum", "dialogsum", caps["dialogsum"]),
        ),
        ("blended_skill_talk", lambda: load_bst(caps["blended_skill_talk"])),
        (
            "topical_chat",
            lambda: load_agentlans(
                "agentlans/Conversational-Reasoning-Topical-Chat",
                "topical_chat",
                caps["topical_chat"],
                False,
            ),
        ),
        (
            "dailydialog",
            lambda: load_agentlans(
                "agentlans/li2017dailydialog", "dailydialog", caps["dailydialog"], True
            ),
        ),
        ("empathetic", lambda: load_empathetic(caps["empathetic"])),
        ("shp", lambda: load_shp(caps["shp"], sub["shp"])),
        ("shp_long", lambda: load_shp_long(caps["shp_long"])),
        ("discord", lambda: load_discord(caps["discord"], low_ram)),
        ("no_robots", lambda: load_no_robots(caps["no_robots"])),
        ("oasst2", lambda: load_oasst2(caps["oasst2"])),
        ("nemotron_search", lambda: load_nemotron(caps["nemotron_search"], sub["nemotron"])),
        ("jupyter_agent", lambda: load_jupyter(caps["jupyter_agent"], sub["jupyter"])),
        ("retool_rewrite", lambda: load_retool(caps["retool_rewrite"])),
        ("data_agent_sft", lambda: load_data_agent(caps["data_agent_sft"])),
        (
            "looptool",
            lambda: load_zhangdw(
                "looptool_23k_messages.jsonl", "looptool", caps["looptool"], 1, True
            ),
        ),
        (
            "hardgen_bfcl",
            lambda: load_zhangdw(
                "hardgen_bfcl_multi_turn.jsonl", "hardgen_bfcl", caps["hardgen_bfcl"], 1, True
            ),
        ),
        ("toolmind", lambda: load_toolmind(caps["toolmind"], scans["toolmind"])),
        ("agentforge_rec", lambda: load_agentforge(caps["agentforge_rec"], scans["agentforge"])),
        ("pyromind_short", lambda: load_pyromind(caps["pyromind_short"], sub["pyromind"])),
        ("toolace_sft", lambda: load_fc("jddqd/toolace-sft", "toolace_sft", caps["toolace_sft"])),
        (
            "xlam_sft",
            lambda: load_fc("jddqd/xlam-function-calling-60k-sft", "xlam_sft", caps["xlam_sft"]),
        ),
    ]
    for name, fn in jobs:
        by_src[name] = utils.safe_run(name, fn)

    print("→ toucan_both ...", flush=True)
    try:
        by_src["toucan_search"], by_src["toucan_mcp"] = load_toucan_both(caps, scans["toucan"])
        for s in ("toucan_search", "toucan_mcp"):
            print(
                f"  ✓ {s}: {len(by_src[s]):,} ({sum(r['n_tok'] for r in by_src[s]) / 1e6:.2f}M raw)",
                flush=True,
            )
    except Exception as e:
        print(f"  ✗ toucan FAILED: {e}", flush=True)
        by_src["toucan_search"], by_src["toucan_mcp"] = [], []
    utils.FAILED.extend(s for s in ("toucan_search", "toucan_mcp") if not by_src[s])

    SYNTH_SRCS = {
        "synth_web_search",
        "synth_ws_fetch",
        "synth_python",
        "synth_terminal_cmd",
        "synth_terminal_bash",
        "synth_recovery",
    }
    TOOL_SRCS = SYNTH_SRCS | {
        "nemotron_search",
        "toucan_search",
        "jupyter_agent",
        "retool_rewrite",
        "data_agent_sft",
        "looptool",
        "hardgen_bfcl",
        "toolmind",
        "agentforge_rec",
        "toucan_mcp",
        "pyromind_short",
        "toolace_sft",
        "xlam_sft",
    }
    STAGE1_ONLY = {"xlam_sft", "toolace_sft"}

    stage2, stage1 = [], []
    for src, rows in by_src.items():
        random.shuffle(rows)
        t_s2 = s2_t.get(src, 0)
        if src in STAGE1_ONLY or t_s2 == 0:
            stage1.extend(rows)
            continue
        if src in TOOL_SRCS:
            cap_tok = 2500 if src in ("nemotron_search", "toucan_search") else 1500
            elig = [r for r in rows if (not r["has_masked_turns"]) and r["n_tok"] <= cap_tok]
            q = min(t_s2, max(1, len(elig) // 3)) if elig else 0
            eset = {id(r) for r in elig[:q]}
            stage2.extend([r for r in rows if id(r) in eset])
            stage1.extend([r for r in rows if id(r) not in eset])
        else:
            stage2.extend(rows[:t_s2])
            stage1.extend(rows[t_s2:])

    by_src.clear()
    utils._seen_first_user.clear()
    gc.collect()

    s1_h = [r for r in stage1 if r["source"] not in TOOL_SRCS]
    s1_synth = [r for r in stage1 if r["source"] in SYNTH_SRCS]
    s1_t = [r for r in stage1 if r["source"] in (TOOL_SRCS - SYNTH_SRCS)]
    stage1.clear()
    gc.collect()
    random.shuffle(s1_t)
    budget_left = max(0, preset["tool_budget"] - sum(r["n_tok"] for r in s1_synth))
    if (tt := sum(r["n_tok"] for r in s1_t)) > budget_left:
        print(
            f"\nTrimming Stage 1 HF tool tokens: {tt / 1e6:.1f}M -> {budget_left / 1e6:.1f}M (synth exempt)",
            flush=True,
        )
        s1_t = utils.cap_by_tokens(s1_t, budget_left)
    stage1 = s1_h + s1_synth + s1_t
    del s1_h, s1_synth, s1_t
    gc.collect()

    random.shuffle(stage1)
    random.shuffle(stage2)
    n_e1, n_e2 = min(2000, max(200, len(stage1) // 50)), min(1200, max(200, len(stage2) // 25))
    s1_eval, s1_train = stage1[:n_e1], stage1[n_e1:]
    s2_eval, s2_train = stage2[:n_e2], stage2[n_e2:]
    del stage1, stage2
    gc.collect()

    h_nl = sum(r["nl_loss_tok"] for r in s1_train if r["source"] not in TOOL_SRCS)
    t_nl = sum(r["nl_loss_tok"] for r in s1_train if r["source"] in TOOL_SRCS)
    print("\n=== FINAL MIX SUMMARY ===", flush=True)
    print(
        f"stage1_train : {len(s1_train):>7,} rows | {sum(r['n_tok'] for r in s1_train) / 1e6:5.1f}M raw | has_masked={sum(r['has_masked_turns'] for r in s1_train):,}",
        flush=True,
    )
    print(
        f"  NL loss tok: human={h_nl / 1e6:.2f}M vs tool_nl={t_nl / 1e6:.2f}M (ratio={t_nl / max(1, h_nl):.2f})",
        flush=True,
    )
    print(
        f"  by source  : {dict(Counter(r['source'] for r in s1_train).most_common())}", flush=True
    )
    print(
        f"stage2_polish: {len(s2_train):>7,} rows | {sum(r['n_tok'] for r in s2_train) / 1e6:5.1f}M raw",
        flush=True,
    )
    print(
        f"  by source  : {dict(Counter(r['source'] for r in s2_train).most_common())}", flush=True
    )

    feats = Features(
        {
            "text": Value("string"),
            "mask_turns": Sequence(Value("int64")),
            "has_masked_turns": Value("bool"),
            "source": Value("string"),
            "group": Value("string"),
            "n_tok": Value("int64"),
            "nl_loss_tok": Value("int64"),
        }
    )
    ds_s1_tr = Dataset.from_list(s1_train, features=feats)
    del s1_train
    gc.collect()
    ds_s1_ev = Dataset.from_list(s1_eval, features=feats)
    del s1_eval
    gc.collect()
    ds_s2_tr = Dataset.from_list(s2_train, features=feats)
    del s2_train
    gc.collect()
    ds_s2_ev = Dataset.from_list(s2_eval, features=feats)
    del s2_eval
    gc.collect()
    ds_dict = DatasetDict(
        {
            "stage1_train": ds_s1_tr,
            "stage1_eval": ds_s1_ev,
            "stage2_polish": ds_s2_tr,
            "stage2_eval": ds_s2_ev,
        }
    )

    if utils.FAILED and os.environ.get("ALLOW_PARTIAL") != "1":
        ds_dict.save_to_disk("./qwen3_human_agent_mix_partial")
        raise SystemExit(
            f"Sources failed or empty: {utils.FAILED}. Saved to ./qwen3_human_agent_mix_partial, nothing pushed. Fix and re-run, or set ALLOW_PARTIAL=1."
        )

    if HF_OUTPUT_REPO.startswith("YOUR_USERNAME/"):
        ds_dict.save_to_disk("./qwen3_human_agent_mix")
        print("\nSaved locally to ./qwen3_human_agent_mix", flush=True)
    else:
        ds_dict.push_to_hub(HF_OUTPUT_REPO, private=True)
        print(f"\nPushed private dataset to {HF_OUTPUT_REPO}!", flush=True)
