"""One loader per source dataset. Each returns a list of validated rows."""

import gzip
import json
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, List

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from tqdm.auto import tqdm

from .config import CHATML_RE, EMAIL_RE, MENTION_RE, PHONE_RE, SEED, SHP_ALLOW, SLUR_RE, URL_RE
from .utils import (
    _synth_user_ok,
    cap_by_tokens,
    drop,
    emit_chat,
    emit_tool,
    is_lazy,
    parse_two_speaker,
)


def load_two_spk_repo(repo, src, cap):
    out = [
        row
        for r in load_dataset(repo, split="train")
        if (m := parse_two_speaker(r.get("dialogue") or "")) and (row := emit_chat(m, src))
    ]
    random.shuffle(out)
    return out[:cap]


def load_bst(cap):
    out = []
    for r in load_dataset("ParlAI/blended_skill_talk", split="train"):
        turns = list(r.get("previous_utterance") or [])
        for a, b in zip(r.get("free_messages") or [], r.get("guided_messages") or []):
            turns.extend([a, b])
        if any(not isinstance(t, str) or not t.strip() for t in turns) or len(turns) < 2:
            continue
        if len(turns) % 2 == 1:
            turns = turns[:-1]
        if row := emit_chat(
            [
                {"role": "user" if i % 2 == 0 else "assistant", "content": t.strip()}
                for i, t in enumerate(turns[:16])
            ],
            "blended_skill_talk",
        ):
            out.append(row)
    random.shuffle(out)
    return out[:cap]


def load_agentlans(repo, src, cap, allow_tools=True):
    out = []
    for r in load_dataset(repo, split="train").shuffle(seed=SEED):
        if len(out) >= cap:
            break
        msgs = [
            {
                "role": {"human": "user", "gpt": "assistant"}.get(m.get("from"), m.get("from")),
                "content": v,
            }
            for m in r["conversations"]
            if (v := (m.get("value") or "").strip())
            and m.get("from") in ("human", "gpt", "user", "assistant")
        ]
        if row := emit_chat(msgs, src, allow_tools=allow_tools):
            out.append(row)
    return out


def load_empathetic(cap):
    out = []
    for r in load_dataset("Minakshee25/empathetic_dialogues", split="train").shuffle(seed=SEED):
        if len(out) >= cap:
            break
        msgs = [
            {"role": m["role"], "content": v}
            for m in r["messages"]
            if (v := (m.get("content") or "").strip())
        ]
        if row := emit_chat(msgs, "empathetic"):
            out.append(row)
    return out


def _iter_shp_rows(min_rep, max_rep, max_hist, src, check_tone=False, allow_long_fmt=False):
    """Filtered question and answer pairs from Stanford Human Preferences."""
    files = [
        f
        for f in HfApi().list_repo_files("stanfordnlp/SHP", repo_type="dataset")
        if "train" in f.lower() and any(d in f.lower() for d in SHP_ALLOW)
    ]
    seen_pids, out = set(), []
    for f in files:
        path = hf_hub_download("stanfordnlp/SHP", f, repo_type="dataset")
        with open(path, "rb") as fb:
            op = gzip.open if fb.read(2) == b"\x1f\x8b" else open
        with op(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                pid = r.get("post_id")
                if (
                    pid in seen_pids
                    or (r.get("upvote_ratio") or 0) < 0.75
                    or (r.get("score_ratio") or 0) < 1.5
                ):
                    continue
                wa = r.get("labels") == 1
                if ((r.get("score_A") if wa else r.get("score_B")) or 0) < 10:
                    continue
                hist, rep = (
                    (r.get("history") or "").strip(),
                    ((r.get("human_ref_A") if wa else r.get("human_ref_B")) or "").strip(),
                )
                if (
                    not hist
                    or not rep
                    or URL_RE.search(rep)
                    or "EDIT:" in rep
                    or re.search(r"^>", rep, re.M)
                ):
                    continue
                if not (min_rep <= len(rep) <= max_rep and len(hist) <= max_hist):
                    continue
                if row := emit_chat(
                    [{"role": "user", "content": hist}, {"role": "assistant", "content": rep}],
                    src,
                    allow_tools=False,
                    check_tone=check_tone,
                    allow_long_fmt=allow_long_fmt,
                ):
                    seen_pids.add(pid)
                    out.append(row)
    random.shuffle(out)
    return out


def load_shp(cap, tok_cap):
    return cap_by_tokens(_iter_shp_rows(1, 650, 1200, "shp")[:cap], tok_cap)


def load_shp_long(cap):
    return _iter_shp_rows(651, 2200, 1500, "shp_long", check_tone=True, allow_long_fmt=True)[:cap]


def load_discord(cap, low_ram: bool):
    ds = (
        load_dataset("asdf98/human-chats-worldwide", split="train")
        .filter(
            lambda r: (
                str(r.get("language", "")).lower().startswith("en")
                and r.get("source") == "discord_dialogues"
            ),
            num_proc=(1 if low_ram else 4),
        )
        .shuffle(seed=SEED)
    )
    out = []
    for r in tqdm(ds, desc="discord", leave=False, mininterval=1.0):
        if len(out) >= cap:
            break
        raw = r.get("text") or ""
        if (
            SLUR_RE.search(raw)
            or URL_RE.search(raw)
            or EMAIL_RE.search(raw)
            or PHONE_RE.search(raw)
        ):
            continue
        msgs = []
        for role, txt in CHATML_RE.findall(MENTION_RE.sub("", raw)):
            if role in ("user", "assistant") and (txt := txt.strip()):
                if msgs and msgs[-1]["role"] == role:
                    msgs[-1]["content"] += "\n" + txt
                else:
                    msgs.append({"role": role, "content": txt})
        if len(msgs) < 2 or msgs[0]["role"] != "user":
            continue
        if msgs[-1]["role"] != "assistant":
            msgs = msgs[:-1]
        asst = [m["content"] for m in msgs if m["role"] == "assistant"]
        if asst and sum(is_lazy(t) for t in asst) / len(asst) <= 0.4:
            if row := emit_chat(msgs, "discord"):
                out.append(row)
    return out


def load_no_robots(cap):
    cats, out = {"Open QA", "Brainstorm", "Generation"}, []
    for r in (
        load_dataset("HuggingFaceH4/no_robots", split="train")
        .filter(lambda r: r.get("category") in cats)
        .shuffle(seed=SEED)
    ):
        if len(out) >= cap:
            break
        if any(m["role"] == "system" and (m.get("content") or "").strip() for m in r["messages"]):
            continue
        msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in r["messages"]
            if m["role"] in ("user", "assistant")
        ]
        if any(not (m["content"] or "").strip() for m in msgs):
            continue
        if row := emit_chat(msgs, "no_robots", "anchor", check_tone=True, allow_long_fmt=True):
            out.append(row)
    return out


def load_oasst2(cap):
    ch = {}
    for r in load_dataset("OpenAssistant/oasst2", split="train"):
        if r.get("lang") == "en" and not r.get("deleted") and not r.get("synthetic"):
            ch.setdefault(r.get("parent_id"), []).append(r)
    roots = ch.get(None, [])
    random.shuffle(roots)
    out = []
    for root in roots:
        if len(out) >= cap:
            break
        turns, cur = [root["text"]], root["message_id"]
        while cur in ch:
            best = min(ch[cur], key=lambda x: x["rank"] if x.get("rank") is not None else 99)
            turns.append(best["text"])
            cur = best["message_id"]
        if len(turns) % 2 == 1:
            turns = turns[:-1]
        if len(turns) >= 2 and (
            row := emit_chat(
                [
                    {"role": "user" if i % 2 == 0 else "assistant", "content": t}
                    for i, t in enumerate(turns[:8])
                ],
                "oasst2",
                "anchor",
                check_tone=True,
                allow_long_fmt=True,
            )
        ):
            out.append(row)
    return out


def load_nemotron(cap, tok_cap):
    path = hf_hub_download(
        "nvidia/Nemotron-SFT-Agentic-v2", "data/search.jsonl", repo_type="dataset"
    )
    offsets, pos = [], 0
    with open(path, "rb") as fh:
        for line in fh:
            if line.strip():
                offsets.append(pos)
            pos += len(line)
        random.shuffle(offsets)
        short, other = [], []
        for off in tqdm(offsets, desc="nemotron_search", leave=False, mininterval=1.0):
            if len(short) >= cap:
                break
            fh.seek(off)
            try:
                r = json.loads(fh.readline())
            except Exception:
                continue
            if not isinstance(r.get("messages"), list):
                continue
            nc = sum(len(m.get("tool_calls") or []) for m in r["messages"])
            if row := emit_tool(
                r["messages"], r.get("tools"), "nemotron_search", 1, resp_limit=750
            ):
                (short if 1 <= nc <= 4 else other).append(row)
    return cap_by_tokens((short + other)[:cap], tok_cap)


def load_toucan_both(caps, scan_lim):
    ds = load_dataset("Agent-Ark/Toucan-1.5M", "Qwen3", split="train", streaming=True)
    srch, mcp = [], []
    for i, r in enumerate(
        tqdm(ds, total=scan_lim, desc="toucan_both", leave=False, mininterval=1.0)
    ):
        if i >= scan_lim or (len(srch) >= caps["toucan_search"] and len(mcp) >= caps["toucan_mcp"]):
            break
        is_s = "web_search_exa" in str(r.get("target_tools") or "").lower()
        tl, cap, src = (
            (srch, caps["toucan_search"], "toucan_search")
            if is_s
            else (mcp, caps["toucan_mcp"], "toucan_mcp")
        )
        if len(tl) >= cap:
            continue
        try:
            qa = (
                json.loads(r["response_quality_assessment"])
                if isinstance(r.get("response_quality_assessment"), str)
                else (r.get("response_quality_assessment") or {})
            )
            if float(qa.get("overall_score") or 0) < 4.0 or not qa.get("order_correctness"):
                continue
            msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
            avail = (
                json.loads(r["available_tools"])
                if isinstance(r.get("available_tools"), str)
                else r.get("available_tools")
            )
        except Exception:
            drop(src, "qa_parse")
            continue
        if isinstance(msgs, list) and (
            row := emit_tool(
                msgs, avail, src, 1, resp_limit=1500, replace_system=bool(avail), prune_tools=True
            )
        ):
            tl.append(row)
    return srch, mcp


def load_retool(cap):
    out = []
    for r in load_dataset("airesearch/ReTool-SFT-Rewrite", split="train").shuffle(seed=SEED):
        if len(out) >= cap:
            break
        if isinstance(r.get("messages"), list) and (
            row := emit_tool(
                r["messages"],
                r.get("tools"),
                "retool_rewrite",
                1,
                require_code_arg=True,
                unwrap_math=True,
            )
        ):
            out.append(row)
    return out


def load_jupyter(cap, tok_cap):
    out, acc = [], 0
    for r in tqdm(
        load_dataset("jupyter-agent/jupyter-agent-dataset", split="thinking", streaming=True),
        desc="jupyter_agent",
        leave=False,
        mininterval=1.0,
    ):
        if len(out) >= cap or acc >= tok_cap:
            break
        if isinstance(r.get("messages"), list) and (
            row := emit_tool(
                r["messages"],
                r.get("tools"),
                "jupyter_agent",
                1,
                convert_fa=True,
                check_csv_leak=True,
            )
        ):
            out.append(row)
            acc += row["n_tok"]
    return out


def load_data_agent(cap):
    out = []
    for r in load_dataset("FineEnvs/data-agent-sft", split="train").shuffle(seed=SEED):
        if len(out) >= cap:
            break
        if isinstance(r.get("messages"), list) and (
            row := emit_tool(r["messages"], r.get("tools"), "data_agent_sft", 1)
        ):
            out.append(row)
    return out


def load_zhangdw(jf, src, cap, min_calls, allow_end=False):
    out = []
    for r in load_dataset("zhangdw/to-tool-call-datasets", data_files=jf, split="train").shuffle(
        seed=SEED
    ):
        if len(out) >= cap:
            break
        if isinstance(r.get("messages"), list) and (
            row := emit_tool(r["messages"], None, src, min_calls, allow_end_on_tool_call=allow_end)
        ):
            out.append(row)
    return out


def load_toolmind(cap, scan_lim):
    out = []
    for i, r in enumerate(
        tqdm(
            load_dataset("akseljoonas/ToolMind", split="train", streaming=True),
            total=scan_lim,
            desc="toolmind",
            leave=False,
            mininterval=1.0,
        )
    ):
        if len(out) >= cap or i >= scan_lim:
            break
        try:
            convs = (
                json.loads(r["conversations"])
                if isinstance(r["conversations"], str)
                else r.get("conversations")
            )
        except Exception:
            drop("toolmind", "bad_json")
            continue
        if isinstance(convs, list) and (
            row := emit_tool(convs, r.get("tools"), "toolmind", 1, replace_system=True)
        ):
            out.append(row)
    return out


def load_agentforge(cap, scan_lim):
    ncap, rcap = min(2_000, cap // 3), cap - min(2_000, cap // 3)
    rec, norm = [], []
    for i, r in enumerate(
        tqdm(
            load_dataset("voxozi/agentforge-premium-v2", split="train", streaming=True),
            total=scan_lim,
            desc="agentforge",
            leave=False,
            mininterval=1.0,
        )
    ):
        if len(rec) >= rcap or i >= scan_lim:
            break
        if not str(r.get("language") or "").lower().startswith("en"):
            continue
        is_rec = bool(r.get("includes_recovery"))
        if not is_rec and len(norm) >= ncap:
            continue
        try:
            convs = (
                json.loads(r["conversations"])
                if isinstance(r["conversations"], str)
                else r.get("conversations")
            )
        except Exception:
            drop("agentforge_rec", "bad_json")
            continue
        if isinstance(convs, list) and (
            row := emit_tool(convs, r.get("tools"), "agentforge_rec", 1, replace_system=True)
        ):
            (rec if is_rec else norm).append(row)
    return (rec + norm)[:cap]


def load_pyromind(cap, tok_cap):
    out = []
    for r in load_dataset(
        "pyromind/agentic-tool-call-dataset-12k", data_files="agent_short_10k.jsonl", split="train"
    ).shuffle(seed=SEED):
        if len(out) >= cap:
            break
        if isinstance(r.get("messages"), list) and (
            row := emit_tool(r["messages"], None, "pyromind_short", 1)
        ):
            out.append(row)
    return cap_by_tokens(out, tok_cap)


def load_fc(repo, src, cap):
    out = []
    for r in load_dataset(repo, split="train").shuffle(seed=SEED):
        if len(out) >= cap:
            break
        if isinstance(r.get("messages"), list) and (
            row := emit_tool(r["messages"], r.get("tools"), src, 0, allow_end_on_tool_call=True)
        ):
            out.append(row)
    return out


def load_synth_file(path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Re-validate the synthetic JSONL and group rows by source."""
    by_s: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not os.path.exists(path):
        if os.environ.get("ALLOW_PARTIAL") != "1":
            raise FileNotFoundError(
                f"{path} not found: run --mode synth first, or set ALLOW_PARTIAL=1."
            )
        print(f"!! Synth file {path} not found.")
        return by_s
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            src, grp, msgs = rec["source"], rec["group"], rec["messages"]
            u = msgs[0]["content"] if msgs else ""
            q = (
                (msgs[1].get("tool_calls") or [{}])[0]
                .get("function", {})
                .get("arguments", {})
                .get("query", "")
                if len(msgs) > 1
                else ""
            )
            if not _synth_user_ok(u, src, q):
                continue
            row = (
                emit_chat(msgs, src, grp, force_tools=True)
                if grp == "human"
                else emit_tool(msgs, rec["tools"], src, 1, replace_system=True)
            )
            if row:
                by_s[src].append(row)
    for src, rows in by_s.items():
        print(f"  ✓ {src}: {len(rows):,} validated rows", flush=True)
    return by_s
