"""Cleaning, validating and rendering conversations into training rows."""

import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from .config import (
    AGENT_SYS_GENERIC,
    AGENT_SYS_STUDIO,
    ASST_BLOCK_RE,
    BAD_TONE_RE,
    BAKED_DEFS_RE,
    BAKED_TOOLS_TAG_RE,
    BASE64_RE,
    BOXED_RE,
    CASUAL_OPENERS,
    CHAT_SYS,
    CSV_READ_RE,
    EMPTY_TOOLS_RE,
    LATEX_HEAVY_RE,
    LAZY_REPLIES,
    MAX_TOKENS,
    NAME_ONLY_RE,
    P_CHAT_WITH_TOOLS,
    P_LONG_WITH_TOOLS,
    SPEAKER_LINE_RE,
    SPECIAL,
    STUDIO_TOOL_NAMES,
    STUDIO_TOOLS,
    STYLE_LEAK_RE,
    THINK_RE,
    TOOL_CALL_RE,
    TOOL_NAME_MAP,
    TOOL_RESP_WRAP_RE,
    TOOL_RESPONSE_MAX_CHARS,
    USER_FILE_RE,
    WORD_RE,
)

DROPS: Dict[str, Counter] = defaultdict(Counter)
TONE_STATS: Dict[str, Counter] = defaultdict(Counter)
_seen_first_user: set = set()
FAILED: List[str] = []  # sources that raised or produced nothing
tokenizer = None


class BadRow(Exception):
    pass


def drop(src: str, reason: str) -> None:
    """Count a rejected row by source and reason."""
    DROPS[src][reason] += 1


def norm_key(s: str) -> str:
    """Lowercase and strip punctuation, for comparing text."""
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def is_english_text(s: str) -> bool:
    """True if over 90% of the letters are ASCII."""
    letters = [c for c in (s or "") if c.isalpha()]
    return (
        bool((s or "").strip())
        if not letters
        else (sum(c.isascii() for c in letters) / len(letters) > 0.90)
    )


def _is_low_ram() -> bool:
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    return (int(ln.split()[1]) / 1e6) < 18.0
    except Exception:
        pass
    return False


def _detect_gpu_count() -> int:
    """Number of NVIDIA GPUs, or 1 if it cannot be determined."""
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        n = sum(1 for ln in out.splitlines() if ln.strip().startswith("GPU "))
        if n >= 1:
            return n
    except Exception:
        pass
    return 1


def _parse_json_obj(s: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
        return o if isinstance(o, dict) else None
    except Exception:
        return None


def _nums(s: str) -> set:
    return {
        x.rstrip("0").rstrip(".") if "." in x else x
        for x in re.findall(r"\d+(?:\.\d+)?", s.replace(",", ""))
    }


def _grounded(reply: str, tool_output: str, user: str = "") -> bool:
    """True if every number in the reply appears in the tool output or the question."""
    return _nums(reply) <= (_nums(tool_output) | _nums(user))


def _synth_user_ok(u: str, src: str, query: str = "") -> bool:
    """Reject synthetic user messages that are too short or leak the style hint."""
    u = (u or "").strip()
    if not u or STYLE_LEAK_RE.search(u):
        return False
    wc = len(u.split())
    if wc <= 1 or (wc <= 2 and "?" not in u and NAME_ONLY_RE.match(u)):
        return False
    if src in ("synth_web_search", "synth_ws_fetch"):
        return wc >= 3 and bool(
            set(WORD_RE.findall(u.lower())) & set(WORD_RE.findall(query.lower()))
        )
    return wc >= 3 or ("?" in u and wc >= 2) if src == "synth_direct" else wc >= 3


def _rand_date_prefix() -> str:
    return f"The current date is {random.choice((2025, 2026))}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}.\n\n"


def _pick_studio_sys() -> Optional[str]:
    r = random.random()
    if r < 0.30:
        return None
    base = AGENT_SYS_STUDIO[0] if r < 0.65 else random.choice(AGENT_SYS_STUDIO[1:])
    return (_rand_date_prefix() + base) if random.random() < 0.65 else base


def sanitize_tool_name(name: Any) -> str:
    """Map a tool name to its canonical, schema-safe form."""
    if not isinstance(name, str):
        raise BadRow("bad_tool_name_type")
    orig = name.strip()
    if not orig:
        raise BadRow("empty_tool_name")
    mapped = TOOL_NAME_MAP.get(orig, orig)
    return (
        (re.sub(r"[^a-zA-Z0-9_-]+", "_", mapped).strip("_")[:64] or "tool")
        if re.search(r"[^a-zA-Z0-9_-]", mapped)
        else mapped
    )


def strip_think(s: str) -> str:
    """Remove <think> blocks."""
    if not s:
        return ""
    s = THINK_RE.sub("", s)
    if "</think>" in s:
        s = s.split("</think>")[-1]
    return s.replace("<think>", "").strip()


def unwrap_boxed(s: str) -> str:
    return BOXED_RE.sub(lambda m: m.group(1).strip(), s)


def tone_ok(t: str) -> bool:
    """False for assistant-speak or heavy markdown formatting."""
    if not t or BAD_TONE_RE.search(t) or re.search(r"^#{1,6}\s", t, re.M):
        return False
    return (
        len(re.findall(r"^\s*([-*•]|\d+\.)\s", t, re.M)) < 4
        and len(re.findall(r"\*\*[^*]+\*\*", t)) < 3
    )


def is_lazy(text: str) -> bool:
    nk = norm_key(text)
    return nk in LAZY_REPLIES or len(nk.split()) == 1


def dedup_key_for(msgs: List[Dict[str, Any]], kind: str) -> Optional[bytes]:
    """Hash identifying duplicate conversations."""
    u = next((m["content"] for m in msgs if m["role"] == "user"), "")
    if not norm_key(u):
        return None
    key = kind + "||" + norm_key(u)
    if kind == "chat":
        key += "||" + norm_key(next((m["content"] for m in msgs if m["role"] == "assistant"), ""))
    return hashlib.md5(key.encode("utf-8")).digest()


def truncate_tool_output(s: str, limit: int = TOOL_RESPONSE_MAX_CHARS) -> str:
    """Shorten long tool output, keeping JSON lists valid where possible."""
    if len(s) <= limit:
        return s
    if s.lstrip().startswith(("{", "[")):
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                tr = []
                for it in obj:
                    if len(json.dumps(tr + [it], ensure_ascii=False)) > limit - 40:
                        break
                    tr.append(it)
                if tr:
                    return json.dumps(tr, ensure_ascii=False)
        except Exception:
            pass
    return s[:limit].rstrip() + "\n…[truncated]"


def rename_in_text(s: str) -> str:
    for old, new in TOOL_NAME_MAP.items():
        s = re.sub(rf'("name"\s*:\s*"){re.escape(old)}(")', rf"\g<1>{new}\g<2>", s)
    return s


def rename_in_system(s: str) -> str:
    s = rename_in_text(s)
    for old, new in TOOL_NAME_MAP.items():
        s = re.sub(rf"`{re.escape(old)}`", f"`{new}`", s)
        s = re.sub(rf"(^|\n)([-*]\s+){re.escape(old)}(\s*[:(])", rf"\g<1>\g<2>{new}\g<3>", s)
        s = re.sub(rf"<function={re.escape(old)}>", f"<function={new}>", s)
        if old != "bash":
            s = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, s)
    return s


def normalize_tools(raw_tools: Any) -> Optional[List[Dict[str, Any]]]:
    """Convert tool schemas from the source formats to one format."""
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            return None
    if not isinstance(raw_tools, list):
        return None
    out, seen = [], set()
    for t in raw_tools:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except Exception:
                continue
        if not isinstance(t, dict):
            continue
        t = json.loads(json.dumps(t))
        fn = t["function"] if isinstance(t.get("function"), dict) else (t if "name" in t else None)
        if not fn or not isinstance(fn.get("name"), str) or fn["name"].strip() == "final_answer":
            continue
        fn["name"] = sanitize_tool_name(fn["name"])
        if fn["name"] in seen:
            continue
        if isinstance(fn.get("parameters"), str):
            try:
                fn["parameters"] = json.loads(fn["parameters"])
            except Exception:
                pass
        for tool_n, drop_k in (("web_search", "numResults"), ("python", "answer")):
            if fn["name"] == tool_n and isinstance(fn.get("parameters"), dict):
                if isinstance(fn["parameters"].get("properties"), dict):
                    fn["parameters"]["properties"].pop(drop_k, None)
                if isinstance(fn["parameters"].get("required"), list):
                    fn["parameters"]["required"] = [
                        x for x in fn["parameters"]["required"] if x != drop_k
                    ]
        seen.add(fn["name"])
        out.append(t if "function" in t else {"type": "function", "function": fn})
    return out or None


def content_to_str(c: Any) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            x
            for p in c
            if isinstance(p, (str, dict))
            and (x := (p if isinstance(p, str) else p.get("text", "")))
        )
    return json.dumps(c, ensure_ascii=False)


def normalize_tool_calls(calls: List[Any]) -> List[Dict[str, Any]]:
    """Convert tool calls to one format with dict arguments."""
    fixed = []
    for tc in calls:
        if isinstance(tc, str):
            try:
                tc = json.loads(tc)
            except Exception:
                raise BadRow("bad_tool_call_str")
        if not isinstance(tc, dict):
            raise BadRow("bad_tool_call_type")
        tc = json.loads(json.dumps(tc))
        if not isinstance(tc.get("function"), dict):
            if "name" not in tc:
                raise BadRow("no_call_name")
            tc = {"type": "function", "function": tc}
        fn = tc["function"]
        fn["name"] = sanitize_tool_name(fn.get("name"))
        args = fn.get("arguments")
        if args is None and "parameters" in fn:
            args = fn.pop("parameters")
        if args is None:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                raise BadRow("bad_tool_args")
        if not isinstance(args, dict):
            raise BadRow("tool_args_not_dict")
        if fn["name"] == "web_search":
            args.pop("numResults", None)
        if fn["name"] == "python":
            args.pop("answer", None)
            if "code" not in args:
                for k in ("cell", "source", "script", "python_code"):
                    if k in args:
                        args["code"] = args.pop(k)
                        break
        if fn["name"] == "terminal" and "command" not in args:
            for k in ("cmd", "bash_command", "script", "code"):
                if k in args:
                    args["command"] = args.pop(k)
                    break
        fn["arguments"] = args
        fixed.append(tc)
    return fixed


def check_sequence(msgs: List[Dict[str, Any]]) -> bool:
    """True if tool calls and tool results are correctly paired and ordered."""
    pending = 0
    for idx, m in enumerate(msgs):
        if m["role"] == "assistant":
            if pending:
                return False
            ic, sc = (
                len(TOOL_CALL_RE.findall(m.get("content") or "")),
                len(m.get("tool_calls") or []),
            )
            if ic and sc:
                raise BadRow("double_call")
            pending = sc or ic
            if not pending and not (m.get("content") or "").strip() and idx != len(msgs) - 1:
                return False
        elif m["role"] == "tool":
            if pending <= 0:
                return False
            pending -= 1
    return pending == 0 or bool(
        msgs[-1].get("tool_calls") or TOOL_CALL_RE.search(msgs[-1].get("content") or "")
    )


def validate_structured(
    msgs: List[Dict[str, Any]], tools: List[Dict[str, Any]], allow_end_on_tool_call: bool = False
) -> bool:
    """True if every call uses a known tool and only its declared arguments."""
    names = {t["function"]["name"] for t in tools}
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            f = tc["function"]
            if f["name"] not in names or not isinstance(f["arguments"], dict):
                return False
            props = (
                next(t for t in tools if t["function"]["name"] == f["name"])["function"]
                .get("parameters", {})
                .get("properties", {})
            )
            if props and not set(f["arguments"]) <= set(props):
                return False
    return msgs[-1]["role"] == "assistant" and (
        allow_end_on_tool_call or not msgs[-1].get("tool_calls")
    )


def parse_baked_tool_names(sys_text: str) -> Optional[set]:
    blocks = BAKED_TOOLS_TAG_RE.findall(sys_text or "")
    if not blocks:
        return None
    names = set()
    for blk in blocks:
        for line in blk.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                fn = obj.get("function", obj) if isinstance(obj, dict) else {}
                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                    names.add(fn["name"])
            except Exception:
                pass
    return names or None


def convert_final_answer(msgs: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """Turn final_answer tool calls into ordinary assistant replies."""
    out, skip_tool = [], False
    for m in msgs:
        if skip_tool and m["role"] == "tool":
            skip_tool = False
            continue
        tcs = m.get("tool_calls") or []
        fa = [t for t in tcs if (t.get("function") or {}).get("name") == "final_answer"]
        if fa:
            if len(fa) != len(tcs):
                return None
            ans = (fa[0]["function"].get("arguments") or {}).get("answer")
            if not isinstance(ans, str) or not ans.strip():
                return None
            post = strip_think(m.get("content") or "").strip()
            text = post if ans.strip() in post else (post + "\n" + ans.strip()).strip()
            if len(text) < 60 and "\n" not in text:
                text = random.choice(CASUAL_OPENERS).format(ans=text.strip().rstrip("."))
            out.append({"role": "assistant", "content": text})
            skip_tool = True
        else:
            out.append({**m, "content": strip_think(m.get("content") or "")})
    return out


def merge_same_role(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Join consecutive turns from the same speaker."""
    out = []
    for m in msgs:
        if out and m["role"] == out[-1]["role"] and m["role"] in ("user", "assistant"):
            p = out[-1]
            if m["role"] == "assistant" and p.get("tool_calls") and m.get("content"):
                raise BadRow("assistant_after_toolcall")
            p["content"] = "\n\n".join(
                x for x in (p.get("content", "").strip(), m.get("content", "").strip()) if x
            )
            if m.get("tool_calls"):
                p.setdefault("tool_calls", []).extend(m["tool_calls"])
        else:
            out.append(m)
    return out


def pick_system(variants: List[str]) -> Optional[str]:
    r = random.random()
    return None if r < 0.40 else (variants[0] if r < 0.70 else random.choice(variants[1:]))


def prune_tools_to_used(
    tools: List[Dict[str, Any]], msgs: List[Dict[str, Any]], max_d: int = 4
) -> List[Dict[str, Any]]:
    """Keep the used tools plus a few random distractors."""
    if len(tools) <= max_d + 1:
        return tools
    used = {tc["function"]["name"] for m in msgs for tc in (m.get("tool_calls") or [])}
    kept, other = (
        [t for t in tools if t["function"]["name"] in used],
        [t for t in tools if t["function"]["name"] not in used],
    )
    random.shuffle(other)
    return kept + other[:max_d]


def render(
    msgs,
    tools,
    source,
    kind,
    min_calls=0,
    allow_end_on_tool_call=False,
    check_chat_tone=False,
    allow_long_fmt=False,
):
    """Apply the chat template and run final checks. Returns None if rejected."""
    try:
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
            raise BadRow("bad_last_turn")
        ends_with_call = bool(
            msgs[-1].get("tool_calls") or "<tool_call>" in (msgs[-1].get("content") or "")
        )
        if not ends_with_call and not (msgs[-1].get("content") or "").strip():
            raise BadRow("empty_final_turn")
        if not allow_end_on_tool_call and ends_with_call:
            raise BadRow("ends_on_tool_call")
        for m in msgs:
            if SPECIAL in (m.get("content") or ""):
                raise BadRow("special_token")
        text = tokenizer.apply_chat_template(
            msgs, tools=tools or None, tokenize=False, add_generation_prompt=False
        ).rstrip("\n")
        if not text.endswith("<|im_end|>"):
            raise BadRow("bad_ending")
        if "<|im_start|>user\n" not in text or "<|im_start|>assistant\n" not in text:
            raise BadRow("missing_roles")
        blocks = ASST_BLOCK_RE.findall(text)
        if len(blocks) != sum(1 for m in msgs if m["role"] == "assistant"):
            raise BadRow("asst_block_mismatch")

        baked_names = (
            parse_baked_tool_names(msgs[0]["content"])
            if (not tools and msgs[0]["role"] == "system")
            else None
        )
        call_count, mask_turns, nl_loss_tok = 0, [], 0
        for idx, block in enumerate(blocks):
            if block.count("<tool_call>") != block.count("</tool_call>"):
                raise BadRow("unbalanced_tool_call")
            for raw in TOOL_CALL_RE.findall(block):
                try:
                    obj = json.loads(raw)
                except Exception:
                    raise BadRow("bad_tool_json")
                if not isinstance(obj, dict) or not obj.get("name"):
                    raise BadRow("tool_json_no_name")
                if "arguments" in obj and not isinstance(obj["arguments"], dict):
                    raise BadRow("tool_args_not_dict")
                if baked_names is not None and obj["name"] not in baked_names:
                    raise BadRow("unknown_baked_tool")
                call_count += 1
            nl_part = strip_think(TOOL_CALL_RE.sub("", block)).strip()
            if (kind == "tool" or check_chat_tone) and nl_part:
                ok = (not BAD_TONE_RE.search(nl_part)) if allow_long_fmt else tone_ok(nl_part)
                TONE_STATS[source]["pass" if ok else "mask_turn"] += 1
                if not ok:
                    if kind == "chat":
                        raise BadRow("bad_anchor_tone")
                    mask_turns.append(idx)
                else:
                    nl_loss_tok += len(tokenizer(nl_part, add_special_tokens=False).input_ids)
            elif kind == "chat" and nl_part:
                nl_loss_tok += len(tokenizer(nl_part, add_special_tokens=False).input_ids)

        if kind == "chat" and call_count > 0:
            raise BadRow("chat_has_tool_call")
        if kind == "tool":
            if call_count < min_calls:
                raise BadRow("too_few_calls")
            if call_count > 0 and not tools:
                st = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
                if (
                    EMPTY_TOOLS_RE.search(st)
                    or not BAKED_DEFS_RE.search(st)
                    or (BAKED_TOOLS_TAG_RE.search(st) and baked_names is None)
                ):
                    raise BadRow("missing_tool_defs")
            if call_count == 0 and len(mask_turns) == len(blocks):
                raise BadRow("bad_tone_no_calls")

        n_tok = len(tokenizer(text, add_special_tokens=False).input_ids)
        if n_tok < 12 or n_tok > MAX_TOKENS:
            raise BadRow("too_long" if n_tok > MAX_TOKENS else "too_short")
        dk = dedup_key_for(msgs, kind)
        if dk is None:
            raise BadRow("empty_dedup_key")
        if dk in _seen_first_user:
            raise BadRow("duplicate")
        _seen_first_user.add(dk)
        return text, n_tok, mask_turns, nl_loss_tok
    except BadRow as e:
        drop(source, str(e))
        return None
    except Exception as e:
        drop(source, f"template:{type(e).__name__}")
        return None


def make_row(res, source, group):
    t, nt, mt, nl = res
    return {
        "text": t,
        "mask_turns": mt,
        "has_masked_turns": bool(mt),
        "source": source,
        "group": group,
        "n_tok": nt,
        "nl_loss_tok": nl,
    }


def emit_chat(
    msgs,
    source,
    group="human",
    allow_tools=True,
    force_tools=False,
    check_tone=False,
    allow_long_fmt=False,
    p_tools: Optional[float] = None,
):
    """Validate one plain chat. Returns a dataset row, or None if rejected."""
    msgs = [dict(m) for m in msgs if m["role"] != "system"]
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 2 or msgs[0]["role"] != "user":
        drop(source, "turn_structure")
        return None
    if any(len(m["content"]) > (3500 if allow_long_fmt else 2000) for m in msgs):
        drop(source, "too_long_turn")
        return None
    if not is_english_text(msgs[0]["content"]):
        drop(source, "non_english")
        return None
    prob = (
        p_tools
        if p_tools is not None
        else (P_LONG_WITH_TOOLS if allow_long_fmt else P_CHAT_WITH_TOOLS)
    )
    use_tools = force_tools or (allow_tools and (random.random() < prob))
    tools = list(STUDIO_TOOLS) if use_tools else None
    st = _pick_studio_sys() if use_tools else pick_system(CHAT_SYS)
    if st:
        msgs.insert(0, {"role": "system", "content": st})
    res = render(
        msgs, tools, source, "chat", check_chat_tone=check_tone, allow_long_fmt=allow_long_fmt
    )
    return make_row(res, source, group) if res else None


_ROLE_ALIASES = {
    "human": "user",
    "gpt": "assistant",
    "model": "assistant",
    "function": "tool",
    "observation": "tool",
}


def _is_noisy(output: str) -> bool:
    return bool(BASE64_RE.search(output)) or output.count("Traceback (most recent call last)") > 2


def _clean_tool_output(output: str, limit: int) -> str:
    if _is_noisy(output):
        raise BadRow("noisy_tool_output")
    return truncate_tool_output(output, limit=limit)


def _raw_tool_calls(message: dict) -> Any:
    """Find the tool calls on a source message, in either of the two common formats."""
    calls = message.get("tool_calls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except Exception:
            raise BadRow("bad_tool_calls_str")
    if not calls and message.get("function_call") is not None:
        call = message["function_call"]
        if isinstance(call, str):
            try:
                call = json.loads(call)
            except Exception:
                raise BadRow("bad_fn_call_str")
        calls = call if isinstance(call, list) else [call]
    return calls


def _convert_messages(
    raw_msgs, resp_limit: int, replace_system: bool, blank_call_prose: bool
) -> list:
    """Convert a source conversation to system/user/assistant/tool messages."""
    msgs = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        raw_role = m.get("role") or m.get("from") or ""
        role = _ROLE_ALIASES.get(raw_role, raw_role)
        if role not in ("system", "user", "assistant", "tool"):
            raise BadRow(f"unknown_role:{role}")
        if role == "system" and replace_system:
            continue
        content = content_to_str(m["content"] if "content" in m else m.get("value"))

        # Some datasets put tool results inside a user turn.
        if role == "user" and "<tool_response>" in content:
            if responses := TOOL_RESP_WRAP_RE.findall(content):
                for response in responses:
                    msgs.append(
                        {
                            "role": "tool",
                            "content": _clean_tool_output(response.strip(), resp_limit),
                        }
                    )
                continue

        if role == "assistant":
            content = rename_in_text(strip_think(content))
        elif role == "system":
            content = rename_in_system(content)
        elif role == "tool":
            content = _clean_tool_output(content, resp_limit)

        new = {"role": role, "content": content}
        if role == "assistant":
            calls = _raw_tool_calls(m)
            if isinstance(calls, list) and calls:
                if normalized := normalize_tool_calls(calls):
                    new["tool_calls"] = normalized
                    if blank_call_prose:
                        new["content"] = ""
        if role == "tool" and m.get("name"):
            new["name"] = sanitize_tool_name(m["name"])
        msgs.append(new)
    return msgs


def _reads_unmentioned_file(msgs: list) -> bool:
    """True if the first Python call loads data that the user never mentioned."""
    user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
    first_code = next(
        (
            str(tc["function"]["arguments"].get("code", ""))
            for m in msgs
            for tc in (m.get("tool_calls") or [])
            if tc["function"]["name"] == "python"
        ),
        "",
    )
    return bool(CSV_READ_RE.search(first_code)) and not USER_FILE_RE.search(user_text)


def _has_extra_python_args(msgs: list) -> bool:
    return any(
        tc["function"]["name"] == "python" and set(tc["function"]["arguments"]) != {"code"}
        for m in msgs
        for tc in (m.get("tool_calls") or [])
    )


def emit_tool(
    raw_msgs,
    raw_tools,
    source,
    min_calls=1,
    require_code_arg=False,
    convert_fa=False,
    check_csv_leak=False,
    unwrap_math=False,
    allow_end_on_tool_call=False,
    resp_limit=TOOL_RESPONSE_MAX_CHARS,
    replace_system=False,
    blank_call_prose=True,
    prune_tools=False,
):
    """Validate one tool-use conversation. Returns a dataset row, or None if rejected."""
    try:
        tools = normalize_tools(raw_tools) if raw_tools else None
        msgs = _convert_messages(raw_msgs, resp_limit, replace_system, blank_call_prose)

        if convert_fa:
            msgs = convert_final_answer(msgs)
            if msgs is None:
                raise BadRow("bad_final_answer")
        msgs = merge_same_role(msgs)
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()

        if len(msgs) < 2:
            raise BadRow("too_few_turns")
        first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        if not is_english_text(first_user):
            raise BadRow("non_english")
        if not check_sequence(msgs):
            raise BadRow("bad_sequence")
        if check_csv_leak and _reads_unmentioned_file(msgs):
            raise BadRow("unmentioned_csv")
        if require_code_arg and _has_extra_python_args(msgs):
            raise BadRow("python_args_mismatch")
        if unwrap_math and not msgs[-1].get("tool_calls"):
            answer = unwrap_boxed(msgs[-1]["content"])
            if LATEX_HEAVY_RE.search(answer):
                raise BadRow("heavy_latex")
            msgs[-1]["content"] = answer
        if tools and prune_tools:
            tools = prune_tools_to_used(tools, msgs, 4)
        if tools and not validate_structured(
            msgs, tools, allow_end_on_tool_call=allow_end_on_tool_call
        ):
            raise BadRow("schema_validation_failed")

        if not msgs or msgs[0]["role"] != "system":
            names = {t["function"]["name"] for t in tools} if tools else set()
            system = (
                _pick_studio_sys()
                if (names and names <= STUDIO_TOOL_NAMES)
                else pick_system(AGENT_SYS_GENERIC)
            )
            if system:
                msgs.insert(0, {"role": "system", "content": system})
        res = render(
            msgs,
            tools,
            source,
            "tool",
            min_calls=min_calls,
            allow_end_on_tool_call=allow_end_on_tool_call,
        )
        return make_row(res, source, "tool") if res else None
    except BadRow as e:
        drop(source, str(e))
        return None


def parse_two_speaker(raw: str) -> Optional[List[Dict[str, str]]]:
    """Turn a "name: text" dialogue between two people into messages."""
    turns, last, speakers = [], None, set()
    for line in (raw or "").splitlines():
        if not (line := line.strip()):
            continue
        if m := SPEAKER_LINE_RE.match(line):
            spk, txt = m.group(1).strip(), m.group(2).strip()
            speakers.add(spk)
            if spk == last and turns:
                turns[-1] += "\n" + txt
            else:
                turns.append(txt)
                last = spk
        elif turns:
            turns[-1] += " " + line
    if len(speakers) != 2 or len(turns) < 2:
        return None
    if random.random() < 0.5 and len(turns) >= 3:
        turns = turns[1:]
    if len(turns) % 2 == 1:
        turns = turns[:-1]
    if len(turns) < 2:
        return None
    msgs = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": t.strip()}
        for i, t in enumerate(turns)
    ]
    asst = [m["content"] for m in msgs if m["role"] == "assistant"]
    return None if sum(is_lazy(t) for t in asst) / len(asst) > 0.5 else msgs


def cap_by_tokens(rows, tok_budget):
    """Keep rows, in order, until the token budget is reached."""
    kept, acc = [], 0
    for r in rows:
        if acc + r["n_tok"] > tok_budget:
            break
        kept.append(r)
        acc += r["n_tok"]
    return kept


def safe_run(name, fn):
    """Run one loader, recording it in FAILED if it raises or returns nothing."""
    print(f"→ {name} ...", flush=True)
    try:
        rows = fn()
        if not rows:
            FAILED.append(name)
        print(
            f"  ✓ {name}: {len(rows):,} ({sum(r['n_tok'] for r in rows) / 1e6:.2f}M raw, {sum(r['nl_loss_tok'] for r in rows) / 1e6:.2f}M NL) {dict(TONE_STATS[name]) or ''} | drops={dict(DROPS[name].most_common(4))}",
            flush=True,
        )
        return rows
    except Exception as e:
        FAILED.append(name)
        print(f"  ✗ {name} FAILED ({type(e).__name__}: {e})", flush=True)
        return []
