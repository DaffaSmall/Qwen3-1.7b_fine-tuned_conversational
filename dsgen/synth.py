"""Generate synthetic tool-use conversations with a local teacher model.

Pass 1 asks the teacher for JSON describing each conversation. Python snippets are
then run for real, and pass 2 asks the teacher to reply using their actual output.
"""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict

from .config import (
    BAD_TONE_RE,
    BASH_STUDIO_TOOLS,
    STUDIO_TOOLS,
    SYNTH_FILE,
    TERM_BASH_RE,
    TERM_CMD_ONLY_RE,
)
from .sandbox import _run_py_safe
from .synth_server import TeacherServers
from .synth_tasks import (
    _BASH_ERRS,
    _CMD_ERRS,
    _NET_ERRS,
    _gen_bash_task,
    _gen_cmd_task,
    _gen_direct_subj,
    _gen_fetch_subj,
    _gen_py_task,
    _gen_ws_subj,
    _style,
)
from .utils import _grounded, _parse_json_obj, _synth_user_ok

SYSTEM_PROMPT = (
    "You generate realistic training rows as compact JSON. Follow the schema strictly. "
    "Casual human texting replies only—no markdown, no LaTeX, no corporate AI filler. "
    "Do NOT put usernames in user_message, and do NOT put CLI tool names in parentheses "
    "inside user_message. Include the specific port/file/folder/domain/city/number in "
    "user_message so every prompt is unique."
)


# ---------------------------------------------------------------------------
# Prompts. Each request is (system, user, max_tokens, temperature, json_mode).
# ---------------------------------------------------------------------------


def _build_prompt(intro: str, i: int, schema: str, extra: str = "") -> str:
    """Assemble the parts every pass 1 prompt shares."""
    return (
        f"{intro}. Tone hint (do not quote it): {_style(i)}.{extra} "
        f"Seed={i}. Output JSON {{{schema}}}."
    )


def _json_request(prompt: str, max_tokens: int, temperature: float) -> tuple:
    return (SYSTEM_PROMPT, prompt, max_tokens, temperature, True)


def _web_search_request(i: int) -> tuple:
    schema = (
        '"user_message":"natural specific question","query":"concise search query",'
        f'"title":"page title","url":"https://example.com/{i}",'
        '"snippet":"short snippet with numbers",'
        '"reply":"1-2 sentence casual reply including key numbers"'
    )
    prompt = _build_prompt(f'Topic: "{_gen_ws_subj(i)}"', i, schema)
    return _json_request(prompt, 250, 0.92)


def _fetch_request(i: int) -> tuple:
    schema = (
        '"user_message":"natural specific question","query":"search query",'
        f'"title":"page title","url":"https://example.com/{i}/article",'
        '"snippet":"teaser without final answer",'
        '"page_text":"detailed page excerpt with exact facts/numbers",'
        '"reply":"1-2 sentence casual reply with exact answer"'
    )
    prompt = _build_prompt(
        f'Deep lookup topic: "{_gen_fetch_subj(i)}"',
        i,
        schema,
        extra=" Ask for specific details from the page.",
    )
    return _json_request(prompt, 450, 0.90)


def _cmd_request(i: int) -> tuple:
    schema = (
        '"user_message":"natural 4-12 word request","command":"exact Windows cmd command",'
        '"stdout":"short output","reply":"1-2 sentence casual reply"'
    )
    prompt = _build_prompt(
        f'Windows cmd task: "{_gen_cmd_task(i)}"',
        i,
        schema,
        extra=" Use Windows cmd syntax (double quotes only, chain with &&, "
        "relative paths, NOT bash).",
    )
    return _json_request(prompt, 240, 0.90)


def _bash_request(i: int) -> tuple:
    schema = (
        '"user_message":"natural 4-12 word request","command":"exact bash command",'
        '"stdout":"short output","reply":"1-2 sentence casual reply"'
    )
    prompt = _build_prompt(
        f'Linux/POSIX bash task: "{_gen_bash_task(i)}"',
        i,
        schema,
        extra=" Use standard bash syntax (chain with &&, relative paths, NOT Windows cmd).",
    )
    return _json_request(prompt, 240, 0.90)


def _python_request(i: int) -> tuple:
    schema = (
        '"user_message":"natural math/code question including the exact numbers",'
        '"code":"short Python 3 code using print() and stdlib only"'
    )
    prompt = _build_prompt(f'Task: "{_gen_py_task(i)}"', i, schema)
    return _json_request(prompt, 220, 0.92)


def _direct_request(i: int) -> tuple:
    schema = '"user_message":"natural casual message","reply":"1-sentence human text reply"'
    prompt = _build_prompt(f'Topic: "{_gen_direct_subj(i)}"', i, schema)
    return _json_request(prompt, 130, 0.92)


def _error_kind(i: int) -> str:
    return ("ws", "cmd", "bash")[i % 3]


def _error_request(i: int, counts: Dict[str, int]) -> tuple:
    """A request for a tool call that fails, cycling web search, cmd and bash."""
    kind = _error_kind(i)
    j = i // 3  # i itself only reaches a third of each list, since kind is i % 3
    honest = "1-sentence honest casual reply"
    no_sorry = "(do not start with I'm sorry)"
    if kind == "ws":
        error = _NET_ERRS[j % len(_NET_ERRS)]
        intro = f'Web search that FAILS: "{_gen_ws_subj(counts["ws"] + j)}"'
        request_desc, arg_desc = "natural 4-12 word question", "concise search query"
        reply_desc = f"{honest} {no_sorry}"
    else:
        if kind == "cmd":
            error = _CMD_ERRS[j % len(_CMD_ERRS)]
            intro = (
                f'Windows cmd task that FAILS locally: "{_gen_cmd_task(counts["term_cmd"] + j)}"'
            )
            arg_desc = "exact Windows cmd command"
        else:
            error = _BASH_ERRS[j % len(_BASH_ERRS)]
            intro = f'Bash task that FAILS locally: "{_gen_bash_task(counts["term_bash"] + j)}"'
            arg_desc = "exact bash command"
        request_desc = "natural 4-12 word request"
        reply_desc = f"{honest} blaming local error, not network {no_sorry}"
    schema = (
        f'"user_message":"{request_desc}","arg":"{arg_desc}","err":"{error}","reply":"{reply_desc}"'
    )
    prompt = (
        f'{intro}. Error: "{error}". Tone hint (do not quote it): {_style(i)}. '
        f"Seed={i}. Output JSON {{{schema}}}."
    )
    return _json_request(prompt, 200, 0.90)


def _python_reply_request(user: str, stdout: str) -> tuple:
    prompt = (
        f'User asked: "{user}"\nPython stdout: "{stdout}"\n'
        "Write ONLY a 1-sentence casual texting reply using the exact number(s) from stdout "
        "(no markdown, no LaTeX, no JSON)."
    )
    return (SYSTEM_PROMPT, prompt, 90, 0.5, False)


# ---------------------------------------------------------------------------
# Turning teacher replies into validated conversations
# ---------------------------------------------------------------------------


def _call(name: str, **arguments) -> dict:
    """An assistant turn containing one tool call."""
    function = {"name": name, "arguments": arguments}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": function}],
    }


def _result(content: str) -> dict:
    return {"role": "tool", "content": content}


def _user(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


class _Recorder:
    """Collects accepted conversations and counts why the others were rejected."""

    def __init__(self):
        self.lines = []
        self.written = Counter()
        self.dropped = Counter()

    def parse(self, raw: str, tag: str, *keys: str):
        """Return the reply as a dict if every key is a non-empty string, else None."""
        obj = _parse_json_obj(raw)
        if obj and all(isinstance(obj.get(k), str) and obj[k].strip() for k in keys):
            return obj
        self.dropped[f"{tag}_bad_json"] += 1
        return None

    def add(self, messages, source, group="tool", tools=STUDIO_TOOLS):
        record = {"messages": messages, "tools": tools, "source": source, "group": group}
        self.lines.append(json.dumps(record, ensure_ascii=False) + "\n")
        self.written[source] += 1

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as out:
            out.writelines(self.lines)


def _add_web_search(rec: _Recorder, raw: str) -> None:
    j = rec.parse(raw, "ws", "user_message", "query", "title", "url", "snippet", "reply")
    if not j:
        return
    user, query = j["user_message"].strip(), j["query"].strip()
    result = (
        f"Title: {j['title'].strip()}\nURL: {j['url'].strip()}\n"
        f"Snippet: {j['snippet'].strip()[:600]}"
    )
    if not _synth_user_ok(user, "synth_web_search", query):
        rec.dropped["ws_user"] += 1
    elif not _grounded(j["reply"], result, user):
        rec.dropped["ws_ground"] += 1
    else:
        messages = [
            _user(user),
            _call("web_search", query=query),
            _result(result),
            _assistant(j["reply"].strip()),
        ]
        rec.add(messages, "synth_web_search")


def _add_fetch(rec: _Recorder, raw: str) -> None:
    j = rec.parse(
        raw, "wsu", "user_message", "query", "title", "url", "snippet", "page_text", "reply"
    )
    if not j:
        return
    user, query = j["user_message"].strip(), j["query"].strip()
    result = (
        f"Title: {j['title'].strip()}\nURL: {j['url'].strip()}\n"
        f"Snippet: {j['snippet'].strip()[:300]}"
    )
    page = j["page_text"].strip()[:900]
    if not _synth_user_ok(user, "synth_ws_fetch", query):
        rec.dropped["wsu_user"] += 1
    elif not _grounded(j["reply"], result + "\n" + page, user):
        rec.dropped["wsu_ground"] += 1
    else:
        messages = [
            _user(user),
            _call("web_search", query=query),
            _result(result),
            _call("web_search", url=j["url"].strip()),
            _result(page),
            _assistant(j["reply"].strip()),
        ]
        rec.add(messages, "synth_ws_fetch")


def _add_terminal(rec: _Recorder, raw: str, shell: str) -> None:
    """shell is "cmd" or "bash"; commands written for the other shell are rejected."""
    j = rec.parse(raw, shell, "user_message", "command", "stdout", "reply")
    if not j:
        return
    user, command = j["user_message"].strip(), j["command"].strip()
    if shell == "cmd":
        source, wrong_shell, tools = "synth_terminal_cmd", TERM_BASH_RE, STUDIO_TOOLS
        drop_reason = "cmd_user_or_bash"
    else:
        source, wrong_shell, tools = "synth_terminal_bash", TERM_CMD_ONLY_RE, BASH_STUDIO_TOOLS
        drop_reason = "bash_user_or_cmd"
    if not _synth_user_ok(user, source) or wrong_shell.search(command):
        rec.dropped[drop_reason] += 1
    elif not _grounded(j["reply"], j["stdout"], user):
        rec.dropped[f"{shell}_ground"] += 1
    else:
        messages = [
            _user(user),
            _call("terminal", command=command),
            _result(j["stdout"].strip()[:800]),
            _assistant(j["reply"].strip()),
        ]
        rec.add(messages, source, tools=tools)


def _add_recovery(rec: _Recorder, raw: str, kind: str) -> None:
    j = rec.parse(raw, "err", "user_message", "arg", "err", "reply")
    if not j:
        return
    user, arg, reply = j["user_message"].strip(), j["arg"].strip(), j["reply"].strip()
    if not _synth_user_ok(user, "synth_recovery") or BAD_TONE_RE.search(reply):
        rec.dropped["err_user"] += 1
    elif kind == "cmd" and TERM_BASH_RE.search(arg):
        rec.dropped["err_bashism"] += 1
    elif kind == "bash" and TERM_CMD_ONLY_RE.search(arg):
        rec.dropped["err_cmdism"] += 1
    else:
        call = _call("web_search", query=arg) if kind == "ws" else _call("terminal", command=arg)
        error = json.dumps({"error": j["err"].strip()[:200]})
        tools = BASH_STUDIO_TOOLS if kind == "bash" else STUDIO_TOOLS
        rec.add(
            [_user(user), call, _result(error), _assistant(reply)], "synth_recovery", tools=tools
        )


def _add_direct(rec: _Recorder, raw: str) -> None:
    j = rec.parse(raw, "dir", "user_message", "reply")
    if not j:
        return
    user = j["user_message"].strip()
    if not _synth_user_ok(user, "synth_direct"):
        rec.dropped["dir_user"] += 1
    else:
        rec.add([_user(user), _assistant(j["reply"].strip())], "synth_direct", "human")


def _add_python(rec: _Recorder, user: str, code: str, stdout: str, reply: str) -> None:
    if not reply or len(reply) > 300:
        return
    if not _synth_user_ok(user, "synth_python"):
        rec.dropped["py_user"] += 1
    elif not _grounded(reply, stdout, user):
        rec.dropped["py_ground"] += 1
    else:
        messages = [
            _user(user),
            _call("python", code=code),
            _result(stdout),
            _assistant(reply.strip()),
        ]
        rec.add(messages, "synth_python")


def _run_snippets(rec: _Recorder, raw_replies: list) -> list:
    """Run each generated snippet. Returns (user, code, stdout) for those that printed."""
    parsed = [
        (j["user_message"].strip(), j["code"].strip())
        for raw in raw_replies
        if (j := rec.parse(raw, "py", "user_message", "code"))
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(lambda item: _run_py_safe(item[1]), parsed))
    return [(user, code, out) for (user, code), out in zip(parsed, outputs) if out]


def run_synth(counts: Dict[str, int], n_gpus: int, out_path: str = SYNTH_FILE) -> None:
    """Generate all synthetic conversations and write them to out_path as JSONL."""
    batches = {
        "ws": [_web_search_request(i) for i in range(counts["ws"])],
        "ws_url": [_fetch_request(i) for i in range(counts["ws_url"])],
        "term_cmd": [_cmd_request(i) for i in range(counts["term_cmd"])],
        "term_bash": [_bash_request(i) for i in range(counts["term_bash"])],
        "py": [_python_request(i) for i in range(counts["py"])],
        "err": [_error_request(i, counts) for i in range(counts["err"])],
        "dir": [_direct_request(i) for i in range(counts["dir"])],
    }
    rec = _Recorder()

    with TeacherServers(n_gpus) as servers:
        # Pass 1: send everything as one batch, then split the replies back up.
        requests = [request for batch in batches.values() for request in batch]
        replies = iter(servers.run_batch(requests, f"Synth Pass 1 ({servers.total_slots} slots)"))
        raw = {name: [next(replies) for _ in batch] for name, batch in batches.items()}

        # Pass 2: reply to the real output of the Python snippets.
        snippets = _run_snippets(rec, raw["py"])
        python_replies = servers.run_batch(
            [_python_reply_request(user, out) for user, _, out in snippets], "Synth Pass 2 Python"
        )

    for reply in raw["ws"]:
        _add_web_search(rec, reply)
    for reply in raw["ws_url"]:
        _add_fetch(rec, reply)
    for reply in raw["term_cmd"]:
        _add_terminal(rec, reply, "cmd")
    for reply in raw["term_bash"]:
        _add_terminal(rec, reply, "bash")
    for i, reply in enumerate(raw["err"]):
        _add_recovery(rec, reply, _error_kind(i))
    for reply in raw["dir"]:
        _add_direct(rec, reply)
    for (user, code, out), reply in zip(snippets, python_replies):
        _add_python(rec, user, code, out, reply)

    rec.save(out_path)
    print(
        f"\nSaved synth to {out_path}: {dict(rec.written)} | dropped: {dict(rec.dropped)}",
        flush=True,
    )
