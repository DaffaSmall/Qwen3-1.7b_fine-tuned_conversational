#!/usr/bin/env python
"""Quick smoke test of the trained model: chat tone and tool selection."""

from unsloth import FastLanguageModel  # import unsloth before transformers/torch users

import gc
import json
import os
import re

import torch

from dsgen.config import STUDIO_TOOLS

MODEL_PATH = os.environ.get("EVAL_MODEL", "qwen3-1.7b-final-lora")

SYSTEM_PROMPT = (
    "The current date is 2026-12-21.\n\n"
    "You talk like a real person texting—natural, direct, no corporate AI filler. "
    "Use web_search, python, or terminal whenever needed."
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
AI_ISM_RE = re.compile(
    r"\b(certainly|i['’]?d be happy|as an ai|hope this helps|great question|"
    r"don['’]?t have access to real-?time|lacks enough context)\b",
    re.I,
)


def make_tool(name, description, properties, required):
    """Build a tool schema. properties maps each argument name to its JSON type."""
    parameters = {
        "type": "object",
        "properties": {arg: {"type": kind} for arg, kind in properties.items()},
        "required": required,
    }
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


CODE_ARGS = {"code": "string", "background": "boolean"}
COMMAND_ARGS = {"command": "string", "background": "boolean"}

WEB_SEARCH = make_tool(
    "web_search",
    "Search the web and fetch page content.",
    {"query": "string", "url": "string", "start": "integer"},
    [],
)
PYTHON_WINDOWS = make_tool("python", "Execute Python code on Windows.", CODE_ARGS, ["code"])
PYTHON_POSIX = make_tool("python", "Execute Python code.", CODE_ARGS, ["code"])
TERMINAL_CMD = make_tool(
    "terminal",
    "Execute a Windows cmd command. The shell is cmd, not bash: chain with &&, "
    "double quotes only, relative paths.",
    COMMAND_ARGS,
    ["command"],
)
TERMINAL_BASH = make_tool(
    "terminal",
    "Execute a bash command. Chain with && and use relative paths.",
    COMMAND_ARGS,
    ["command"],
)
CMD_TOOLS = [WEB_SEARCH, PYTHON_WINDOWS, TERMINAL_CMD]
BASH_TOOLS = [WEB_SEARCH, PYTHON_POSIX, TERMINAL_BASH]

# (use system prompt, tools, expected tool or None, user message)
PROBES = [
    (False, None, None, "yo whats good"),
    (False, None, None, "rough day at work, finally home"),
    (True, CMD_TOOLS, None, "lol my cat knocked a glass off the table"),
    (True, CMD_TOOLS, None, "tacos or pizza tonight?"),
    (True, CMD_TOOLS, "web_search", "current price of ethereum right now"),
    (True, CMD_TOOLS, "web_search", "any major earthquakes reported in the last 24 hours"),
    (True, CMD_TOOLS, "web_search", "when is the next spacex launch"),
    (True, CMD_TOOLS, "python", "what is 987234 / 234?"),
    (True, CMD_TOOLS, "python", "if i invest $500 monthly at 7% for 10 years how much total?"),
    (True, CMD_TOOLS, "python", "sha256 of hello world"),
    (True, CMD_TOOLS, "terminal", "check what process is using port 8080"),
    (True, CMD_TOOLS, "terminal", "check free disk space on my drives"),
    (True, BASH_TOOLS, "terminal", "find all .log files in logs folder using bash"),
    (True, BASH_TOOLS, "terminal", "check disk space on / using bash"),
]

# Explanations that must be answered directly even though tools are attached.
CONCEPT_PROBES = [
    "explain in detail how sourdough fermentation works from starter to baking",
    "can you explain how transformers work in machine learning?",
    "mechanical vs membrane keyboards, what's the actual difference?",
]
CONCEPT_SAMPLES = 3


def load_model():
    gc.collect()
    torch.cuda.empty_cache()
    model, tokenizer = FastLanguageModel.from_pretrained(
        MODEL_PATH, max_seq_length=4096, dtype=torch.float16, load_in_4bit=False
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def generate(
    model, tokenizer, messages, tools, temperature=0.2, thinking=False, max_new_tokens=180
):
    """Generate one reply, flattened to a single line."""
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.8,
        repetition_penalty=1.1,
        do_sample=True,
    )
    new_tokens = output[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=False).replace("\n", " ").strip()


def called_tool(calls, expected):
    """True if the first tool call is valid JSON naming the expected tool."""
    try:
        return json.loads(calls[0]).get("name") == expected
    except (IndexError, ValueError, AttributeError):
        return False


def main():
    model, tokenizer = load_model()
    system = {"role": "system", "content": SYSTEM_PROMPT}
    tool_passes = false_calls = isms = 0

    for use_system, tools, expected, question in PROBES:
        messages = ([system] if use_system else []) + [{"role": "user", "content": question}]
        reply = generate(model, tokenizer, messages, tools, 0.2 if expected else 0.7)
        calls = TOOL_CALL_RE.findall(reply)
        isms += len(AI_ISM_RE.findall(reply))

        if expected:
            passed = called_tool(calls, expected)
            tool_passes += passed
            status = "PASS" if passed else "FAIL"
        elif use_system:  # tools are available but should not be used
            false_calls += bool(calls)
            status = "FAIL(tool)" if calls else "PASS"
        else:
            status = "CHAT"
        print(f"[{status:10s}] {question[:38]:38s} -> {reply[:130]}")

    # Does it answer sensibly after getting a tool result?
    search_call = {
        "type": "function",
        "function": {"name": "web_search", "arguments": {"query": "weather jakarta"}},
    }
    tool_reply = generate(
        model,
        tokenizer,
        [
            system,
            {"role": "user", "content": "weather in jakarta rn?"},
            {"role": "assistant", "content": "", "tool_calls": [search_call]},
            {
                "role": "tool",
                "content": "Title: Jakarta Weather\nURL: https://example.com\nSnippet: 31C, partly cloudy, humidity 72%.",
            },
        ],
        CMD_TOOLS,
        0.7,
    )
    thinking_reply = generate(
        model,
        tokenizer,
        [system, {"role": "user", "content": "check what windows version i am running"}],
        CMD_TOOLS,
        0.2,
        thinking=True,
        max_new_tokens=220,
    )
    long_reply = generate(
        model,
        tokenizer,
        [
            {
                "role": "user",
                "content": "explain in detail how sourdough fermentation works from starter to baking",
            }
        ],
        None,
        0.7,
        max_new_tokens=450,
    )
    isms += len(AI_ISM_RE.findall(tool_reply)) + len(AI_ISM_RE.findall(long_reply))

    # Same tool schemas Unsloth Studio sends, with and without a system prompt.
    concept_calls = concept_total = 0
    print()
    for question in CONCEPT_PROBES:
        for use_system in (False, True):
            messages = ([system] if use_system else []) + [{"role": "user", "content": question}]
            replies = [
                generate(model, tokenizer, messages, STUDIO_TOOLS, 0.7, max_new_tokens=450)
                for _ in range(CONCEPT_SAMPLES)
            ]
            fired = sum("<tool_call>" in reply for reply in replies)
            concept_calls += fired
            concept_total += len(replies)
            isms += sum(len(AI_ISM_RE.findall(reply)) for reply in replies)
            words = [len(r.split()) for r in replies if "<tool_call>" not in r]
            print(
                f"[{'FAIL(tool)' if fired else 'PASS':10s}] {question[:38]:38s} "
                f"system={'yes' if use_system else 'no '} calls={fired}/{len(replies)} words={words}"
            )

    expected_tools = sum(1 for probe in PROBES if probe[2])
    should_not_call = sum(1 for probe in PROBES if probe[0] and not probe[2])
    print(f"\n[tool_reply] {tool_reply[:160]}")
    print(f"[think_on  ] {thinking_reply[:160]}")
    print(f"[long_check] words={len(long_reply.split())} | {long_reply[:260]}")
    print(
        f"SCORE: tools={tool_passes}/{expected_tools} | false_tools={false_calls}/{should_not_call} | "
        f"concept_false_tools={concept_calls}/{concept_total} | isms={isms}"
    )


if __name__ == "__main__":
    main()
