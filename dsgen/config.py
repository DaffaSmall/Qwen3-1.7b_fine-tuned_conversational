"""Settings: model names, tool schemas, dataset sizes, prompts and filter patterns."""

import os
import re

HF_OUTPUT_REPO = os.environ.get("HF_OUTPUT_REPO", "YOUR_USERNAME/qwen3-human-agent-mix")
SYNTH_FILE = os.environ.get("SYNTH_FILE", "synth_studio.jsonl")
MODEL_ID = "unsloth/Qwen3-1.7B"
TEACHER_REPO = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
TEACHER_FILE = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
MAX_TOKENS = 4000  # headroom: train_qwen3.align_think adds tokens, training cuts at 4096
SEED = 42
P_CHAT_WITH_TOOLS = 0.30
P_LONG_WITH_TOOLS = 0.55
TOOL_RESPONSE_MAX_CHARS = 6000

_WS_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web and fetch page content. Returns snippets for all results. Use the url parameter to fetch full page text from a specific URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"},
                "url": {
                    "type": "string",
                    "description": "A URL to fetch full page content from (instead of searching). Use this to read a page found in search results.",
                },
                "start": {
                    "type": "integer",
                    "description": "Character offset to read the url's page from, to continue a page that was cut off.",
                },
            },
            "required": [],
        },
    },
}

_PY_TOOL = {
    "type": "function",
    "function": {
        "name": "python",
        "description": "Execute Python code in a sandbox and return stdout/stderr. You are on Windows, and this runs on the user's own machine. Read and write files using relative paths in the current working directory, which persists for this conversation. Any file you create here is kept and shown to the user with a download link, so name the files you created in your reply -- by file name only, since you do not know their absolute path.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The Python code to run"},
                "background": {
                    "type": "boolean",
                    "description": "Set true only for a server or a job that keeps running for minutes: you get a task id after a few seconds and check it with background_task. A call that ends sooner returns its normal result. Calls still running at the time limit move to the background anyway.",
                },
            },
            "required": ["code"],
        },
    },
}

_TERM_CMD_TOOL = {
    "type": "function",
    "function": {
        "name": "terminal",
        "description": "Execute a terminal command and return stdout/stderr. You are on Windows, and this runs on the user's own machine. Read and write files using relative paths in the current working directory, which persists for this conversation. Any file you create here is kept and shown to the user with a download link, so name the files you created in your reply -- by file name only, since you do not know their absolute path. The shell is cmd, running isolated, not bash: send one command per call, chain with &&, use double quotes only, and use relative paths. git, when installed, runs without hooks, a pager or an editor, so pass -m to git commit.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to run"},
                "background": {
                    "type": "boolean",
                    "description": "Set true only for a server or a job that keeps running for minutes: you get a task id after a few seconds and check it with background_task. A call that ends sooner returns its normal result. Calls still running at the time limit move to the background anyway.",
                },
            },
            "required": ["command"],
        },
    },
}

_TERM_BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "terminal",
        "description": "Execute a bash command and return stdout/stderr. Read and write files using relative paths in the current working directory, which persists for this conversation. The shell is bash: send one command per call, chain with &&, and use relative paths.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run"},
                "background": {
                    "type": "boolean",
                    "description": "Set true only for a long-running background job.",
                },
            },
            "required": ["command"],
        },
    },
}

_PY_TOOL_POSIX = {
    "type": "function",
    "function": {
        **_PY_TOOL["function"],
        "description": _PY_TOOL["function"]["description"].replace(
            "You are on Windows, and this runs", "This runs"
        ),
    },
}

STUDIO_TOOLS = [_WS_TOOL, _PY_TOOL, _TERM_CMD_TOOL]
BASH_STUDIO_TOOLS = [_WS_TOOL, _PY_TOOL_POSIX, _TERM_BASH_TOOL]
STUDIO_TOOL_NAMES = {t["function"]["name"] for t in STUDIO_TOOLS}

PRESETS = {
    "standard": {
        "tool_budget": 45_000_000,
        "synth_counts": {
            "ws": 800,
            "ws_url": 300,
            "term_cmd": 600,
            "term_bash": 450,
            "py": 900,
            "err": 360,
            "dir": 300,
        },
        "scans": {"toucan": 300_000, "toolmind": 40_000, "agentforge": 60_000},
        "caps": {
            "samsum": 12_000,
            "dialogsum": 12_000,
            "blended_skill_talk": 6_800,
            "topical_chat": 6_000,
            "dailydialog": 5_000,
            "empathetic": 6_000,
            "shp": 6_000,
            "shp_long": 2_500,
            "discord": 9_000,
            "no_robots": 2_000,
            "oasst2": 2_500,
            "nemotron_search": 3_000,
            "toucan_search": 6_000,
            "jupyter_agent": 6_000,
            "retool_rewrite": 1_800,
            "data_agent_sft": 2_000,
            "looptool": 6_000,
            "hardgen_bfcl": 3_000,
            "toolmind": 5_000,
            "agentforge_rec": 6_000,
            "toucan_mcp": 4_000,
            "pyromind_short": 3_000,
            "toolace_sft": 2_000,
            "xlam_sft": 2_000,
        },
        "sub": {
            "shp": 5_000_000,
            "jupyter": 6_000_000,
            "nemotron": 7_000_000,
            "pyromind": 3_500_000,
        },
        "s2": {
            "discord": 4_500,
            "samsum": 4_000,
            "dialogsum": 3_000,
            "blended_skill_talk": 3_000,
            "shp": 2_500,
            "shp_long": 1_200,
            "empathetic": 1_500,
            "dailydialog": 1_000,
            "topical_chat": 500,
            "no_robots": 1_200,
            "oasst2": 1_500,
            "nemotron_search": 800,
            "toucan_search": 500,
            "data_agent_sft": 200,
            "jupyter_agent": 800,
            "retool_rewrite": 250,
            "looptool": 700,
            "toolmind": 600,
            "agentforge_rec": 700,
            "synth_web_search": 300,
            "synth_ws_fetch": 120,
            "synth_python": 280,
            "synth_terminal_cmd": 250,
            "synth_terminal_bash": 150,
            "synth_recovery": 120,
            "synth_direct": 120,
        },
    },
    "full45": {
        "tool_budget": 95_000_000,
        "synth_counts": {
            "ws": 1_600,
            "ws_url": 600,
            "term_cmd": 1_200,
            "term_bash": 900,
            "py": 1_800,
            "err": 750,
            "dir": 600,
        },
        "scans": {"toucan": 600_000, "toolmind": 100_000, "agentforge": 100_000},
        "caps": {
            "samsum": 14_700,
            "dialogsum": 13_500,
            "blended_skill_talk": 6_800,
            "topical_chat": 10_800,
            "dailydialog": 10_000,
            "empathetic": 12_000,
            "shp": 15_000,
            "shp_long": 3_500,
            "discord": 24_000,
            "no_robots": 3_000,
            "oasst2": 3_500,
            "nemotron_search": 6_000,
            "toucan_search": 8_000,
            "jupyter_agent": 12_000,
            "retool_rewrite": 3_500,
            "data_agent_sft": 3_000,
            "looptool": 12_000,
            "hardgen_bfcl": 5_000,
            "toolmind": 16_000,
            "agentforge_rec": 14_000,
            "toucan_mcp": 12_000,
            "pyromind_short": 4_500,
            "toolace_sft": 3_000,
            "xlam_sft": 3_000,
        },
        "sub": {
            "shp": 10_000_000,
            "jupyter": 14_000_000,
            "nemotron": 11_000_000,
            "pyromind": 6_000_000,
        },
        "s2": {
            "discord": 4_500,
            "samsum": 4_000,
            "dialogsum": 4_000,
            "blended_skill_talk": 3_000,
            "shp": 3_000,
            "shp_long": 1_500,
            "empathetic": 2_000,
            "dailydialog": 1_500,
            "topical_chat": 1_000,
            "no_robots": 1_800,
            "oasst2": 2_000,
            "nemotron_search": 1_000,
            "toucan_search": 900,
            "data_agent_sft": 200,
            "jupyter_agent": 1_000,
            "retool_rewrite": 350,
            "looptool": 1_000,
            "toolmind": 900,
            "agentforge_rec": 900,
            "synth_web_search": 600,
            "synth_ws_fetch": 200,
            "synth_python": 600,
            "synth_terminal_cmd": 450,
            "synth_terminal_bash": 300,
            "synth_recovery": 250,
            "synth_direct": 200,
        },
    },
}

TOOL_NAME_MAP = {
    "web-search": "web_search",
    "exa-search-web_search_exa": "web_search",
    "search_web": "web_search",
    "google_search": "web_search",
    "add_and_execute_jupyter_code_cell": "python",
    "code_interpreter": "python",
    "execute_python": "python",
    "run_python": "python",
    "bash": "terminal",
}

CHAT_SYS = [
    "You talk like a real person texting—natural, direct, no corporate AI filler.",
    "text like a normal person. keep it short, casual and honest. no assistant-speak.",
    "You're chatting with a friend over text. Be natural, relaxed, and to the point.",
    "Reply the way a real person would in a text thread: casual, direct, a little informal.",
]
AGENT_SYS_STUDIO = [
    "You talk like a real person texting—natural, direct, no corporate AI filler. Use web_search, python, or terminal whenever you need current info or execution.",
    "text like a normal person, but use your tools (web_search, python, terminal) when you need fresh info or need to run something.",
    "You're a casual, direct texter. If a question needs current info or code/shell execution, call the right tool; otherwise just answer.",
    "Talk naturally, no filler. Reach for web_search / python / terminal only when they actually help.",
]
AGENT_SYS_GENERIC = [
    "You talk like a real person texting—natural, direct, no corporate AI filler. Use the provided tools only when they actually help.",
    "text like a normal person. reach for the available tools if you need them, otherwise just answer casually.",
    "Reply casually and directly. Call the provided tools when needed.",
    "Talk naturally, no filler. Use the supplied functions only when helpful.",
]
CASUAL_OPENERS = [
    "looks like it's {ans}",
    "so it's {ans}",
    "came out to {ans}",
    "it's {ans}",
    "pretty sure it's {ans}",
    "turns out it's {ans}",
    "Looks like it's {ans}.",
    "So that's {ans}.",
    "{ans}, based on the numbers.",
    "Got {ans} for that.",
    "runs out to {ans}",
    "that gives {ans}",
    "you get {ans}",
    "answer's {ans}",
    "ends up being {ans}",
    "should be {ans}",
    "yep, {ans}",
    "{ans}.",
    "calculated {ans}",
    "total is {ans}",
]
STYLES = [
    "all lowercase, super casual texting",
    "brief and direct, normal capitalization",
    "slightly impatient user",
    "uses casual shorthand like rn, tbh, pls, btw",
    "short 1-line question, zero extra context",
    "two-part quick question",
]
SHP_ALLOW = ("askbaking", "askcarguys", "askculinary", "asksciencefiction")
LAZY_REPLIES = {
    "ok",
    "okay",
    "k",
    "kk",
    "lol",
    "lmao",
    "rofl",
    "haha",
    "hahaha",
    "idk",
    "idfk",
    "brb",
    "gtg",
    "yeah",
    "yea",
    "yep",
    "nope",
    "nah",
    "yes",
    "no",
    "cool",
    "nice",
    "same",
    "true",
    "mood",
    "ikr",
    "unc",
    "real",
    "fr",
    "thanks",
    "thx",
    "ty",
}

SLUR_RE = re.compile(
    r"\b(nigger|nigga|faggot|fag|retard|retarded|kike|spic|chink|tranny|kys|kill yourself)s?\b",
    re.I,
)
MENTION_RE = re.compile(r"@\w{2,}")
URL_RE = re.compile(r"(https?://\S+|www\.\S+|discord\.gg/\S+)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}\b")
BAD_TONE_RE = re.compile(
    r"(\b(certainly|great question|i hope this helps|hope this helps|feel free to|"
    r"let me know if|as an ai|language model|i['’]?d be happy to|i apologi[sz]e|"
    r"it['’]?s important to note|in conclusion|delve|i['’]?m sorry|unfortunately|"
    r"i cannot|i['’]?m unable|please provide|could you please|thank you for|"
    r"i understand|is there anything else|how can i (?:help|assist)|"
    r"here (?:is|are)|based on the information|lacks enough context|"
    r"would you like me to|you can check\b.*?\b(?:website|app|exchange))\b|"
    r"(?:don['’]?t|do not) have access to (?:real-?time|live|current)|\$\$)",
    re.I,
)
STYLE_LEAK_RE = re.compile(
    r"(slightly impatient user|super casual texting|normal capitalization|casual shorthand|"
    r"zero extra context|two-part quick question|short 1-line question|all lowercase)",
    re.I,
)
NAME_ONLY_RE = re.compile(r"^[A-Za-z]+(?: [A-Za-z]+)?$")
WORD_RE = re.compile(r"[a-z0-9]{3,}")
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
LATEX_HEAVY_RE = re.compile(r"(\$|\\frac|\\begin\{|\\sum|\\int|\\sqrt\{)")
SPEAKER_LINE_RE = re.compile(r"^\s*(#?[A-Za-z0-9_ -]{1,24}#?)\s*:\s*(.+)$")
CHATML_RE = re.compile(
    r"<\|im_start\|>(system|user|assistant|tool)[ \t]*\n(.*?)<\|im_end\|>", re.DOTALL
)
ASST_BLOCK_RE = re.compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_RESP_WRAP_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
BAKED_TOOLS_TAG_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
BAKED_DEFS_RE = re.compile(
    r"<tools>|<functions>|available (tools|functions)|(tools|functions)\s*:|set of (?:possible )?functions|tool-using",
    re.I,
)
EMPTY_TOOLS_RE = re.compile(r"available tools?\s*:\s*\[\s*\]", re.I)
CSV_READ_RE = re.compile(r"(/kaggle/input|read_csv|read_excel|read_parquet|read_json)", re.I)
USER_FILE_RE = re.compile(
    r"(\.csv|\.xlsx|\.parquet|\.json|file|dataset|table|spreadsheet|column|data\s*frame)", re.I
)
BASE64_RE = re.compile(r"(data:image/|iVBORw0KGgo|/9j/4AAQ|[A-Za-z0-9+/=]{800,})")
TERM_BASH_RE = re.compile(
    r"\b(grep|awk|sed|chmod|chown|sudo|ls\s+-|rm\s+-rf|ps\s+aux|lsof|cat\s+/etc|export\s+\w+=|uname\s+-)\b",
    re.I,
)
TERM_CMD_ONLY_RE = re.compile(
    r"\b(taskkill|tasklist|ipconfig|netstat\s+-ano|findstr|wmic|sc\s+query|systeminfo|certutil|dir\s+/[sb]|del\s+/f)\b",
    re.I,
)
SPECIAL = "<|im_"
