"""Run model-written Python snippets with restrictions.

This is NOT a real security boundary. Run synthesis on a disposable machine.
"""

import ast
import subprocess
import sys
import tempfile
from typing import Optional

_OK_MODULES = {
    "math",
    "random",
    "string",
    "datetime",
    "hashlib",
    "base64",
    "json",
    "statistics",
    "collections",
    "itertools",
    "fractions",
    "decimal",
    "re",
    "secrets",
    "calendar",
    "zoneinfo",
}

_BAD_NAMES = {
    "open",
    "eval",
    "exec",
    "compile",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
}

_BAD_MEMBERS = {"sys", "os", "builtins", "modules", "system", "popen", "codecs", "open", "*"}

# Runs inside the child. The audit hook blocks writes, processes, network and reads outside Python's own files.
# This raises the bar a lot but is NOT a real security boundary: run synth in a disposable VM or container.
_RUNNER = """
import os, sys
import _strptime, base64, calendar, collections, datetime, decimal, fractions, hashlib, itertools
import json, math, random, re, secrets, statistics, string, zoneinfo
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception: pass
ROOTS = tuple(os.path.realpath(p) + os.sep for p in (sys.prefix, sys.base_prefix, "/usr/share/zoneinfo"))
BLOCKED = ("os.", "subprocess.", "socket.", "ctypes.", "shutil.", "urllib.", "webbrowser.", "pty.", "signal.", "mmap.", "sqlite3.", "winreg.", "_winapi.")
def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir"):
        writing = event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if writing or not isinstance(args[0], str) or not (os.path.realpath(args[0]) + os.sep).startswith(ROOTS):
            raise PermissionError(event)
    elif event.startswith(BLOCKED):
        raise PermissionError(event)
sys.addaudithook(hook)
exec(compile(sys.argv[1], "<generated>", "exec"), {"__name__": "__main__"})
"""


def _bad_node(n: ast.AST) -> bool:
    if isinstance(n, ast.Import):
        return any(a.name.split(".")[0] not in _OK_MODULES for a in n.names)
    if isinstance(n, ast.ImportFrom):
        return (n.module or "").split(".")[0] not in _OK_MODULES or any(
            a.name.startswith("_") or a.name in _BAD_MEMBERS for a in n.names
        )
    if isinstance(n, ast.Name):
        return n.id in _BAD_NAMES or (n.id.startswith("__") and n.id != "__name__")
    if isinstance(n, ast.Attribute):
        return n.attr.startswith("_") or n.attr in _BAD_MEMBERS
    return False


def _run_py_safe(code: str) -> Optional[str]:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    if any(_bad_node(n) for n in ast.walk(tree)):
        return None
    with tempfile.TemporaryDirectory() as td:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER, code],
                cwd=td,
                env={},
                capture_output=True,
                text=True,
                errors="replace",
                timeout=3,
            )
        except subprocess.TimeoutExpired:
            return None
    out = (p.stdout or "").strip()
    return out if p.returncode == 0 and out and len(out) <= 800 else None
