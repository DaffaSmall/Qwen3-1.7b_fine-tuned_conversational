"""Start, query and stop the local llama-server teacher processes."""

import json
import os
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

from .config import TEACHER_FILE, TEACHER_REPO

SLOTS_PER_GPU = 32
CONTEXT_PER_SLOT = 768


def _find_llama_server() -> str:
    cands = [os.environ.get("LLAMA_SERVER_BIN"), shutil.which("llama-server")]
    cands += [str(p) for p in Path("/tmp/llama_bin").rglob("llama-server") if p.is_file()]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("Set LLAMA_SERVER_BIN or run setup_llama.py first.")


def _server_env(llama_bin: str, gpu: int) -> dict:
    root = Path("/tmp/llama_bin")
    dirs = {str(Path(llama_bin).parent)} | (
        {str(p.parent) for p in root.rglob("*.so*")} if root.exists() else set()
    )
    old = os.environ.get("LD_LIBRARY_PATH")
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "LD_LIBRARY_PATH": ":".join(sorted(dirs) + ([old] if old else [])),
    }


class TeacherServers:
    """One llama-server per GPU. Use as a context manager so they are always stopped."""

    def __init__(self, n_gpus: int):
        self.n_gpus = n_gpus
        self.ports = [8001 + i for i in range(n_gpus)]
        self.log_paths = [f"/tmp/synth_srv{i}.log" for i in range(n_gpus)]
        self.total_slots = SLOTS_PER_GPU * n_gpus
        self.procs = []
        self.logs = []

    def __enter__(self):
        llama_bin = _find_llama_server()
        gguf_path = hf_hub_download(TEACHER_REPO, TEACHER_FILE)
        print(
            f"Synth config: {self.n_gpus} GPU(s), {self.total_slots} slots "
            f"(ctx {CONTEXT_PER_SLOT}/slot), ports={self.ports}",
            flush=True,
        )
        # Warning: this stops EVERY llama-server on the machine.
        subprocess.run(["pkill", "-x", "llama-server"], check=False)
        time.sleep(0.5)
        try:
            self._launch(llama_bin, gguf_path)
            self._wait_healthy()
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *exc_info):
        self._stop()

    def _launch(self, llama_bin: str, gguf_path: str) -> None:
        common_args = [
            llama_bin,
            "-m",
            gguf_path,
            "-ngl",
            "99",
            "-fa",
            "on",
            "--jinja",
            "--reasoning",
            "off",
            "--ctx-size",
            str(SLOTS_PER_GPU * CONTEXT_PER_SLOT),
            "--parallel",
            str(SLOTS_PER_GPU),
            "--cont-batching",
            "--batch-size",
            "4096",
            "--ubatch-size",
            "1024",
            "--cache-ram",
            "2048",
            "--slot-prompt-similarity",
            "0.15",
            "--ctx-checkpoints",
            "0",
            "--threads",
            "2",
            "--threads-batch",
            "2",
            "--poll",
            "10",
            "--host",
            "127.0.0.1",
        ]
        self.logs = [open(path, "w") for path in self.log_paths]
        for gpu, port in enumerate(self.ports):
            proc = subprocess.Popen(
                common_args + ["--port", str(port)],
                env=_server_env(llama_bin, gpu),
                stdout=self.logs[gpu],
                stderr=subprocess.STDOUT,
            )
            self.procs.append(proc)

    def _wait_healthy(self) -> None:
        for port, log_path, proc in zip(self.ports, self.log_paths, self.procs):
            for _ in range(180):
                if proc.poll() is not None:
                    print(Path(log_path).read_text()[-1500:])
                    raise RuntimeError(f"llama-server {port} exited ({proc.returncode})")
                try:
                    url = f"http://127.0.0.1:{port}/health"
                    if urllib.request.urlopen(url, timeout=2).status == 200:
                        print(f"  ✓ llama-server {port} ready ({SLOTS_PER_GPU} slots)", flush=True)
                        break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"llama-server {port} timed out")

    def _stop(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        for log in self.logs:
            log.close()

    def _ask(self, index, system, user, max_tokens, temperature, json_mode):
        """Send one chat request. Returns (index, reply); the reply is "" on failure."""
        payload = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
            "cache_prompt": True,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        port = self.ports[index % len(self.ports)]
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
                return index, body["choices"][0]["message"]["content"].strip()
        except Exception:
            return index, ""

    def run_batch(self, requests: list, label: str) -> list:
        """Run requests in parallel and return the replies in the same order."""
        replies, done, start = [""] * len(requests), 0, time.time()
        with ThreadPoolExecutor(max_workers=self.total_slots) as pool:
            futures = [pool.submit(self._ask, i, *req) for i, req in enumerate(requests)]
            for future in as_completed(futures):
                index, text = future.result()
                replies[index] = text
                done += 1
                if done == 1 or done % 50 == 0 or done == len(requests):
                    rate = done / max(1e-3, time.time() - start)
                    eta_minutes = (len(requests) - done) / max(1e-3, rate) / 60
                    print(
                        f"  [{label}] {done}/{len(requests)} ({100 * done / len(requests):.1f}%) "
                        f"| {rate:.2f} it/s | ETA {eta_minutes:.1f}m",
                        flush=True,
                    )
        empty_fraction = sum(not reply for reply in replies) / max(1, len(replies))
        if empty_fraction > 0.15:
            raise RuntimeError(f"{label}: {empty_fraction:.0%} empty replies!")
        return replies
