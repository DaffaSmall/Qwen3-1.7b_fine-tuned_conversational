"""Download prebuilt CUDA llama.cpp binaries for the teacher model."""

import json
import os
import re
import tarfile
import urllib.request
from pathlib import Path

INSTALL_DIR = "/tmp/llama_bin"


def _fetch_release_asset_urls(tag=None):
    headers = {"User-Agent": "Mozilla/5.0"}
    api_url = (
        f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
        if tag
        else "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    )
    try:
        with urllib.request.urlopen(
            urllib.request.Request(api_url, headers=headers), timeout=20
        ) as r:
            rel = json.loads(r.read().decode("utf-8"))
        return [a["browser_download_url"] for a in rel.get("assets", [])]
    except Exception:
        if not tag:
            with urllib.request.urlopen(
                urllib.request.Request(
                    "https://github.com/ggml-org/llama.cpp/releases/latest", headers=headers
                ),
                timeout=20,
            ) as r:
                tag = r.geturl().rstrip("/").split("/")[-1]
        with urllib.request.urlopen(
            urllib.request.Request(
                f"https://github.com/ggml-org/llama.cpp/releases/expanded_assets/{tag}",
                headers=headers,
            ),
            timeout=20,
        ) as r:
            html = r.read().decode("utf-8", errors="ignore")
        return [
            "https://github.com" + m
            for m in re.findall(r'href="(/ggml-org/llama\.cpp/releases/download/[^"]+)"', html)
        ]


def get_latest_llama_cuda_urls():
    urls = _fetch_release_asset_urls()
    nightly_ptr = next((u for u in urls if u.endswith("/nightly-tag.txt")), None)
    if nightly_ptr:
        with urllib.request.urlopen(
            urllib.request.Request(nightly_ptr, headers={"User-Agent": "Mozilla/5.0"}), timeout=20
        ) as r:
            tag = r.read().decode("utf-8").strip()
        urls = _fetch_release_asset_urls(tag)
    for cuda_major in ("12", "13"):
        bin_url = next(
            (
                u
                for u in urls
                if re.search(rf"/llama-[^/]+-bin-ubuntu-cuda-{cuda_major}\.\d+-x64\.tar\.gz$", u)
            ),
            None,
        )
        cudart_url = next(
            (
                u
                for u in urls
                if re.search(
                    rf"/cudart-llama-[^/]+-bin-ubuntu-cuda-{cuda_major}\.\d+-x64\.tar\.gz$", u
                )
            ),
            None,
        )
        if bin_url:
            return [u for u in (bin_url, cudart_url) if u]
    raise RuntimeError("No CUDA release asset found")


def main():
    os.makedirs(INSTALL_DIR, exist_ok=True)
    for asset_url in get_latest_llama_cuda_urls():
        archive = f"{INSTALL_DIR}/{asset_url.split('/')[-1]}"
        urllib.request.urlretrieve(asset_url, archive)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(INSTALL_DIR, filter="data")
        os.remove(archive)

    server = next(p for p in Path(INSTALL_DIR).rglob("llama-server") if p.is_file())
    server.chmod(0o755)
    print("LLAMA_SERVER_BIN:", server)


if __name__ == "__main__":
    main()
