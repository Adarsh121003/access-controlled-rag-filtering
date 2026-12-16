"""Shared paths, constants, SQuAD normalisation, JSONL helpers and environment logging."""

from __future__ import annotations

import json
import os
import platform
import re
import string
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EVAL = ROOT / "eval"
RESULTS = ROOT / "results"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
TOKENIZER_NAME = "cl100k_base"
SEED = 42

# nomic-embed-text expects task prefixes.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

# Keep the tokenizer file in data/ (git-ignored).
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(DATA / "tiktoken_cache"))


def normalize_answer(s: str) -> str:
    """SQuAD v1.1 answer normalisation."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


_ENC = None


def count_tokens(text: str) -> int:
    global _ENC
    if _ENC is None:
        import tiktoken

        _ENC = tiktoken.get_encoding(TOKENIZER_NAME)
    return len(_ENC.encode(text))


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as exc:
        return f"unavailable ({exc.__class__.__name__})"


def environment() -> dict:
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    ram_gb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                ram_gb = round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    digests = {}
    try:
        import requests

        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()
        digests = {m["name"]: m["digest"][:12] for m in tags.get("models", [])}
    except Exception:
        pass
    versions = {}
    for mod in ("numpy", "hnswlib", "scipy", "pandas"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", None) or _pip_version(mod)
        except ImportError:
            versions[mod] = None
    return {
        "cpu": cpu,
        "cpu_threads": os.cpu_count(),
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "packages": versions,
        "ollama": _run(["ollama", "--version"]).replace("ollama version is ", ""),
        "embed_model": EMBED_MODEL,
        "model_digests": {k: v for k, v in digests.items() if k.startswith(EMBED_MODEL)},
    }


def _pip_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None
