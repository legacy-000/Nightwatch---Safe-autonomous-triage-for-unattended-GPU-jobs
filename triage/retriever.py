"""Runbook search: embeddings via NVIDIA NeMo Retriever (hosted NIM), with a
keyword fallback.

Chunks are paragraphs of the runbook markdown files. Results are returned as
verbatim text with file name and line numbers, so the agent can quote them and
the verifier can check the quote like any other tool output. Chunk vectors are
cached on disk (the hosted endpoint is rate limited to ~40 requests/minute).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "nvidia/nemotron-3.5-embed-1b"  # 2048-dim; needs input_type query|passage
RUNBOOK_DIR = Path(__file__).with_name("runbooks")


@dataclass
class Chunk:
    file: str
    start: int
    end: int
    text: str  # verbatim lines joined with \n


def chunk_file(path: Path) -> list[Chunk]:
    chunks, buf, start = [], [], 0
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines + [""], 1):
        if ln.strip():
            if not buf:
                start = i
            buf.append(ln)
        elif buf:
            chunks.append(Chunk(path.name, start, i - 1, "\n".join(buf)))
            buf = []
    return chunks


class NIMEmbedder:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        key = api_key or os.environ.get("NVIDIA_API_KEY")
        if not key:
            raise RuntimeError("set NVIDIA_API_KEY")
        self.model = model or os.environ.get("NIM_EMBED_MODEL") or DEFAULT_MODEL
        self._c = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key,
                          timeout=60, max_retries=1)

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 8):
            r = self._c.embeddings.create(
                model=self.model, input=texts[i:i + 8], encoding_format="float",
                extra_body={"input_type": kind},
            )
            out += [d.embedding for d in r.data]
        return out


class HashEmbedder:
    """Offline bag-of-words hashing embedder for tests. Not semantic."""
    model = "hash-test"

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        vecs = []
        for t in texts:
            v = [0.0] * 256
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
            vecs.append(v)
        return vecs


def _cos(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


class Retriever:
    def __init__(self, embedder, runbook_dir: Path = RUNBOOK_DIR, cache_path: Path | None = None):
        self.embedder = embedder
        self.chunks = [c for f in sorted(Path(runbook_dir).glob("*.md")) for c in chunk_file(f)]
        self.cache_path = cache_path or Path(runbook_dir) / ".embed_cache.json"
        self._vecs: list[list[float]] | None = None

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.embedder.model}\n{text}".encode()).hexdigest()

    def _index(self) -> list[list[float]]:
        if self._vecs is not None:
            return self._vecs
        cache = {}
        if self.cache_path.exists():
            try:
                cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                cache = {}
        missing = [c for c in self.chunks if self._key(c.text) not in cache]
        if missing:
            for c, v in zip(missing, self.embedder.embed([c.text for c in missing], "passage")):
                cache[self._key(c.text)] = v
            self.cache_path.write_text(json.dumps(cache), encoding="utf-8")
        self._vecs = [cache[self._key(c.text)] for c in self.chunks]
        return self._vecs

    def _keyword(self, query: str, k: int) -> list[tuple[float, Chunk]]:
        qw = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = [(len(qw & set(re.findall(r"[a-z0-9]+", c.text.lower()))) / (len(qw) or 1), c)
                  for c in self.chunks]
        return sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:k]

    def search(self, query: str, k: int = 3) -> str:
        mode = "semantic"
        try:
            qv = self.embedder.embed([query], "query")[0]
            hits = sorted(zip((_cos(qv, v) for v in self._index()), self.chunks),
                          key=lambda s: -s[0])[:k]
        except Exception as e:  # network, rate limit, bad key: degrade, and say so
            mode = f"keyword fallback ({type(e).__name__})"
            hits = self._keyword(query, k)
        if not hits:
            return f"(no runbook matches; mode: {mode})"
        parts = [f"mode: {mode}"]
        for score, c in hits:
            parts.append(f"== {c.file} lines {c.start}-{c.end} (score {score:.2f})\n{c.text}")
        return "\n".join(parts)
