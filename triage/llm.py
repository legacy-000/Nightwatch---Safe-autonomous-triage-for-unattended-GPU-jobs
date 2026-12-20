"""LLM backends. The agent only needs `complete(messages) -> str`.

ScriptedLLM replays fixed replies (tests, demos, no network). NIMClient talks to
NVIDIA's OpenAI-compatible hosted endpoint; it is NOT exercised by the tests and
has not been run in this project yet. The model name is deliberately not
defaulted: set NIM_MODEL to a model you have confirmed on build.nvidia.com.
"""
from __future__ import annotations

import os
import re
from typing import Callable, Union


class ScriptedLLM:
    def __init__(self, replies: Union[list[str], Callable[[list[dict]], str]]):
        self._replies = replies
        self.seen: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> str:
        self.seen.append(list(messages))
        if callable(self._replies):
            return self._replies(messages)
        if not self._replies:
            raise RuntimeError("ScriptedLLM ran out of replies")
        return self._replies.pop(0)


class NIMClient:
    BASE_URL = "https://integrate.api.nvidia.com/v1"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 180, base_url: str | None = None):
        from openai import OpenAI  # imported lazily so tests need no key

        key = api_key or os.environ.get("NVIDIA_API_KEY")
        self.model = model or os.environ.get("NIM_MODEL")
        if not key:
            raise RuntimeError("set NVIDIA_API_KEY (from build.nvidia.com); never hard-code it")
        if not self.model:
            raise RuntimeError("set NIM_MODEL to a model id confirmed on build.nvidia.com")
        self._c = OpenAI(base_url=base_url or os.environ.get("NIM_BASE_URL", self.BASE_URL), api_key=key, timeout=timeout, max_retries=1)

    def complete(self, messages: list[dict]) -> str:
        from openai import BadRequestError

        kw = dict(model=self.model, messages=messages, temperature=0, max_tokens=4096)
        try:
            # reasoning_budget is the field shown in NVIDIA's own snippet for this
            # model; untested through the OpenAI client, so fall back without it.
            r = self._c.chat.completions.create(extra_body={"reasoning_budget": 2048}, **kw)
        except BadRequestError:
            r = self._c.chat.completions.create(**kw)
        text = r.choices[0].message.content or ""
        # reasoning models may inline their thinking; the JSON answer follows it
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class CachedLLM:
    """Record/replay wrapper so reruns and demos reuse earlier model replies."""

    def __init__(self, inner, path):
        import json
        from pathlib import Path

        self.inner, self.path = inner, Path(path)
        self._json = json
        self._mem: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self._mem[rec["key"]] = rec["reply"]

    def complete(self, messages):
        import hashlib

        key = hashlib.sha256(self._json.dumps(messages, sort_keys=True).encode()).hexdigest()
        if key not in self._mem:
            self._mem[key] = self.inner.complete(messages)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(self._json.dumps({"key": key, "reply": self._mem[key]}) + "\n")
        return self._mem[key]
