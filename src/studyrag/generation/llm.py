"""LLM clients.

Almost every provider worth using now speaks the OpenAI chat-completions
protocol (Groq, OpenRouter, Gemini, Ollama, vLLM, LM Studio...), so there is
one real client here and the provider is just a base URL + key.

`ExtractiveLLM` is a fake "model" that answers by quoting the best-matching
sentences from the sources. It costs nothing and needs no key, which is handy
for demos, CI, and for checking that a bad answer is the retriever's fault and
not the model's.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Protocol

import httpx

from studyrag.models import Usage
from studyrag.retrieval.lexical import tokenize


class LLM(Protocol):
    name: str

    def stream(self, messages: list[dict]) -> Iterator[str]: ...

    @property
    def last_usage(self) -> Usage: ...


class LLMError(RuntimeError):
    pass


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "", temperature: float = 0.1,
                 max_tokens: int = 600, timeout: float = 60.0, provider: str = "openai"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"{provider}/{model}"
        self.temperature = temperature
        self.max_tokens = max_tokens
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0), headers=headers)
        self._usage = Usage()

    @property
    def last_usage(self) -> Usage:
        return self._usage

    def stream(self, messages: list[dict]) -> Iterator[str]:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        self._usage = Usage()
        produced = []
        with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
            if r.status_code >= 400:
                r.read()
                raise LLMError(f"{self.name} returned {r.status_code}: {r.text[:300]}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    u = event["usage"]
                    self._usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
                # groq puts usage under x_groq on the last chunk
                elif event.get("x_groq", {}).get("usage"):
                    u = event["x_groq"]["usage"]
                    self._usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
                for choice in event.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        produced.append(piece)
                        yield piece

        if not self._usage.prompt_tokens:
            # some local servers don't send usage; a rough guess beats a zero on the dashboard
            prompt_chars = sum(len(m["content"]) for m in messages)
            self._usage = Usage(prompt_chars // 4, len("".join(produced)) // 4, estimated=True)


class ExtractiveLLM:
    """Picks the 2-4 source sentences with the best keyword overlap and
    stitches them together with citations. Not smart, but honest."""

    name = "extractive/offline"
    SOURCE = re.compile(r"^\[(\d+)\][^\n]*\n(.*?)(?=^\[\d+\]|\Z)", re.S | re.M)

    def __init__(self):
        self._usage = Usage()

    @property
    def last_usage(self) -> Usage:
        return self._usage

    def stream(self, messages: list[dict]) -> Iterator[str]:
        user = messages[-1]["content"]
        question = user.rsplit("Question:", 1)[-1].strip()
        q = set(tokenize(question))
        scored = []
        for n, body in self.SOURCE.findall(user.rsplit("Question:", 1)[0]):
            for sent in re.split(r"(?<=[.!?])\s+", body.strip()):
                if len(sent) < 25 or sent.startswith("|"):
                    continue
                overlap = len(q & set(tokenize(sent)))
                if overlap:
                    scored.append((overlap / (len(q) or 1), int(n), sent.strip()))
        scored.sort(key=lambda x: -x[0])
        picked = [s for s in scored if s[0] >= 0.3][:3]
        if not picked:
            answer = "NOT FOUND IN NOTES"
        else:
            answer = " ".join(f"{s} [{n}]" for _, n, s in picked)
        self._usage = Usage(len(user) // 4, len(answer) // 4, estimated=True)
        yield from re.findall(r"\S+\s*", answer)


def make_llm(settings) -> LLM:
    if settings.llm_provider == "extractive":
        return ExtractiveLLM()
    base = settings.resolved_base_url
    if not base:
        raise ValueError(f"no base URL for provider {settings.llm_provider!r}, set STUDYRAG_LLM_BASE_URL")
    if settings.llm_provider not in ("ollama",) and not settings.llm_api_key:
        raise ValueError(
            f"STUDYRAG_LLM_API_KEY is empty for provider {settings.llm_provider!r}. "
            "Set it in .env, or use STUDYRAG_LLM_PROVIDER=ollama / extractive to run without a key."
        )
    return OpenAICompatibleLLM(
        base_url=base,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_s,
        provider=settings.llm_provider,
    )
