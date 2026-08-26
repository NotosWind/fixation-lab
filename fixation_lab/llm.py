"""Provider interface, two live providers, and a record/replay pair.

Record/replay is what makes the numbers in the README checkable. A live run
writes every completion to a JSONL cassette; the test suite plays the cassette
back and recomputes the metrics without a key, a network, or a container.

Replay is strict: it verifies that the prompt it is being asked to answer is the
prompt that was actually sent. Editing a prompt therefore breaks replay loudly
instead of silently reporting stale numbers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0


@dataclass(frozen=True)
class Completion:
    text: str
    usage: Usage = field(default_factory=Usage)


class LLMClient(Protocol):
    def complete(self, *, system: str, user: str, tag: str) -> Completion: ...


def prompt_digest(system: str, user: str, tag: str) -> str:
    payload = "\x00".join((tag, system, user)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class CassetteMismatch(RuntimeError):
    """The cassette does not match the prompts the code now produces."""


# --------------------------------------------------------------------------- live


class OpenAICompatClient:
    """Any OpenAI-shaped endpoint. DeepSeek is the default target."""

    def __init__(self, *, api_key: str, model: str, base_url: str | None, temperature: float,
                 seed: int | None = None) -> None:
        from openai import OpenAI

        # A recording sweep is thousands of sequential calls; a single transient
        # 5xx should not cost the whole conversation.
        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=5, timeout=120.0)
        self._model = model
        self._temperature = temperature
        self._seed = seed

    def complete(self, *, system: str, user: str, tag: str) -> Completion:
        kwargs: dict[str, Any] = {}
        if self._seed is not None:
            kwargs["seed"] = self._seed
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        raw = response.usage.model_dump() if response.usage else {}
        return Completion(
            text=response.choices[0].message.content or "",
            usage=Usage(
                prompt_tokens=raw.get("prompt_tokens", 0),
                completion_tokens=raw.get("completion_tokens", 0),
                # DeepSeek reports cache hits under its own key; OpenAI nests it.
                cached_prompt_tokens=raw.get("prompt_cache_hit_tokens")
                or (raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                or 0,
            ),
        )


class AnthropicClient:
    def __init__(self, *, api_key: str, model: str, temperature: float,
                 max_tokens: int = 1024) -> None:
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def complete(self, *, system: str, user: str, tag: str) -> Completion:
        # The system block is byte-stable across turns by construction (see
        # prompts.py), which is the only reason marking it cacheable pays off.
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        usage = response.usage
        return Completion(
            text="".join(block.text for block in response.content if block.type == "text"),
            usage=Usage(
                prompt_tokens=usage.input_tokens,
                completion_tokens=usage.output_tokens,
                cached_prompt_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            ),
        )


# ------------------------------------------------------------------ record / replay


class RecordingClient:
    """Wraps a live client and appends every completion to a cassette."""

    def __init__(self, inner: LLMClient, path: Path) -> None:
        self._inner = inner
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text("", encoding="utf-8")

    def complete(self, *, system: str, user: str, tag: str) -> Completion:
        completion = self._inner.complete(system=system, user=user, tag=tag)
        record = {
            "tag": tag,
            "prompt_digest": prompt_digest(system, user, tag),
            "text": completion.text,
            "usage": asdict(completion.usage),
        }
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return completion


class ReplayClient:
    """Serves a cassette in call order, refusing to answer a prompt it never saw."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self._records = [json.loads(line) for line in lines if line.strip()]
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._records)

    @property
    def exhausted(self) -> bool:
        return self._cursor >= len(self._records)

    def usage_total(self) -> Usage:
        return Usage(
            prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in self._records),
            completion_tokens=sum(r["usage"]["completion_tokens"] for r in self._records),
            cached_prompt_tokens=sum(r["usage"]["cached_prompt_tokens"] for r in self._records),
        )

    def complete(self, *, system: str, user: str, tag: str) -> Completion:
        if self.exhausted:
            raise CassetteMismatch(
                f"{self.path.name}: ran out of recorded calls at call {self._cursor}; "
                "the graph is asking for more completions than were recorded"
            )
        record = self._records[self._cursor]
        self._cursor += 1
        expected = record["prompt_digest"]
        actual = prompt_digest(system, user, tag)
        if expected != actual:
            raise CassetteMismatch(
                f"{self.path.name}: call {self._cursor - 1} ({tag}) expected prompt "
                f"{expected} but got {actual}. Prompts changed since recording — "
                "re-record with `fixation-lab record` before trusting any metric."
            )
        return Completion(text=record["text"], usage=Usage(**record["usage"]))


# ----------------------------------------------------------------------- factory


def build_live_client(settings, *, seed: int | None = None) -> LLMClient:
    if not settings.api_key:
        raise RuntimeError(
            f"no API key for provider {settings.provider!r}. "
            "Recording needs one; replaying the committed runs does not."
        )
    if settings.provider == "anthropic":
        return AnthropicClient(
            api_key=settings.api_key,
            model=settings.model,
            temperature=settings.temperature,
        )
    return OpenAICompatClient(
        api_key=settings.api_key,
        model=settings.model,
        base_url=settings.base_url,
        temperature=settings.temperature,
        seed=seed,
    )
