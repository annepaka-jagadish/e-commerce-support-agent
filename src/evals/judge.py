"""DeepEval judge: OpenAI-compatible Airouter client with schema-validated output."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI, BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

from evals.config import JudgeSettings, get_judge_settings

from deepeval.models import DeepEvalBaseLLM  # isort: skip  (after config sets env)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


class AirouterJudge(DeepEvalBaseLLM):
    def __init__(self, settings: JudgeSettings | None = None) -> None:
        self._s = settings or get_judge_settings()
        key = self._s.api_key.get_secret_value()
        self._sync = OpenAI(
            api_key=key,
            base_url=self._s.base_url,
            timeout=self._s.timeout_seconds,
            max_retries=self._s.max_retries,
        )
        self._async = AsyncOpenAI(
            api_key=key,
            base_url=self._s.base_url,
            timeout=self._s.timeout_seconds,
            max_retries=self._s.max_retries,
        )
        self._json_mode = True
        self.usage = Usage()

    def load_model(self) -> OpenAI:
        return self._sync

    def get_model_name(self) -> str:
        return self._s.model

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        last: Exception | None = None
        for _ in range(self._s.parse_retries + 1):
            try:
                resp = self._sync.chat.completions.create(**self._request(prompt, schema))
            except BadRequestError:
                if not (self._json_mode and schema is not None):
                    raise
                self._json_mode = False
                continue
            self._record(resp)
            try:
                return self._parse(resp.choices[0].message.content or "", schema)
            except (ValidationError, ValueError) as e:
                last = e
        raise ValueError(f"judge output did not match schema: {last}")

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        last: Exception | None = None
        for _ in range(self._s.parse_retries + 1):
            try:
                resp = await self._async.chat.completions.create(**self._request(prompt, schema))
            except BadRequestError:
                if not (self._json_mode and schema is not None):
                    raise
                self._json_mode = False
                continue
            self._record(resp)
            try:
                return self._parse(resp.choices[0].message.content or "", schema)
            except (ValidationError, ValueError) as e:
                last = e
        raise ValueError(f"judge output did not match schema: {last}")

    def _request(self, prompt: str, schema: type[BaseModel] | None) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        kwargs: dict[str, Any] = {"model": self._s.model, "temperature": 0.0}
        if schema is not None:
            spec = json.dumps(schema.model_json_schema())
            messages.append(
                {
                    "role": "system",
                    "content": "Reply with one JSON object that conforms to this JSON "
                    f"Schema. No prose, no code fences.\n{spec}",
                }
            )
            if self._json_mode:
                kwargs["response_format"] = {"type": "json_object"}
        messages.append({"role": "user", "content": prompt})
        kwargs["messages"] = messages
        return kwargs

    def _record(self, resp: Any) -> None:
        self.usage.calls += 1
        if resp.usage is not None:
            self.usage.prompt_tokens += resp.usage.prompt_tokens
            self.usage.completion_tokens += resp.usage.completion_tokens

    @staticmethod
    def _parse(text: str, schema: type[BaseModel] | None) -> Any:
        if schema is None:
            return text
        return schema.model_validate_json(_FENCE.sub("", text.strip()))


def check() -> None:
    """Connectivity and schema self-test: python -m evals.judge"""
    from pydantic import Field

    class Verdict(BaseModel):
        verdict: str = Field(description="'yes' or 'no'")
        reason: str

    judge = AirouterJudge()
    t0 = time.perf_counter()
    plain = judge.generate("Reply with the single word: ready")
    print(f"plain   : {plain!r}  ({int((time.perf_counter() - t0) * 1000)}ms)")
    t0 = time.perf_counter()
    out = judge.generate("Is Paris the capital of France? Answer yes or no with a reason.", Verdict)
    print(f"schema  : {out!r}  ({int((time.perf_counter() - t0) * 1000)}ms)")
    print(f"model   : {judge.get_model_name()}")
    print(f"usage   : {judge.usage.snapshot()}")


if __name__ == "__main__":
    check()
