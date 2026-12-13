"""Unified LLM client supporting Google Gemini and OpenAI with token/cost tracking."""

from __future__ import annotations

import base64
import json
import mimetypes
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import LLMConfig, estimate_cost_usd


@dataclass
class ModelUsageRecord:
    provider: str
    model: str
    call_type: str
    case_id: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_s: float


@dataclass
class UsageTracker:
    records: list[ModelUsageRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(
        self,
        provider: str,
        model: str,
        call_type: str,
        case_id: str | None,
        input_tokens: int,
        output_tokens: int,
        latency_s: float,
    ) -> ModelUsageRecord:
        total = input_tokens + output_tokens
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        rec = ModelUsageRecord(
            provider=provider,
            model=model,
            call_type=call_type,
            case_id=case_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
            estimated_cost_usd=cost,
            latency_s=round(latency_s, 3),
        )
        with self._lock:
            self.records.append(rec)
        return rec

    def ingest_trace_calls(self, trace: dict[str, Any]) -> None:
        """Ingest recorded llm_calls from a resumed trace JSON without double-counting."""
        cid = trace.get("case_id")
        provider = trace.get("mode", "gemini")
        for call in trace.get("llm_calls") or []:
            self.add(
                provider=provider,
                model=str(call.get("model") or "gemini-3.5-flash-lite"),
                call_type=str(call.get("call_type") or "case_synthesis"),
                case_id=cid,
                input_tokens=int(call.get("input_tokens") or 0),
                output_tokens=int(call.get("output_tokens") or 0),
                latency_s=float(call.get("latency_s") or 0.0),
            )

    def records_for_case(self, case_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "call_type": r.call_type,
                    "model": r.model,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "total_tokens": r.total_tokens,
                    "estimated_cost_usd": round(r.estimated_cost_usd, 6),
                    "latency_s": r.latency_s,
                }
                for r in self.records
                if r.case_id == case_id
            ]

    def summary(self, num_requests: int) -> dict[str, Any]:
        with self._lock:
            snapshot = list(self.records)
        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        total_in = 0
        total_out = 0
        total_cost = 0.0
        total_lat = 0.0
        for r in snapshot:
            key = (r.provider, r.model)
            bucket = by_model.setdefault(
                key,
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "total_latency_s": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += r.input_tokens
            bucket["output_tokens"] += r.output_tokens
            bucket["total_tokens"] += r.total_tokens
            bucket["estimated_cost_usd"] += r.estimated_cost_usd
            bucket["total_latency_s"] += r.latency_s
            total_in += r.input_tokens
            total_out += r.output_tokens
            total_cost += r.estimated_cost_usd
            total_lat += r.latency_s

        total_tokens = total_in + total_out
        denom = max(1, num_requests)
        calls_denom = max(1, len(snapshot))
        return {
            "num_requests": num_requests,
            "total_calls": len(snapshot),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": round(total_tokens / denom, 2),
            "total_api_latency_s": round(total_lat, 2),
            "avg_latency_per_call_s": round(total_lat / calls_denom, 3),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
            "by_model": list(by_model.values()),
        }


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from LLM response: {text[:300]}")


class LLMClient:
    """Provider-agnostic LLM wrapper for structured JSON and multimodal calls."""

    def __init__(
        self,
        config: LLMConfig,
        tracker: UsageTracker | None = None,
        min_interval_s: float = 4.2,
    ) -> None:
        self.config = config
        self.tracker = tracker or UsageTracker()
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._rate_lock = threading.Lock()
        self._last_call_ts = 0.0
        self._gemini_client = None
        self._openai_client = None

        if config.provider == "gemini":
            if not config.api_key:
                raise RuntimeError(
                    "LLM_PROVIDER=gemini requires GEMINI_API_KEY or GOOGLE_API_KEY in the environment."
                )
            from google import genai

            self._gemini_client = genai.Client(api_key=config.api_key)
        elif config.provider == "openai":
            if not config.api_key:
                raise RuntimeError(
                    "LLM_PROVIDER=openai requires OPENAI_API_KEY in the environment."
                )
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=config.api_key)

    @property
    def is_live(self) -> bool:
        return self.config.provider in ("gemini", "openai") and bool(self.config.api_key)

    def _wait_rate_limit(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait = self.min_interval_s - (now - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        case_id: str | None = None,
        call_type: str = "case_reasoning",
        image_paths: list[Path] | None = None,
        max_retries: int = 12,
    ) -> dict[str, Any]:
        """Call the configured LLM (optionally with images) and return a parsed JSON object."""
        if not self.is_live:
            raise RuntimeError("LLMClient.generate_json called in offline mode.")

        last_err: Exception | None = None
        for attempt in range(max_retries):
            self._wait_rate_limit()
            t0 = time.perf_counter()
            try:
                if self.config.provider == "gemini":
                    raw_text, in_tok, out_tok = self._call_gemini(
                        system_prompt, user_prompt, image_paths or []
                    )
                else:
                    raw_text, in_tok, out_tok = self._call_openai(
                        system_prompt, user_prompt, image_paths or []
                    )
                dt = time.perf_counter() - t0
                self.tracker.add(
                    provider=self.config.provider,
                    model=self.config.model,
                    call_type=call_type,
                    case_id=case_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_s=dt,
                )
                return _extract_json_object(raw_text)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < max_retries:
                    msg = str(exc)
                    m_delay = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                    if m_delay:
                        sleep_s = min(90.0, float(m_delay.group(1)) + 2.0)
                    elif "503" in msg or "UNAVAILABLE" in msg:
                        sleep_s = min(90.0, 8.0 * (attempt + 1) + random.uniform(0.5, 2.5))
                    else:
                        sleep_s = min(45.0, (2.0 ** attempt) + random.uniform(0.3, 1.2))
                    time.sleep(sleep_s)
        raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_err}")

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[Path],
    ) -> tuple[str, int, int]:
        from google.genai import types

        contents: list[Any] = [user_prompt]
        for p in image_paths:
            mime, _ = mimetypes.guess_type(str(p))
            contents.append(
                types.Part.from_bytes(
                    data=p.read_bytes(),
                    mime_type=mime or "image/jpeg",
                )
            )
        resp = self._gemini_client.models.generate_content(
            model=self.config.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return resp.text or "{}", in_tok, out_tok

    def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[Path],
    ) -> tuple[str, int, int]:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for p in image_paths:
            mime, _ = mimetypes.guess_type(str(p))
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime or 'image/jpeg'};base64,{b64}"},
                }
            )
        resp = self._openai_client.chat.completions.create(
            model=self.config.model,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        usage = resp.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        text = resp.choices[0].message.content or "{}"
        return text, in_tok, out_tok
