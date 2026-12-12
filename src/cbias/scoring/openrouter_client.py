"""OpenRouter API client helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import threading
import time
from typing import Any

import requests


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class UsageLedger:
	"""Thread-safe accumulator for token/cost accounting across a scoring run."""

	def __init__(self) -> None:
		self._lock = threading.Lock()
		self.calls = 0
		self.prompt_tokens = 0
		self.completion_tokens = 0
		self.reasoning_tokens = 0
		self.cost_usd = 0.0

	def add(self, usage: dict[str, Any] | None) -> None:
		if not usage:
			return
		details = usage.get("completion_tokens_details") or {}
		with self._lock:
			self.calls += 1
			self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
			self.completion_tokens += int(usage.get("completion_tokens") or 0)
			self.reasoning_tokens += int(details.get("reasoning_tokens") or 0)
			self.cost_usd += float(usage.get("cost") or 0.0)

	def snapshot(self) -> dict[str, Any]:
		with self._lock:
			return {
				"calls": self.calls,
				"prompt_tokens": self.prompt_tokens,
				"completion_tokens": self.completion_tokens,
				"reasoning_tokens": self.reasoning_tokens,
				"cost_usd": round(self.cost_usd, 6),
			}


LEDGER = UsageLedger()


@dataclass
class OpenRouterClient:
	"""Minimal OpenRouter chat completion client."""

	api_key: str
	model: str
	timeout_seconds: int = 120
	http_referer: str = "https://github.com/stvsever/cbias-emotion-workflow"
	x_title: str = "cbias-emotion-workflow"
	disable_reasoning: bool = True
	ledger: UsageLedger | None = None
	wall_timeout_seconds: float | None = None
	# Optional endpoint policy for cross-provider panels (Stage 20): a pinned OpenRouter
	# provider block, an explicit reasoning block that overrides disable_reasoning, a
	# completion cap, and whether the model accepts a temperature parameter at all.
	provider: dict[str, Any] | None = None
	reasoning: dict[str, Any] | None = None
	max_tokens: int | None = None
	send_temperature: bool = True
	_session: requests.Session = field(init=False, repr=False)

	def __post_init__(self) -> None:
		self._session = requests.Session()
		self._tls = threading.local()
		# Match the connection pool to the scoring pool: the default urllib3 pool of 10
		# throttles high-concurrency runs and leaves stragglers waiting on sockets.
		adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=128, max_retries=0)
		self._session.mount("https://", adapter)
		self._session.mount("http://", adapter)
		if self.ledger is None:
			self.ledger = LEDGER
		if self.wall_timeout_seconds is None:
			self.wall_timeout_seconds = 1.6 * self.timeout_seconds
		self.model = self.model.strip().strip('"').strip("'")

	def last_usage(self) -> dict[str, Any]:
		"""Usage block of the most recent completed call on the calling thread."""
		return dict(getattr(self._tls, "last_usage", {}) or {})

	def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> dict[str, Any]:
		"""Request a JSON response object from the configured model."""
		headers = {
			"Authorization": f"Bearer {self.api_key}",
			"Content-Type": "application/json",
			"HTTP-Referer": self.http_referer,
			"X-Title": self.x_title,
		}
		payload: dict[str, Any] = {
			"model": self.model,
			"messages": [
				{"role": "system", "content": system_prompt},
				{"role": "user", "content": user_prompt},
			],
			"response_format": {"type": "json_object"},
		}
		if self.send_temperature:
			payload["temperature"] = temperature
		if self.provider:
			payload["provider"] = self.provider
		if self.max_tokens:
			payload["max_tokens"] = int(self.max_tokens)
		# Reasoning is controlled explicitly in both directions. The matrix elicitation
		# suppresses chain-of-thought emission so that each request returns a single
		# deterministic JSON verdict; the deliberative forecast track (Stage 18.9)
		# enables it so the estimate is conditioned on an explicit reasoning trace.
		payload["reasoning"] = dict(self.reasoning) if self.reasoning is not None else {"enabled": not self.disable_reasoning}
		payload["usage"] = {"include": True}

		# The gateway emits SSE keep-alive comment lines while a request is queued,
		# even for non-streaming calls. Those bytes reset the socket read timeout, so
		# a stalled request can hold a worker indefinitely under a plain `timeout=`.
		# Reading the response as a stream under an explicit wall-clock deadline
		# bounds every call and lets the caller's retry ladder recover it.
		response = self._session.post(
			OPENROUTER_CHAT_URL,
			headers=headers,
			json=payload,
			timeout=self.timeout_seconds,
			stream=True,
		)
		response.raise_for_status()
		deadline = time.monotonic() + float(self.wall_timeout_seconds)
		buf = bytearray()
		try:
			for chunk in response.iter_content(chunk_size=16384):
				if chunk:
					buf.extend(chunk)
				if time.monotonic() > deadline:
					raise TimeoutError(
						f"no complete response within {self.wall_timeout_seconds:.0f}s"
					)
		finally:
			response.close()
		body = _parse_gateway_body(bytes(buf))
		if self.ledger is not None:
			self.ledger.add(body.get("usage"))
		# Per-call usage is kept thread-locally so a caller running many workers
		# against one client can attribute tokens to the request it just made.
		self._tls.last_usage = body.get("usage") or {}
		choices = body.get("choices")
		if not choices:
			raise RuntimeError("OpenRouter returned no choices")
		content = choices[0].get("message", {}).get("content", "")
		if not content:
			raise RuntimeError("OpenRouter returned empty content")
		parsed = _extract_json_object(content)
		if not isinstance(parsed, dict):
			raise RuntimeError(f"OpenRouter returned a non-object JSON payload: {content[:120]!r}")
		return parsed


def _parse_gateway_body(raw: bytes) -> dict[str, Any]:
	"""Decode a completion response, discarding SSE keep-alive comment lines."""
	text = raw.decode("utf-8", errors="replace")
	try:
		return json.loads(text)
	except json.JSONDecodeError:
		pass
	kept = [ln for ln in text.splitlines() if not ln.lstrip().startswith(":")]
	joined = "\n".join(kept).strip()
	try:
		return json.loads(joined)
	except json.JSONDecodeError:
		start = joined.find("{")
		end = joined.rfind("}")
		if start == -1 or end <= start:
			raise RuntimeError(f"unparseable gateway response: {joined[:200]!r}")
		return json.loads(joined[start : end + 1])


def resolve_model(default: str = "deepseek/deepseek-v4-flash-0731") -> str:
	"""Resolve the configured scoring model, tolerating quoted .env values."""
	return (os.getenv("OPENROUTER_MODEL") or default).strip().strip('"').strip("'")


def _extract_json_object(content: str) -> dict[str, Any]:
	"""Parse JSON, handling fenced and mixed-content outputs."""
	text = content.strip()
	if text.startswith("```"):
		parts = text.split("```")
		for part in parts:
			candidate = part.strip()
			if candidate.startswith("json"):
				candidate = candidate[4:].strip()
			if candidate.startswith("{") and candidate.endswith("}"):
				return json.loads(candidate)

	try:
		return json.loads(text)
	except json.JSONDecodeError:
		start = text.find("{")
		end = text.rfind("}")
		if start == -1 or end == -1 or end <= start:
			raise
		return json.loads(text[start : end + 1])
