"""OpenRouter API client helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import threading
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
	_session: requests.Session = field(init=False, repr=False)

	def __post_init__(self) -> None:
		self._session = requests.Session()
		# Match the connection pool to the scoring pool: the default urllib3 pool of 10
		# throttles high-concurrency runs and leaves stragglers waiting on sockets.
		adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=128, max_retries=0)
		self._session.mount("https://", adapter)
		self._session.mount("http://", adapter)
		if self.ledger is None:
			self.ledger = LEDGER
		self.model = self.model.strip().strip('"').strip("'")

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
			"temperature": temperature,
			"response_format": {"type": "json_object"},
		}
		if self.disable_reasoning:
			# Suppress chain-of-thought token emission: the scoring protocol requires a
			# single deterministic JSON verdict, and reasoning traces add latency/cost
			# without entering any downstream analysis.
			payload["reasoning"] = {"enabled": False}

		response = self._session.post(
			OPENROUTER_CHAT_URL,
			headers=headers,
			json=payload,
			timeout=self.timeout_seconds,
		)
		response.raise_for_status()
		body = response.json()
		if self.ledger is not None:
			self.ledger.add(body.get("usage"))
		choices = body.get("choices")
		if not choices:
			raise RuntimeError("OpenRouter returned no choices")
		content = choices[0].get("message", {}).get("content", "")
		if not content:
			raise RuntimeError("OpenRouter returned empty content")
		return _extract_json_object(content)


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
