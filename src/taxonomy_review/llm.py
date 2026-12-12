"""OpenRouter client for the review round: one pinned provider, a price ceiling and a hard cap.

Policy (run_metadata.json records what was used):
  model        deepseek/deepseek-v4.1-flash, temperature 0, JSON output, reasoning off
  provider     pinned with provider.order, allow_fallbacks false, require_parameters true,
               max_price per million tokens, no data collection
  cost         taken from the usage block of every response, appended per call to
               outputs/llm_calls.jsonl (process-safe) and summarised in llm_ledger.json;
               paid calls stop at USD 1.80 (hard cap for the whole round: USD 2.00)
  key          OPENROUTER_API_KEY read inside Python from ~/.config/x_recommender_study/secrets.env;
               never printed, logged or written
"""

from __future__ import annotations

import fcntl
import json
import threading
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

from common import OUT, USER_AGENT, now_iso

MODEL = "deepseek/deepseek-v4.1-flash"
ENDPOINTS_URL = f"https://openrouter.ai/api/v1/models/{MODEL}/endpoints"
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
PROVIDER_NAME = "Baidu"          # display name in the endpoints list
PROVIDER_SLUG = "baidu"          # slug for provider.order
QUANTIZATION = "fp8"
MAX_PRICE = {"prompt": 0.11, "completion": 0.42}   # USD per million tokens (live 12 Dec 2026: 0.1029 / 0.4116)
STOP_AT_USD = 1.80
HARD_CAP_USD = 2.00
LEDGER_PATH = OUT / "llm_ledger.json"
CALL_LOG = OUT / "llm_calls.jsonl"
SECRETS = Path.home() / ".config/x_recommender_study/secrets.env"


def live_price_check() -> dict[str, Any]:
    """Read live endpoint prices; refuse to run if the pinned endpoint is missing or above max_price."""
    r = requests.get(ENDPOINTS_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
    r.raise_for_status()
    eps = r.json()["data"]["endpoints"]
    table = [{"provider": e.get("provider_name"), "tag": e.get("tag"), "quantization": e.get("quantization"),
              "prompt_usd_m": float(e["pricing"]["prompt"]) * 1e6,
              "completion_usd_m": float(e["pricing"]["completion"]) * 1e6} for e in eps]
    pinned = [t for t in table if t["provider"] == PROVIDER_NAME and t["quantization"] == QUANTIZATION]
    if not pinned:
        raise RuntimeError("pinned endpoint not listed")
    p = pinned[0]
    if p["prompt_usd_m"] > MAX_PRICE["prompt"] or p["completion_usd_m"] > MAX_PRICE["completion"]:
        raise RuntimeError(f"live price above max_price: {p}")
    return {"checked_at": now_iso(), "pinned": p, "all_endpoints": table}


class Ledger:
    """Process-safe cost ledger. Every paid call is appended to outputs/llm_calls.jsonl under a
    file lock; the running total is re-read from that log, so concurrent processes see each
    other's spend. llm_ledger.json is a summary rebuilt from the log."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._n_since_sync = 0
        self.cost = self._total_from_log()

    @staticmethod
    def _rows() -> list[dict]:
        if not CALL_LOG.exists():
            return []
        with open(CALL_LOG, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]

    def _total_from_log(self) -> float:
        return float(sum(r.get("cost_usd", 0.0) for r in self._rows()))

    def can_spend(self, stop_at: float = STOP_AT_USD) -> bool:
        with self.lock:
            self._n_since_sync += 1
            if self._n_since_sync >= 25:
                self.cost = self._total_from_log()
                self._n_since_sync = 0
            return self.cost < min(stop_at, STOP_AT_USD)

    def add(self, stage: str, usage: dict, provider: str | None) -> None:
        row = {"t": now_iso(), "stage": stage, "provider": provider,
               "cost_usd": float(usage.get("cost") or 0.0),
               "prompt_tokens": int(usage.get("prompt_tokens") or 0),
               "completion_tokens": int(usage.get("completion_tokens") or 0)}
        with self.lock:
            with open(CALL_LOG, "a", encoding="utf-8") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                fh.write(json.dumps(row) + "\n")
                fcntl.flock(fh, fcntl.LOCK_UN)
            self.cost += row["cost_usd"]

    def save(self) -> None:
        rows = self._rows()
        by_stage: dict[str, dict] = {}
        providers: dict[str, int] = {}
        for r in rows:
            st = by_stage.setdefault(r["stage"], {"calls": 0, "cost_usd": 0.0})
            st["calls"] += int(r.get("calls", 1))
            st["cost_usd"] = round(st["cost_usd"] + r["cost_usd"], 8)
            if r.get("provider"):
                providers[r["provider"]] = providers.get(r["provider"], 0) + int(r.get("calls", 1))
        LEDGER_PATH.write_text(json.dumps({
            "model": MODEL, "cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
            "calls": sum(int(r.get("calls", 1)) for r in rows),
            "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
            "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
            "by_stage": by_stage, "providers_seen": providers,
            "stop_at_usd": STOP_AT_USD, "hard_cap_usd": HARD_CAP_USD, "updated": now_iso(),
            "source": "rebuilt from llm_calls.jsonl"}, indent=1))


class Client:
    def __init__(self, ledger: Ledger, stage: str, max_tokens: int = 900, stop_at: float = STOP_AT_USD) -> None:
        self.stop_at = stop_at
        key = dotenv_values(SECRETS).get("OPENROUTER_API_KEY") or ""
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not found in the secrets file")
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                         "User-Agent": USER_AGENT, "X-Title": "cbias-taxonomy-review"}
        del key
        self.ledger = ledger
        self.stage = stage
        self.max_tokens = max_tokens
        self.s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=32, max_retries=0)
        self.s.mount("https://", adapter)

    def provider_block(self) -> dict:
        return {"order": [PROVIDER_SLUG], "allow_fallbacks": False, "require_parameters": True,
                "quantizations": [QUANTIZATION], "data_collection": "deny", "max_price": MAX_PRICE}

    def chat_json(self, system: str, user: str, retries: int = 4) -> tuple[dict | None, dict, str]:
        """Return (parsed JSON or None, usage, status)."""
        payload = {"model": MODEL, "temperature": 0, "max_tokens": self.max_tokens,
                   "response_format": {"type": "json_object"}, "reasoning": {"enabled": False},
                   "provider": self.provider_block(), "usage": {"include": True},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        last = "error"
        for attempt in range(retries):
            if not self.ledger.can_spend(self.stop_at):
                return None, {}, "budget_stop"
            try:
                r = self.s.post(CHAT_URL, headers=self._headers, json=payload, timeout=90)
            except requests.RequestException as exc:
                last = f"error:{type(exc).__name__}"
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code != 200:
                last = f"http_{r.status_code}"
                time.sleep(2 * (attempt + 1) if r.status_code in (429, 500, 502, 503, 504) else 0)
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
                continue
            body = _parse_body(r.text)
            usage = body.get("usage") or {}
            self.ledger.add(self.stage, usage, body.get("provider"))
            try:
                content = body["choices"][0]["message"]["content"]
                return _json_object(content), usage | {"provider": body.get("provider")}, "ok"
            except Exception:  # noqa: BLE001 - malformed output is retried once more
                last = "bad_json"
                continue
        return None, {}, last


def _parse_body(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        kept = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith(":"))
        return json.loads(kept)


def _json_object(content: str) -> dict:
    t = content.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    a, b = t.find("{"), t.rfind("}")
    obj = json.loads(t[a:b + 1])
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


def key_present() -> bool:
    return bool((dotenv_values(SECRETS).get("OPENROUTER_API_KEY") or "").strip())
