"""Probability-weighted readout of the unchanged instrument (instrument v2, 12 Dec 2026).

Problem. The v1 instrument asks for an integer; at temperature 0 the model answers almost only on
round values (multiples of 50 or 100), so cells that differ in strength share a score. A stronger
single-point instruction did not change this (60-cell pilot), and a letter-coded answer scale
gave full resolution but a large label-order artefact (forward and reversed lettering agreed at
r = .70 and differed by 234 points on average), so both were rejected.

Readout. The prompt, the JSON answer format and the decoding are left exactly as in v1. The call
also returns the top-20 log-probabilities of every generated token. DeepSeek's tokenizer writes a
number of up to three digits as one token, so the token that carries a score carries the model's
whole distribution over candidate values. The v2 score keeps the model's stated sign and replaces
the single most likely magnitude by the probability-weighted mean magnitude over the numeric
candidates (the probability-weighted rating of G-Eval; Liu et al., 2023). The probability of the
stated sign is stored as a confidence. Components (0..1000, unsigned) are read the same way.

Only endpoints that return logprobs can be used; the provider is pinned and logged.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from typing import Any

import requests

URL = "https://openrouter.ai/api/v1/chat/completions"
DIGITS = re.compile(r"^\d{1,3}$")


class ReadoutClient:
    def __init__(self, model: str, provider: str | None, quantizations: list[str] | None = None,
                 timeout: int = 60, api_key: str | None = None, max_price: dict | None = None,
                 reasoning: dict | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.provider = None
        if provider:
            self.provider = {"only": [provider], "allow_fallbacks": False, "data_collection": "deny",
                             "require_parameters": True}
            if quantizations:
                self.provider["quantizations"] = quantizations
            if max_price:
                self.provider["max_price"] = dict(max_price)
        self.reasoning = dict(reasoning) if reasoning is not None else {"enabled": False}
        self.timeout = timeout
        self.session = requests.Session()
        self._lock = threading.Lock()
        self.cost_usd = 0.0
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.last_usage: dict = {}

    def tokens(self, system: str, user: str, max_tokens: int) -> tuple[str, list[dict]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.0, "max_tokens": max_tokens, "logprobs": True, "top_logprobs": 20,
            "response_format": {"type": "json_object"}, "reasoning": self.reasoning,
            "usage": {"include": True},
        }
        if self.provider:
            payload["provider"] = self.provider
        r = self.session.post(URL, headers={"Authorization": f"Bearer {self.api_key}"}, json=payload,
                              timeout=self.timeout)
        r.raise_for_status()
        body = r.json()
        usage = body.get("usage") or {}
        with self._lock:
            self.calls += 1
            self.cost_usd += float(usage.get("cost") or 0.0)
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.last_usage = usage
        ch = body["choices"][0]
        content = (ch.get("logprobs") or {}).get("content") or []
        if not content:
            raise ValueError("no logprobs returned")
        return ch["message"].get("content") or "", content


def _number_dist(tops: list[dict]) -> dict[int, float]:
    mass: dict[int, float] = {}
    for t in tops:
        tok = str(t.get("token", "")).strip()
        if DIGITS.match(tok):
            v = int(tok)
            mass[v] = mass.get(v, 0.0) + math.exp(float(t["logprob"]))
    s = sum(mass.values())
    return {k: v / s for k, v in mass.items()} if s > 0 else {}


def read_values(content: list[dict], after_key: str, scale_max: int = 1000) -> list[dict[str, float]]:
    """Every numeric value that directly follows the JSON key `after_key` (no quotes), with its readout.

    For each such value: stated (the generated number), magnitude_ev (probability-weighted mean
    over numeric candidates at that position), sign (+1/-1 from the preceding sign token),
    p_sign (probability of the stated sign at the sign position, 1.0 when no sign alternative
    appeared) and p_mode (probability of the generated number).
    """
    out = []
    text = ""
    for i, tok in enumerate(content):
        t = tok.get("token", "")
        stripped = t.strip()
        if DIGITS.match(stripped) and re.search(re.escape(after_key) + r'"\s*:\s*-?\s*$', text + t[: len(t) - len(t.lstrip())]):
            dist = _number_dist(tok.get("top_logprobs") or [])
            stated = int(stripped)
            # a 4-digit value (1000) is split into "100" + "0"
            nxt = content[i + 1].get("token", "") if i + 1 < len(content) else ""
            if stated == 100 and nxt.strip() == "0":
                stated = 1000
                dist = {(1000 if k == 100 else k): v for k, v in dist.items()}
            elif nxt and nxt == nxt.strip() and nxt.strip().isdigit():
                # the number continues in the next token (a tokenizer that splits 780 into 7 + 80): the
                # distribution at this position is not a distribution over values, so no readout
                raise ValueError("number split across tokens; readout not valid for this tokenizer")
            ev = sum(k * p for k, p in dist.items()) if dist else float(stated)
            ev = min(ev, float(scale_max))
            sign, p_sign = 1, 1.0
            prev = content[i - 1] if i > 0 else {}
            if "-" in prev.get("token", ""):
                sign = -1
            ptops = prev.get("top_logprobs") or []
            if ptops:
                pneg = sum(math.exp(float(x["logprob"])) for x in ptops if "-" in str(x.get("token", "")))
                ppos = sum(math.exp(float(x["logprob"])) for x in ptops
                           if str(x.get("token", "")).strip() == "" and "-" not in str(x.get("token", "")))
                tot = pneg + ppos
                if tot > 0:
                    p_sign = (pneg if sign < 0 else ppos) / tot
            out.append({"stated": float(sign * stated), "value": float(sign * ev), "sign": sign,
                        "p_sign": p_sign, "p_mode": dist.get(stated, float("nan")),
                        "n_candidates": len(dist)})
        text += t
    return out


def with_retries(fn, retries: int = 4):
    last = ""
    for a in range(retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - explicit retry ladder
            last = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(1.5 * 2 ** a)
    return {"status": f"error: {last}"}
