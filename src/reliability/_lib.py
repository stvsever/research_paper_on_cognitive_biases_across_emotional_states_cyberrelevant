"""Shared machinery for independent scoring replicates (test-retest reliability).

A *replicate* is a complete, byte-identical re-execution of the three LLM
elicitation stages that produce the study's primary data:

  1. Emotion affective-component scoring  (239 emotions x 5 V-A-C-U-S components)
  2. Bias-family sensitivity profiling    (11 families x 5 components)
  3. Direct ECBSS scoring                 (239 emotions x 11 families)

Prompts, temperature (0.0), schema, and model are held constant across
replicates; the only thing that varies is the sampling occasion. The
between-replicate agreement therefore isolates residual generation
stochasticity of the scoring instrument.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from cbias.scoring.openrouter_client import LEDGER, OpenRouterClient, resolve_model
from cbias.scoring.semantic_dimensions import DIMENSIONS, build_dimension_system_prompt
from analysis.data_loader import BIAS_FAMILY_DESCRIPTIONS, load_emotion_lexicon
from analysis.bias_profiler import (
    SYSTEM_PROMPT as BIAS_SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE as BIAS_USER_TEMPLATE,
)
from analysis.ecbss_scorer import (
    SYSTEM_PROMPT_SINGLE_POINT as ECBSS_SYSTEM_PROMPT_SINGLE_POINT,
    SYSTEM_PROMPT as ECBSS_SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE as ECBSS_USER_TEMPLATE,
)

STAGE_DIR = ROOT / "src/review_stages/19_reliability_test_retest"
DIMS = ["V", "A", "C", "U", "S"]
MAX_WORKERS = int(os.getenv("OPENROUTER_MAX_WORKERS", "48"))


# ── Emotion V-A-C-U-S prompts (mirrors cbias.scoring.emotion_semantic_scoring) ──

def emotion_system_prompt(single_point: bool = False) -> str:
    return build_dimension_system_prompt(single_point)


def emotion_user_prompt(emotion: str) -> str:
    schema = {
        d.code: {
            "right_pole_score_0_1000": 0,
            "confidence_0_1": 0.0,
            "note": "short evidence sentence",
        }
        for d in DIMENSIONS
    }
    requested = {"emotion": emotion, "scores": schema, "rationale": "<=30 words summary"}
    return "\n".join(
        [
            f"Emotion term: {emotion}",
            "Return JSON matching this schema exactly:",
            json.dumps(requested, ensure_ascii=True),
        ]
    )


# ── Generic parallel driver ────────────────────────────────────────────────────

def _run_parallel(
    tasks: list[Any],
    worker: Callable[[Any], dict],
    label: str,
    max_workers: int = MAX_WORKERS,
    report_every: int = 0,
) -> list[dict]:
    total = len(tasks)
    step = report_every or max(1, min(200, total // 8))
    out: list[dict] = []
    errors = 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(worker, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            out.append(r)
            errors += r.get("status") != "ok"
            if i % step == 0 or i == total:
                el = time.time() - start
                rate = i / max(el, 1e-9)
                print(
                    f"    {label}: {i}/{total} ({errors} err) "
                    f"| {rate:.1f}/s | ETA {max(total - i, 0) / max(rate, 1e-9):.0f}s",
                    flush=True,
                )
    return out


def _client(timeout: int = 75) -> OpenRouterClient:
    """Client for one elicitation stage.

    The read timeout is deliberately short. A small fraction of requests are
    accepted by the gateway and then never answered; at this call volume a long
    timeout turns a handful of those into tens of minutes of wall clock, whereas
    a short one lets the retry ladder recover them in seconds.
    """
    # Optional pinned provider (logged with the run): OPENROUTER_PROVIDER, e.g. "deepinfra",
    # with OPENROUTER_QUANTIZATIONS, e.g. "fp8". Phase 1 v1 runs used default routing.
    provider = None
    if os.getenv("OPENROUTER_PROVIDER"):
        provider = {"only": [os.environ["OPENROUTER_PROVIDER"]], "allow_fallbacks": False, "data_collection": "deny"}
        if os.getenv("OPENROUTER_QUANTIZATIONS"):
            provider["quantizations"] = os.environ["OPENROUTER_QUANTIZATIONS"].split(",")
    return OpenRouterClient(
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        model=resolve_model(),
        timeout_seconds=timeout,
        provider=provider,
    )


# ── Stage A: emotion affective-component scoring ───────────────────────────────

def score_emotions(emotions: list[str], retries: int = 4) -> pd.DataFrame:
    client = _client()
    sys_p = emotion_system_prompt()

    def worker(emotion: str) -> dict:
        for attempt in range(retries):
            try:
                payload = client.chat_json(sys_p, emotion_user_prompt(emotion), temperature=0.0)
                blob = payload.get("scores", {}) or {}
                row: dict[str, Any] = {"emotion": emotion, "status": "ok"}
                for d in DIMS:
                    cell = blob.get(d) or blob.get(d.lower()) or {}
                    if not isinstance(cell, dict):
                        cell = {}
                    right = cell.get("right_pole_score_0_1000", cell.get("score_0_1000"))
                    right = int(np.clip(int(right), 0, 1000))
                    row[d] = 2 * right - 1000
                    row[f"{d}_conf"] = float(np.clip(float(cell.get("confidence_0_1", 0.5)), 0, 1))
                row["rationale"] = str(payload.get("rationale", ""))[:400]
                return row
            except Exception as exc:  # noqa: BLE001 - explicit retry ladder
                if attempt < retries - 1:
                    time.sleep(1.5 * (2**attempt))
                else:
                    return {"emotion": emotion, "status": f"error: {exc}"}
        return {"emotion": emotion, "status": "error"}

    rows = _run_parallel(emotions, worker, "emotions")
    df = pd.DataFrame(rows).sort_values("emotion").set_index("emotion")
    return df


# ── Stage B: bias-family sensitivity profiling ─────────────────────────────────

def score_bias_profiles(retries: int = 4) -> dict[str, dict]:
    client = _client(timeout=90)

    def worker(item: tuple[str, str]) -> dict:
        key, desc = item
        name = key.replace("_", " ").title()
        prompt = BIAS_USER_TEMPLATE.format(family_name=name, family_description=desc)
        for attempt in range(retries):
            try:
                res = client.chat_json(BIAS_SYSTEM_PROMPT, prompt, temperature=0.0)
                out = {d: int(np.clip(int(res[d]), -100, 100)) for d in DIMS}
                out.update(
                    {
                        "family_key": key,
                        "family_name": name,
                        "rationale": str(res.get("rationale", ""))[:600],
                        "status": "ok",
                    }
                )
                return out
            except Exception as exc:  # noqa: BLE001
                if attempt < retries - 1:
                    time.sleep(1.5 * (2**attempt))
                else:
                    return {
                        "family_key": key,
                        "family_name": name,
                        **{d: 0 for d in DIMS},
                        "rationale": f"Error: {exc}",
                        "status": "error",
                    }
        return {"family_key": key, "status": "error"}

    rows = _run_parallel(list(BIAS_FAMILY_DESCRIPTIONS.items()), worker, "bias-profiles", max_workers=11)
    return {r["family_key"]: r for r in rows}


# ── Stage C: direct ECBSS scoring ──────────────────────────────────────────────

def score_ecbss(emotions: list[str], family_keys: list[str], retries: int = 4) -> tuple[pd.DataFrame, list[dict]]:
    client = _client()
    tasks = [(e, f) for e in emotions for f in family_keys]

    def worker(item: tuple[str, str]) -> dict:
        emotion, fk = item
        prompt = ECBSS_USER_TEMPLATE.format(
            emotion=emotion,
            family_name=fk.replace("_", " ").title(),
            family_description=BIAS_FAMILY_DESCRIPTIONS[fk][:600],
        )
        for attempt in range(retries):
            try:
                res = client.chat_json(ECBSS_SYSTEM_PROMPT, prompt, temperature=0.0)
                return {
                    "emotion": emotion,
                    "family_key": fk,
                    "ecbss": int(np.clip(int(res["ecbss"]), -1000, 1000)),
                    "direction": str(res.get("direction", "unknown")),
                    "confidence": int(np.clip(int(res.get("confidence", 50)), 0, 100)),
                    "rationale": str(res.get("rationale", ""))[:500],
                    "status": "ok",
                }
            except Exception as exc:  # noqa: BLE001
                if attempt < retries - 1:
                    time.sleep(1.5 * (2**attempt))
                else:
                    return {
                        "emotion": emotion,
                        "family_key": fk,
                        "ecbss": np.nan,
                        "direction": "error",
                        "confidence": 0,
                        "rationale": f"Error: {exc}",
                        "status": "error",
                    }
        return {"emotion": emotion, "family_key": fk, "ecbss": np.nan, "status": "error"}

    rows = _run_parallel(tasks, worker, "ecbss")
    raw = pd.DataFrame(rows)
    mat = raw.pivot_table(index="emotion", columns="family_key", values="ecbss", aggfunc="first")
    mat = mat.reindex(columns=family_keys)
    mat.columns.name = None
    mat.index.name = "emotion"
    return mat, rows


# ── Replicate orchestration ────────────────────────────────────────────────────

def run_replicate(run_id: str) -> dict:
    out_dir = STAGE_DIR / "outputs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    emotions = sorted(load_emotion_lexicon(), key=str.lower)
    family_keys = list(BIAS_FAMILY_DESCRIPTIONS.keys())
    model = resolve_model()
    print(f"\n=== Replicate '{run_id}' | model={model} | {len(emotions)} emotions x {len(family_keys)} families ===")

    t0 = time.time()
    before = LEDGER.snapshot()

    print("  [A] Emotion affective-component scoring...", flush=True)
    emo = score_emotions(emotions)
    emo.to_csv(out_dir / "emotion_vacus.csv")

    print("  [B] Bias-family sensitivity profiling...", flush=True)
    profiles = score_bias_profiles()
    (out_dir / "bias_sensitivity_profiles.json").write_text(json.dumps(profiles, indent=2))

    print("  [C] Direct ECBSS scoring...", flush=True)
    ecbss, raw_rows = score_ecbss(emotions, family_keys)
    ecbss.to_csv(out_dir / "ecbss_direct.csv")
    with open(out_dir / "ecbss_direct_raw.jsonl", "w") as fh:
        for r in raw_rows:
            fh.write(json.dumps(r) + "\n")

    after = LEDGER.snapshot()
    meta = {
        "run_id": run_id,
        "model": model,
        "temperature": 0.0,
        "reasoning": "disabled",
        "provider": os.getenv("OPENROUTER_PROVIDER", "default routing"),
        "n_emotions": int(len(emotions)),
        "n_families": int(len(family_keys)),
        "n_ecbss_cells": int(ecbss.notna().sum().sum()),
        "n_emotion_ok": int((emo["status"] == "ok").sum()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "usage": {k: after[k] - before[k] if isinstance(after[k], (int, float)) else after[k] for k in after},
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta["usage"]["cost_usd"] = round(after["cost_usd"] - before["cost_usd"], 6)
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return meta
