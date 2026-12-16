"""Stage 25 (supplementary comparison): structured decision models forecast the meta-analytic benchmark.

Each harmonised contrast of Stage 18 is sent to the OpenRouter Decisions API with the blinded contrast
description of the language-model forecasts as `state`, one `score` question over nine ordered bands of
Hedges' g and one `noul` question (is g positive). The forecast is the probability-weighted mean of the
band midpoints. Usage:
  python src/decision_models/02_benchmark_forecasts.py --limit 2      # smoke test
  python src/decision_models/02_benchmark_forecasts.py                # all contrasts, all models
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/review_stages/25_structured_decision_models/outputs/benchmark"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("fc", ROOT / "src/meta_analysis/09_elicit_resolution_preserved.py")
fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc)
from analysis.data_loader import get_family_short_labels  # noqa: E402

MODELS = ["typesafe/jev-1.14", "perplexity/pplx-decider-v1.2", "openai/gpt-6-luna-decisions",
          "google/gemini-decision-1", "liquid/d1.3-ultra"]
BANDS = [("g below -0.80: large shift away from the bias-consistent pole", -1.00),
         ("g from -0.80 to -0.50: medium-to-large shift away from the bias-consistent pole", -0.65),
         ("g from -0.50 to -0.20: small-to-medium shift away from the bias-consistent pole", -0.35),
         ("g from -0.20 to -0.05: very small shift away from the bias-consistent pole", -0.125),
         ("g from -0.05 to +0.05: no material difference", 0.0),
         ("g from +0.05 to +0.20: very small shift toward the bias-consistent pole", 0.125),
         ("g from +0.20 to +0.50: small-to-medium shift toward the bias-consistent pole", 0.35),
         ("g from +0.50 to +0.80: medium-to-large shift toward the bias-consistent pole", 0.65),
         ("g above +0.80: large shift toward the bias-consistent pole", 1.00)]
CAP_USD = 0.40   # hard spending cap of one run, USD
spent = 0.0; lock = threading.Lock()


def api_key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPENROUTER_API_KEY in .env")


def state_text(r: pd.Series, short: dict) -> str:
    system, user = fc.build_prompt(r, short, "deliberative")
    user = user.split("Respond with valid JSON")[0].strip()
    return system.strip() + "\n\nTHE CONTRAST TO FORECAST\n" + user


def ask(model: str, state: str, key: str) -> dict:
    global spent
    body = {"model": model, "state": state, "questions": {
        "g_band": {"type": "score", "instructions": "Which band contains the harmonised Hedges' g that this published contrast reported? Positive g means the emotional state shifted responding toward the bias-consistent pole stated in the description, relative to the comparison condition.",
                   "criteria": [b for b, _ in BANDS]},
        "g_positive": {"type": "noul", "instructions": "Is the harmonised Hedges' g that this contrast reported positive, that is, did the emotional state shift responding toward the bias-consistent pole relative to the comparison condition?"}}}
    for attempt in range(4):
        with lock:
            if spent >= CAP_USD:
                raise RuntimeError("cap reached")
        try:
            r = requests.post("https://openrouter.ai/api/v1/decisions", json=body, timeout=120,
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            if r.status_code == 200:
                d = r.json()
                with lock:
                    spent += float(d.get("usage", {}).get("cost") or 0)
                return d
            if r.status_code in (400, 401, 402, 403, 404):
                return {"error": r.status_code, "text": r.text[:400]}
        except requests.RequestException as e:  # noqa: PERF203
            err = str(e)
        time.sleep(2 * (attempt + 1))
    return {"error": "retries exhausted"}


def parse(d: dict) -> dict:
    out = {"g_expected": None, "p_positive": None, "score_index": None, "probs": None, "cost": None, "error": d.get("error")}
    a = d.get("answers") or {}
    gb, gp = a.get("g_band") or {}, a.get("g_positive") or {}
    if gb.get("type") == "score":
        out["score_index"] = gb.get("score")
        pr = gb.get("probabilities")
        if pr:
            tot = sum(float(v) for v in pr.values())
            out["probs"] = json.dumps(pr)
            out["g_expected"] = sum(float(pr.get(str(i), 0)) * m for i, (_, m) in enumerate(BANDS)) / tot if tot else None
        elif gb.get("score") is not None:
            s = float(gb["score"]); i = min(int(s), len(BANDS) - 2); f = s - i
            out["g_expected"] = BANDS[i][1] * (1 - f) + BANDS[i + 1][1] * f
    if gp.get("type") == "noul":
        out["p_positive"] = gp.get("noul")
    out["cost"] = (d.get("usage") or {}).get("cost")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); ap.add_argument("--models", nargs="*")
    ap.add_argument("--contrasts", default=str(ROOT / "src/review_stages/18_meta_analytic_calibration/outputs/07_effects_harmonised.csv"), help="harmonised contrasts of Stage 18")
    ap.add_argument("--tag", default="", help="output suffix, e.g. r2 for the rebuilt benchmark")
    a = ap.parse_args()
    key = api_key(); short = get_family_short_labels()
    df = pd.read_csv(a.contrasts)
    if a.limit:
        df = df.head(a.limit)
    models = a.models or MODELS
    jobs = [(m, i, state_text(r, short)) for m in models for i, r in df.iterrows()]
    rows = []
    with ThreadPoolExecutor(16) as ex:
        futs = {ex.submit(ask, m, s, key): (m, i) for m, i, s in jobs}
        for f in as_completed(futs):
            m, i = futs[f]
            try:
                p = parse(f.result())
            except Exception as e:  # noqa: BLE001
                p = {"error": str(e)}
            rows.append({"model": m, "row": i, **p})
    res = pd.DataFrame(rows).sort_values(["model", "row"])
    name = "smoke.csv" if a.limit else (f"forecasts_{a.tag}.csv" if a.tag else "forecasts.csv")
    res.to_csv(OUT / name, index=False)
    print(res.groupby("model").agg(n=("row", "size"), ok=("g_expected", "count"), cost=("cost", "sum")).to_string())
    print(f"total cost USD {spent:.4f}")
    if a.limit:
        print(res[["model", "row", "g_expected", "p_positive", "score_index", "error"]].to_string())


if __name__ == "__main__":
    main()
