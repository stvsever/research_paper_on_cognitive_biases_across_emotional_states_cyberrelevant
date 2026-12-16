"""Stage 25 (supplementary comparison): the emotion x bias matrix scored by structured decision models.

One OpenRouter Decisions API request per (model, emotion, batch of at most 20 biases), with one `score`
question per bias over seven ordered levels that mirror the anchor bands of the language-model rubric;
the cell value is the probability-weighted mean of the level midpoints (ECBSS points). Batches follow the
permutation scheme of Stage 23 with a randomisation tag of their own per model. Resumable: answers are
cached per model in src/review_stages/25_structured_decision_models/outputs/matrix/<model>.jsonl.
Usage:
  python src/decision_models/01_score_matrix.py --smoke            # 1 emotion x 1 batch x 5 models
  python src/decision_models/01_score_matrix.py --run --cap 4.0    # full matrix, hard cap in USD
  python src/decision_models/01_score_matrix.py --run --retest     # the retest subsample of Stage 23
  python src/decision_models/01_score_matrix.py --assemble         # matrices per model and their mean
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd, requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src/review_stages/25_structured_decision_models/outputs/matrix"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src/reliability"))
spec = importlib.util.spec_from_file_location("leaf", ROOT / "src/reliability/09_leaf_rescore.py")
leaf = importlib.util.module_from_spec(spec); spec.loader.exec_module(leaf)
MODELS = {"jev": "typesafe/jev-1.14", "decider": "perplexity/pplx-decider-v1.2", "luna_dec": "openai/gpt-6-luna-decisions",
          "gemini_dec": "google/gemini-decision-1", "d13ultra": "liquid/d1.3-ultra"}
LEVELS = [("Strong attenuation (ECBSS -600 to -1000)", -750), ("Moderate attenuation (-300 to -599)", -450),
          ("Small attenuation (-100 to -299)", -200), ("No material change (-99 to +99)", 0),
          ("Small amplification (+100 to +299)", 200), ("Moderate amplification (+300 to +599)", 450),
          ("Strong amplification (+600 to +1000)", 750)]
STATE = ("Task: rate how an emotional state changes susceptibility to cognitive biases in cyber-relevant decision contexts. "
         "A cyber-relevant decision context is a judgment or decision made in a digitally mediated environment in which "
         "adversaries, platforms or automated systems can exploit or shape it (for example security and privacy choices, "
         "responses to fraud and social engineering, the evaluation of online information including information targeted "
         "by influence operations, and interaction with automated or AI systems). The referent is the same person in an "
         "affectively neutral state facing the same judgment. Amplification means the biased response becomes more likely; "
         "attenuation means it becomes less likely (a shift away from the biased response, not a better mood). "
         "Judge from appraisal theory, dual-process theory and the empirical literature on emotion and cognition. "
         "Each question names one bias with its definition; rate each bias on its own.\n\n"
         "Emotional state: \"{emotion}\"")
spent = 0.0; lock = threading.Lock()


def key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no key")


def body(model: str, emotion: str, leaves: list[str], inst) -> dict:
    qs = {}
    for i, lv in enumerate(leaves, 1):
        lab, d = inst.meta[lv]["label"], inst.meta[lv].get("definition", "")
        qs[f"b{i:02d}"] = {"type": "score", "criteria": [l for l, _ in LEVELS],
                           "instructions": f"{lab}: {d} Shift in susceptibility relative to a neutral state?"}
    return {"model": model, "state": STATE.format(emotion=emotion), "questions": qs}


def post(b: dict, k: str, cap: float) -> dict:
    global spent
    for attempt in range(5):
        with lock:
            if spent >= cap:
                return {"error": "cap"}
        try:
            r = requests.post("https://openrouter.ai/api/v1/decisions", json=b, timeout=180,
                              headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"})
            if r.status_code == 200:
                d = r.json()
                with lock:
                    spent += float((d.get("usage") or {}).get("cost") or 0)
                return d
            if r.status_code in (400, 401, 402, 403, 404):
                return {"error": r.status_code, "text": r.text[:500]}
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return {"error": "retries"}


def value(a: dict) -> float | None:
    if not a or a.get("type") != "score":
        return None
    pr = a.get("probabilities")
    if pr:
        tot = sum(float(v) for v in pr.values())
        return sum(float(pr.get(str(i), 0)) * m for i, (_, m) in enumerate(LEVELS)) / tot if tot else None
    s = a.get("score")
    if s is None:
        return None
    i = min(int(s), len(LEVELS) - 2); f = float(s) - i
    return LEVELS[i][1] * (1 - f) + LEVELS[i + 1][1] * f


RETEST = False   # --retest: one call per (model, emotion) with the Stage 23 retest leaves, presented in a new order


def jobs(inst, emotions, only=None):
    nb = inst.n_batches
    for mk, mid in MODELS.items():
        if only and mk not in only:
            continue
        for e in emotions:
            if RETEST:
                yield mk, mid, e, 1, list(leaf.retest_batch(f"dec_{mk}", "rt", e, inst.ids))
                continue
            for bi, lv in enumerate(leaf.draw_batches(f"dec_{mk}", "d1", e, inst.ids, nb), 1):
                yield mk, mid, e, bi, list(lv)


def _path(mk):
    return OUT / (f"retest_{mk}.jsonl" if RETEST else f"{mk}.jsonl")


def run(emotions, cap, workers=48, only=None):
    inst = leaf.Instrument(require_definitions=True)
    k = key()
    done = {}
    for mk in MODELS:
        p = _path(mk)
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if r.get("ok"):
                    done[(mk, r["emotion"], r["batch"])] = True
    todo = [j for j in jobs(inst, emotions, only) if (j[0], j[2], j[3]) not in done]
    print(f"{len(todo)} requests to send ({len(done)} cached); cap USD {cap:.2f}")
    fh = {mk: _path(mk).open("a") for mk in MODELS}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(post, body(mid, e, lv, inst), k, cap): (mk, e, bi, lv) for mk, mid, e, bi, lv in todo}
        for n, f in enumerate(as_completed(futs), 1):
            mk, e, bi, lv = futs[f]
            d = f.result()
            ans = d.get("answers") or {}
            vals = [value(ans.get(f"b{i:02d}")) for i in range(1, len(lv) + 1)]
            ok = "error" not in d and all(v is not None for v in vals)
            rec = {"emotion": e, "batch": bi, "leaves": lv, "values": vals, "ok": ok,
                   "cost": (d.get("usage") or {}).get("cost"), "error": d.get("error"), "text": d.get("text")}
            with lock:
                fh[mk].write(json.dumps(rec) + "\n"); fh[mk].flush()
            if n % 500 == 0:
                print(f"  {n}/{len(todo)} | USD {spent:.3f}", flush=True)
    print(f"spent USD {spent:.4f}")


def assemble():
    mats = {}
    for mk in MODELS:
        p = OUT / f"{mk}.jsonl"
        if not p.exists():
            continue
        rows = [r for r in map(json.loads, p.read_text().splitlines()) if r.get("ok")]
        long = pd.DataFrame([{"emotion": r["emotion"], "leaf_id": lv, "ecbss": v} for r in rows for lv, v in zip(r["leaves"], r["values"])])
        m = long.drop_duplicates(["emotion", "leaf_id"], keep="last").pivot(index="emotion", columns="leaf_id", values="ecbss")
        m.to_csv(OUT / f"matrix_{mk}.csv"); mats[mk] = m
    if mats:
        mean = sum(mats.values()) / len(mats)
        mean.to_csv(OUT / "matrix_decision_mean.csv")
        print({k: v.shape for k, v in mats.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--assemble", action="store_true"); ap.add_argument("--cap", type=float, default=4.0)
    ap.add_argument("--retest", action="store_true", help="the retest subsample instead of the matrix")
    a = ap.parse_args()
    RETEST = a.retest
    if a.smoke:
        inst = leaf.Instrument(require_definitions=True)
        k = key(); e = "panicked"
        for mk, mid in MODELS.items():
            lv = leaf.draw_batches(f"dec_{mk}", "d1", e, inst.ids, inst.n_batches)[0]
            d = post(body(mid, e, list(lv), inst), k, 0.05)
            ans = d.get("answers") or {}
            vals = [value(ans.get(f"b{i:02d}")) for i in range(1, len(lv) + 1)]
            print(mk, "error" if "error" in d else "ok", d.get("error") or "", str(d.get("text") or "")[:160],
                  "| n values", sum(v is not None for v in vals), "of", len(lv), "| cost", (d.get("usage") or {}).get("cost"),
                  "| first", [round(v) if v is not None else None for v in vals[:5]])
    elif a.run:
        run(leaf.emotions_list(), a.cap)
    elif a.assemble:
        assemble()
