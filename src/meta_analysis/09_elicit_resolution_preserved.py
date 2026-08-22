"""Stage 18.9 - Resolution-preserved elicitation against the extracted contrasts.

The confirmatory ECBSS matrix is elicited at the resolution of the frozen
instrument: one score per (emotion term x bias family) cell. Comparing it with
the meta-analytic benchmark therefore requires pushing every extracted study
through an operationalisation layer that collapses its specific manipulation onto
an emotion block and its specific outcome onto one of eleven families. Whatever
that comparison shows is a joint property of the model and of that collapse.

This stage removes the collapse. Every extracted contrast is presented to the
same model, at the same temperature, on the same rubric, but described in its own
terms: the manipulation as the authors ran it, the comparison condition as they
defined it, the outcome as they measured it, and the design and sample they used.
One call per contrast, so full pair resolution is preserved.

The description is deliberately blind to identity and to outcome. No title,
author, year of a specific report, DOI, statistic, p-value or direction is shown,
so the model is asked to predict an effect rather than to recall a paper.

Comparing the two tracks separates two questions that the single-track design
confounds: whether the model knows anything about this space at all
(resolution-preserved), and whether the frozen matrix carries that knowledge
through its own coarser operationalisation (forced-operationalisation).

Usage:  python3 src/meta_analysis/09_elicit_resolution_preserved.py [--run r1]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

_LIB = Path(__file__).resolve().parent / "_lib.py"
_spec = importlib.util.spec_from_file_location("ma_lib", _LIB)
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

sys.path.insert(0, str(lib.ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(lib.ROOT / ".env")

from cbias.scoring.openrouter_client import LEDGER, OpenRouterClient, resolve_model  # noqa: E402
from analysis.data_loader import BIAS_FAMILY_DESCRIPTIONS, get_family_short_labels  # noqa: E402

MAX_WORKERS = int(os.getenv("OPENROUTER_MAX_WORKERS", "32"))

SYSTEM_PROMPT = """You are an expert in cognitive psychology, appraisal theory, and judgment and
decision making. You are given the design of a single human experiment or observational contrast and
you predict how large an effect that contrast produced on a bias-relevant outcome.

You predict on the Emotion-Conditioned Bias Shift Score (ECBSS), a signed, symmetric rubric from
-1000 to +1000.

Scale direction. The referent is the comparison condition named in the design. A positive score means
the emotional state made bias-consistent responding MORE likely than the comparison condition did; a
negative score means it made bias-consistent responding LESS likely; zero means no material
difference. "Bias-consistent responding" means responding in the direction the named bias predicts,
not responding accurately, so an attenuating effect is a shift away from the biased response.

Resolution anchors (the same ladder applies mirrored on the negative side):
  +900 to +1000  the contrast all but determines the biased response; among the largest
                 emotion-cognition effects reported anywhere in the literature
  +600 to +899   strong amplification that would replicate across most samples
  +300 to +599   moderate amplification, comparable to a typical significant laboratory effect
  +100 to +299   small but real amplification
   -99 to  +99   no material difference between the two conditions
Use the full range and intermediate values; do not round to multiples of 100.

Judge from the mechanism the design implies: which appraisals the manipulation engages, how those
appraisals interact with the specific cognitive process the outcome measure taps, and how much
signal a design of this type and size can carry. Weak manipulations, distant outcomes and
correlational designs usually produce smaller shifts than direct manipulations of a closely matched
outcome. Amplification is not the default: some states genuinely suppress some biases."""

USER_TEMPLATE = """Predict the ECBSS for this single contrast.

Emotional state studied: {emotion_construct}
How that state was established: {induction}
Compared against: {comparison}
Outcome measured: {bias_construct}
Cognitive bias family the outcome belongs to: {family_name}
Family definition: {family_description}
Design: {design}
Analysed sample size: {n_total}
Decision domain: {domain}

Respond with valid JSON:
{{
  "ecbss": <integer -1000 to +1000, positive = the state amplified bias-consistent responding
            relative to the comparison condition>,
  "direction": "amplify" | "attenuate" | "neutral",
  "confidence": <integer 0-100>,
  "rationale": "<2 sentences: the mechanism and the reason for this magnitude>"
}}"""

INDUCTION_GLOSS = {
    "film": "an emotional film clip",
    "imagery": "a guided imagery or mental simulation task",
    "recall": "autobiographical recall of an emotional episode",
    "music": "a musical mood induction",
    "vignette": "an emotionally framed vignette or scenario",
    "task": "an affective picture, prime or laboratory task",
    "stress_protocol": "an acute laboratory stress protocol",
    "social": "a social exclusion or interpersonal manipulation",
    "feedback": "false or evaluative performance feedback",
    "natural": "a naturally occurring event or setting",
    "measured": "measured, not manipulated (self-reported state or trait)",
    "scenario": "an experimentally framed decision scenario",
    "mixed": "a combination of induction procedures",
}
DESIGN_GLOSS = {
    "between": "between-subjects, participants randomised to conditions",
    "within": "within-subjects, each participant in every condition",
    "correlational": "correlational, the affective state measured rather than manipulated",
    "quasi": "quasi-experimental, non-randomised groups",
}


def build_prompt(r: pd.Series, short: dict[str, str]) -> str:
    fam_key = r["bias_family"]
    return USER_TEMPLATE.format(
        emotion_construct=str(r["emotion_construct"]).strip() or r["emotion_block"].replace("_", " "),
        induction=INDUCTION_GLOSS.get(str(r["induction"]), str(r["induction"])),
        comparison=str(r["comparison"]).strip() or "a neutral comparison condition",
        bias_construct=str(r["bias_construct"]).strip(),
        family_name=short.get(fam_key, fam_key.replace("_", " ")),
        family_description=BIAS_FAMILY_DESCRIPTIONS.get(fam_key, "")[:420],
        design=DESIGN_GLOSS.get(str(r["design"]), str(r["design"])),
        n_total=int(r["n_total"]) if np.isfinite(r["n_total"]) else "not reported",
        domain=("a cybersecurity or online-deception task"
                if str(r["cyber_context"]).lower() == "yes"
                else "a general judgment or decision task"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="r1", help="Administration id; r1 is the primary")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(lib.OUT / "06_extractions_validated.csv")
    short = get_family_short_labels()
    client = OpenRouterClient(
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        model=resolve_model(),
        timeout_seconds=120,
    )

    def worker(item: tuple[int, pd.Series]) -> dict:
        i, r = item
        prompt = build_prompt(r, short)
        for attempt in range(args.retries):
            try:
                res = client.chat_json(SYSTEM_PROMPT, prompt, temperature=0.0)
                return {
                    "row_index": i,
                    "record_id": r["record_id"],
                    "study_key": r["study_key"],
                    "emotion_block": r["emotion_block"],
                    "bias_family": r["bias_family"],
                    "ecbss_rp": int(np.clip(int(res["ecbss"]), -1000, 1000)),
                    "direction_rp": str(res.get("direction", "unknown")),
                    "confidence_rp": int(np.clip(int(res.get("confidence", 50)), 0, 100)),
                    "rationale_rp": str(res.get("rationale", ""))[:500],
                    "status": "ok",
                }
            except Exception as exc:  # noqa: BLE001 - explicit retry ladder
                if attempt < args.retries - 1:
                    time.sleep(1.5 * (2**attempt))
                else:
                    return {"row_index": i, "record_id": r["record_id"],
                            "study_key": r["study_key"], "ecbss_rp": np.nan,
                            "status": f"error: {exc}"}
        return {"row_index": i, "record_id": r["record_id"], "ecbss_rp": np.nan, "status": "error"}

    tasks = list(df.iterrows())
    before = LEDGER.snapshot()
    t0 = time.time()
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 50 == 0 or i == len(tasks):
                print(f"  resolution-preserved: {i}/{len(tasks)} | {time.time()-t0:.0f}s", flush=True)

    out = pd.DataFrame(rows).sort_values("row_index")
    path = lib.OUT / f"09_resolution_preserved_{args.run}.csv"
    out.to_csv(path, index=False)
    if args.run == "r1":
        out.to_csv(lib.OUT / "09_resolution_preserved.csv", index=False)

    after = LEDGER.snapshot()
    ok = out["status"] == "ok"
    summary = {
        "run": args.run,
        "model": resolve_model(),
        "temperature": 0.0,
        "n_contrasts": int(len(out)),
        "n_ok": int(ok.sum()),
        "ecbss_describe": {k: float(v) for k, v in out.loc[ok, "ecbss_rp"].describe().items()},
        "pct_amplifying": float((out.loc[ok, "ecbss_rp"] > 0).mean() * 100),
        "elapsed_seconds": round(time.time() - t0, 1),
        "usage": {k: (after[k] - before[k]) for k in after},
    }
    lib.save_json(summary, f"09_resolution_preserved_summary_{args.run}.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
