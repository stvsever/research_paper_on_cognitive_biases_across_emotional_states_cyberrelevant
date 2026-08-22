"""Stage 18.9 - Resolution-preserved forecasts of the extracted contrasts.

The confirmatory ECBSS matrix is elicited at the resolution of the frozen
instrument: one rubric score per (emotion term x bias family) cell, with no
knowledge of any particular study. Comparing that matrix with the meta-analytic
benchmark therefore requires pushing every extracted study through an
operationalisation layer that collapses its manipulation onto an emotion block
and its outcome onto one of eleven families. Whatever such a comparison shows is
a joint property of the model and of that collapse.

This stage removes the collapse and asks the criterion's own question. Every
extracted contrast is presented to the same model, at the same temperature, as a
blinded forecasting problem: the manipulation as the authors ran it, the
comparison condition as they defined it, the outcome as they measured it, the
design, the analysed sample and the type of statistic the authors reported. The
model returns a forecast of the harmonised Hedges' g itself, with an explicit
sign convention, an 80% prediction interval and a sign probability. One call per
contrast, so full pair resolution is preserved, and the forecast is already on
the criterion metric, so no scale conversion stands between prediction and
evaluation.

Three generation regimes are run on identical inputs so that the contributions
of resolution, metric and deliberation can be separated:

  rubric        the original -1000/+1000 ECBSS rubric, one call per contrast,
                chain-of-thought suppressed (isolates resolution from metric)
  direct        Hedges' g forecast, chain-of-thought suppressed, the response
                schema ordering a mechanism statement and two design ratings
                before the estimate (same generation regime as the matrix)
  deliberative  Hedges' g forecast with chain-of-thought enabled (primary)

The description is blind to identity and to outcome. No title, author, year,
identifier, statistic value, p-value or observed direction is shown, so the
model predicts an effect rather than recalls a report.

Usage:  python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode deliberative --run r1
        python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode direct --run r1
        python3 src/meta_analysis/09_elicit_resolution_preserved.py --mode rubric --run r1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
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
PRIMARY_MODE = "deliberative"

# ── Forecast prompts (direct and deliberative regimes) ───────────────────────

FORECAST_SYSTEM_PROMPT = """You are an expert meta-analyst in affective science, cognitive psychology and judgment and
decision making. You forecast the result of a single human study from a blinded description of its
design. You are not told the result; you are predicting it.

WHAT YOU PREDICT
The quantity is Hedges' g: the standardised mean difference between the emotional-state condition
and its comparison condition on the study's bias-relevant outcome, corrected for small-sample bias
and expressed on the between-subjects metric whatever the design. Within-subject contrasts are placed
on the between-subject scale. Correlational designs are converted from the correlation r between the
affective measure and the outcome with d = 2r / sqrt(1 - r^2), so r = .10, .24 and .37 correspond to
g of about 0.20, 0.50 and 0.80. Partial eta-squared is converted through r = sqrt(eta_p^2), odds
ratios through d = ln(OR) * sqrt(3) / pi, and standardised regression coefficients are treated as r.

SIGN CONVENTION
Positive g: the emotional state, relative to its comparison condition, INCREASED bias-consistent
responding, that is, responding in the direction the named bias predicts (more of the named bias:
more false alarms, a stronger halo, steeper discounting, larger risk overestimation, more compliance,
more disclosure, and so on). Negative g: the state DECREASED bias-consistent responding. Zero: no
difference. The sign refers to the named bias, not to accuracy and not to the pleasantness of the
state. Decide the sign from the mechanism; amplification is common in this literature but not
universal, and some states genuinely suppress some biases (sadness can reduce heuristic reliance,
anxiety can reduce disclosure, positive affect can reduce loss aversion).

MAGNITUDE ANCHORS (absolute value of g)
  0.00 to 0.10  negligible, indistinguishable from zero in ordinary samples
  about 0.20    small; needs several hundred participants to detect reliably
  0.35 to 0.50  the typical significant laboratory effect of an incidental emotion on judgment
  about 0.80    large; usually confined to strong clinical-group contrasts, trait-group extremes or
                within-subject contrasts of emotional against neutral material
  above 1.20    very large; implausible for brief inductions and ordinary outcome measures
Published estimates tend to exceed true effects because of selective reporting and small samples.
Predict the published estimate that this design would most plausibly yield.

HOW TO JUDGE
Weigh (1) the strength and specificity of the affective manipulation or measure: clinical-group and
extreme-trait contrasts and direct measures of the state during the task usually give larger values
than brief primes, films or recall tasks; (2) how directly the outcome taps the named bias and how
closely the state's appraisal profile engages that bias's mechanism; (3) the design: within-subject
and correlational self-report designs commonly yield larger standardised values than between-subject
inductions, and small samples yield noisier and, when published, larger estimates; (4) the statistic
the authors reported, because conversions from partial eta-squared and from correlations tend to run
higher than g computed from a raw mean difference.

RESOLUTION
Report g to two decimals and use the full continuum (values such as 0.23, 0.41 or 0.67 are expected).
Do not default to conventional values such as 0.20, 0.30 or 0.50 unless your best estimate genuinely
lands there. Give an 80% prediction interval for the published estimate and the probability that the
published sign is positive."""

FORECAST_USER_TEMPLATE = """Forecast the harmonised Hedges' g for this single contrast.

Emotional state studied: {emotion_construct}
How that state was established: {induction}
Comparison condition: {comparison}
Outcome measured: {bias_construct}
Cognitive-bias family of the outcome: {family_name}
Family definition: {family_description}
Design: {design}
Analysed sample: {sample}
Statistic the authors reported, from which g was derived: {es_type}
Decision domain: {domain}

Bias-consistent direction on this outcome (the pole that counts as positive g): {bias_pole}
Positive g = the emotional state shifted responding toward that pole relative to the comparison
condition; negative g = it shifted responding away from it.

Respond with valid JSON in exactly this field order:
{{
  "mechanism": "<two or three sentences: the appraisal the state engages, how it acts on the cognitive
                process the outcome taps, and what that implies for the direction and size of g>",
  "manipulation_strength": <integer 1 (weak, diffuse) to 5 (strong, specific)>,
  "outcome_directness": <integer 1 (indirect proxy of the bias) to 5 (direct measure of the bias)>,
  "p_positive": <integer 0 to 100: probability that the published g is positive>,
  "g_hat": <signed number with two decimals>,
  "g_low80": <signed number: lower bound of an 80% prediction interval>,
  "g_high80": <signed number: upper bound of an 80% prediction interval>
}}"""

# ── Rubric prompts (original per-contrast ECBSS elicitation) ─────────────────

RUBRIC_SYSTEM_PROMPT = """You are an expert in cognitive psychology, appraisal theory, and judgment and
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

RUBRIC_USER_TEMPLATE = """Predict the ECBSS for this single contrast.

Emotional state studied: {emotion_construct}
How that state was established: {induction}
Compared against: {comparison}
Outcome measured: {bias_construct}
Bias-consistent direction on this outcome (the pole that counts as positive): {bias_pole}
Cognitive bias family the outcome belongs to: {family_name}
Family definition: {family_description}
Design: {design}
Analysed sample size: {n_total}
Decision domain: {domain}

Respond with valid JSON:
{{
  "ecbss": <integer -1000 to +1000, positive = the state shifted responding toward the
            bias-consistent pole relative to the comparison condition>,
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
    "measured": "measured rather than manipulated (self-reported state, trait or clinical status)",
    "scenario": "an experimentally framed decision scenario",
    "mixed": "a combination of induction procedures",
}
DESIGN_GLOSS = {
    "between": "between-subjects, participants randomised or assigned to separate conditions",
    "within": "within-subjects, each participant contributing to every condition",
    "correlational": "correlational, the affective state measured and related to the outcome",
    "quasi": "quasi-experimental, pre-existing non-randomised groups",
}
ES_TYPE_GLOSS = {
    "d": "Cohen's d from a two-condition mean comparison",
    "g": "Hedges' g from a two-condition mean comparison",
    "r": "a correlation coefficient between the affective measure and the outcome",
    "eta2p": "partial eta-squared from an analysis of variance",
    "f": "an F statistic for the affective contrast",
    "t_ind": "an independent-samples t statistic",
    "t_paired": "a paired-samples t statistic",
    "or": "an odds ratio",
    "beta": "a standardised regression coefficient, usually adjusted for covariates",
    "smd_means": "condition means and standard deviations",
}


def _sample(r: pd.Series) -> str:
    n = r["n_total"]
    n1, n2 = r["n1"], r["n2"]
    if not np.isfinite(n):
        return "not reported"
    if np.isfinite(n1) and np.isfinite(n2) and n1 > 1 and n2 > 1:
        return f"N = {int(n)} ({int(n1)} and {int(n2)} in the two conditions)"
    return f"N = {int(n)}"


def build_prompt(r: pd.Series, short: dict[str, str], mode: str) -> tuple[str, str]:
    fam_key = r["bias_family"]
    common = dict(
        emotion_construct=str(r["emotion_construct"]).strip() or r["emotion_block"].replace("_", " "),
        induction=INDUCTION_GLOSS.get(str(r["induction"]), str(r["induction"])),
        comparison=str(r["comparison"]).strip() or "a neutral comparison condition",
        bias_construct=str(r["bias_construct"]).strip(),
        bias_pole=str(r["bias_pole"]).strip(),
        family_name=short.get(fam_key, fam_key.replace("_", " ")),
        family_description=BIAS_FAMILY_DESCRIPTIONS.get(fam_key, "")[:420],
        design=DESIGN_GLOSS.get(str(r["design"]), str(r["design"])),
        domain=("a cybersecurity or online-deception task"
                if str(r["cyber_context"]).lower() == "yes"
                else "a general judgment or decision task"),
    )
    if mode == "rubric":
        user = RUBRIC_USER_TEMPLATE.format(
            n_total=int(r["n_total"]) if np.isfinite(r["n_total"]) else "not reported", **common)
        return RUBRIC_SYSTEM_PROMPT, user
    user = FORECAST_USER_TEMPLATE.format(
        sample=_sample(r), es_type=ES_TYPE_GLOSS.get(str(r["es_type"]), str(r["es_type"])), **common)
    return FORECAST_SYSTEM_PROMPT, user


_NUM = re.compile(r"[-+]?\d*\.?\d+")


def _num(x, lo: float, hi: float) -> float:
    """Coerce a model field to a float inside [lo, hi]; NaN if unusable."""
    try:
        if isinstance(x, str):
            m = _NUM.search(x)
            x = m.group(0) if m else None
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(v):
        return np.nan
    return float(np.clip(v, lo, hi))


def parse_forecast(res: dict) -> dict:
    g = _num(res.get("g_hat"), -3.0, 3.0)
    if not np.isfinite(g):
        raise ValueError("no usable g_hat in response")
    lo = _num(res.get("g_low80"), -4.0, 4.0)
    hi = _num(res.get("g_high80"), -4.0, 4.0)
    if np.isfinite(lo) and np.isfinite(hi) and lo > hi:
        lo, hi = hi, lo
    return {
        "g_hat": g,
        "g_low80": lo,
        "g_high80": hi,
        "p_positive": _num(res.get("p_positive"), 0, 100),
        "manipulation_strength": _num(res.get("manipulation_strength"), 1, 5),
        "outcome_directness": _num(res.get("outcome_directness"), 1, 5),
        "mechanism": str(res.get("mechanism", ""))[:700],
    }


def parse_rubric(res: dict) -> dict:
    e = _num(res.get("ecbss"), -1000, 1000)
    if not np.isfinite(e):
        raise ValueError("no usable ecbss in response")
    return {
        "ecbss_rp": int(round(e)),
        "direction_rp": str(res.get("direction", "unknown")),
        "confidence_rp": _num(res.get("confidence", 50), 0, 100),
        "rationale_rp": str(res.get("rationale", ""))[:500],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=PRIMARY_MODE, choices=["rubric", "direct", "deliberative"])
    ap.add_argument("--run", default="r1", help="Administration id; r1 is the primary")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--retries", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(lib.OUT / "06_extractions_validated.csv")
    short = get_family_short_labels()
    client = OpenRouterClient(
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        model=resolve_model(),
        timeout_seconds=150,
        disable_reasoning=(args.mode != "deliberative"),
    )
    parse = parse_rubric if args.mode == "rubric" else parse_forecast

    def worker(item: tuple[int, pd.Series]) -> dict:
        i, r = item
        system, prompt = build_prompt(r, short, args.mode)
        base = {"row_index": i, "record_id": r["record_id"], "study_key": r["study_key"],
                "emotion_block": r["emotion_block"], "bias_family": r["bias_family"]}
        last = "unknown"
        for attempt in range(args.retries):
            try:
                res = client.chat_json(system, prompt, temperature=0.0)
                usage = client.last_usage()
                out = parse(res)
                out["reasoning_tokens"] = int(
                    (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                out["completion_tokens"] = int(usage.get("completion_tokens") or 0)
                out["status"] = "ok"
                return {**base, **out}
            except Exception as exc:  # noqa: BLE001 - explicit retry ladder
                last = f"{type(exc).__name__}: {exc}"[:160]
                if attempt < args.retries - 1:
                    time.sleep(1.5 * (2 ** attempt))
        return {**base, "status": f"error: {last}"}

    tasks = list(df.iterrows())
    before = LEDGER.snapshot()
    t0 = time.time()
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 50 == 0 or i == len(tasks):
                print(f"  {args.mode}/{args.run}: {i}/{len(tasks)} | {time.time()-t0:.0f}s", flush=True)

    out = pd.DataFrame(rows).sort_values("row_index")
    path = lib.OUT / f"09_resolution_preserved_{args.mode}_{args.run}.csv"
    out.to_csv(path, index=False)
    if args.mode == PRIMARY_MODE and args.run == "r1":
        out.to_csv(lib.OUT / "09_resolution_preserved.csv", index=False)

    after = LEDGER.snapshot()
    ok = out["status"] == "ok"
    val_col = "ecbss_rp" if args.mode == "rubric" else "g_hat"
    vals = out.loc[ok, val_col].astype(float)
    summary = {
        "mode": args.mode,
        "run": args.run,
        "model": resolve_model(),
        "temperature": 0.0,
        "reasoning_enabled": args.mode == "deliberative",
        "n_contrasts": int(len(out)),
        "n_ok": int(ok.sum()),
        "value_column": val_col,
        "describe": {k: float(v) for k, v in vals.describe().items()},
        "pct_positive": float((vals > 0).mean() * 100),
        "pct_on_round_values": float(
            np.mean(np.isclose(vals * (10 if val_col == "g_hat" else 0.02) % 1, 0)) * 100),
        "n_distinct_values": int(vals.round(2).nunique()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "usage": {k: (after[k] - before[k]) for k in after},
    }
    if val_col == "g_hat":
        summary["interval_width_median"] = float((out.loc[ok, "g_high80"] - out.loc[ok, "g_low80"]).median())
        summary["p_positive_mean"] = float(out.loc[ok, "p_positive"].mean())
    lib.save_json(summary, f"09_resolution_preserved_summary_{args.mode}_{args.run}.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
