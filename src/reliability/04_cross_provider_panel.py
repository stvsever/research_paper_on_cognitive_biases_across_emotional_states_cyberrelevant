"""Stage 20 - cross-provider panel (development phase, exploratory).

Plan: src/review_stages/20_cross_provider_panel/README.md (specified before the run).

    python3 src/reliability/04_cross_provider_panel.py instrument   # Part A: rescoring subsample
    python3 src/reliability/04_cross_provider_panel.py forecast     # Part B: per-contrast forecasts
    python3 src/reliability/04_cross_provider_panel.py analyse      # agreement and validity metrics

Every paid call goes through one usage ledger; the run stops issuing requests once the
budget in config/model_panel.yaml is reached.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/reliability"))

import _lib as rl  # noqa: E402  (loads .env)
from cbias.scoring.openrouter_client import LEDGER, OpenRouterClient  # noqa: E402

STAGE = ROOT / "src/review_stages/20_cross_provider_panel"
OUT = STAGE / "outputs"
CFG = yaml.safe_load((ROOT / "config/model_panel.yaml").read_text())
ANALYSIS = ROOT / "src/review_stages/analysis_outputs"
MA_OUT = ROOT / "src/review_stages/18_meta_analytic_calibration/outputs"
RUNS = ROOT / "src/review_stages/19_reliability_test_retest/outputs"
DIMS = rl.DIMS


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def client_for(m: dict, timeout: int = 90) -> OpenRouterClient:
    provider = {"only": [m["provider"]], "allow_fallbacks": False, "data_collection": "deny",
                "max_price": {"prompt": round(m["prompt_usd_m"] + 0.001, 6),
                              "completion": round(m["completion_usd_m"] + 0.001, 6)}}
    if m.get("quantizations"):
        provider["quantizations"] = list(m["quantizations"])
    return OpenRouterClient(
        api_key=rl.os.environ.get("OPENROUTER_API_KEY", ""), model=m["model"], timeout_seconds=timeout,
        provider=provider, reasoning=dict(m.get("reasoning") or {"enabled": False}),
        max_tokens=m.get("max_tokens"), send_temperature=bool(m.get("temperature", True)))


def _spent_earlier() -> float:
    """Spend recorded by earlier invocations of this stage (one ledger per process)."""
    total = 0.0
    for f in list(OUT.glob("*/run_metadata.json")) + list(OUT.glob("*/forecast_metadata.json")):
        total += float(json.loads(f.read_text()).get("cost_usd", 0.0))
    return total


SPENT_EARLIER = _spent_earlier() if OUT.exists() else 0.0


PROCESS_CAP: float | None = None  # optional hard cap for one process (parallel runs)


def over_budget() -> bool:
    spent = LEDGER.snapshot()["cost_usd"]
    if PROCESS_CAP is not None and spent >= PROCESS_CAP:
        return True
    return SPENT_EARLIER + spent >= float(CFG["budget_usd"])


def subsample() -> list[str]:
    lab = pd.read_csv(ANALYSIS / "emotion_cluster_labels.csv")
    rng = np.random.default_rng(int(CFG["subsample"]["seed"]))
    k = int(CFG["subsample"]["per_cluster"])
    picks: list[str] = []
    for c in sorted(lab["emotion_cluster"].unique()):
        pool = sorted(lab.loc[lab["emotion_cluster"] == c, "emotion"])
        picks += [str(x) for x in rng.choice(pool, size=min(k, len(pool)), replace=False)]
    return sorted(picks, key=str.lower)


def _par(tasks, worker, label, workers=16):
    out = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % 50 == 0 or i == len(tasks):
                print(f"    {label}: {i}/{len(tasks)} | {time.time()-t0:.0f}s | USD {LEDGER.snapshot()['cost_usd']:.4f}",
                      flush=True)
    return out


# ── Part A: instrument rescoring ─────────────────────────────────────────────

def instrument() -> None:
    emotions = subsample()
    fams = list(rl.BIAS_FAMILY_DESCRIPTIONS.keys())
    (OUT / "subsample_emotions.json").write_text(json.dumps(emotions, indent=2))
    print(f"subsample: {len(emotions)} emotions x {len(fams)} families")
    for m in CFG["panel"]:
        d = OUT / m["key"]
        if (d / "ecbss.csv").exists():
            print(f"[{m['key']}] already scored, skipped")
            continue
        if over_budget():
            print("budget reached, stopping")
            break
        d.mkdir(parents=True, exist_ok=True)
        cl = client_for(m)
        before = LEDGER.snapshot()
        print(f"[{m['key']}] {m['model']} via {m['provider']}")

        def emo_worker(e):
            for a in range(4):
                if over_budget():
                    return {"emotion": e, "status": "budget"}
                try:
                    p = cl.chat_json(rl.emotion_system_prompt(single_point=True), rl.emotion_user_prompt(e), temperature=0.0)
                    blob = p.get("scores", {}) or {}
                    row = {"emotion": e, "status": "ok"}
                    for dd in DIMS:
                        cell = blob.get(dd) or blob.get(dd.lower()) or {}
                        right = int(np.clip(int(cell.get("right_pole_score_0_1000", cell.get("score_0_1000"))), 0, 1000))
                        row[dd] = 2 * right - 1000
                    return row
                except Exception as exc:  # noqa: BLE001
                    if a == 3:
                        return {"emotion": e, "status": f"error: {exc}"[:200]}
                    time.sleep(1.5 * 2 ** a)
            return {"emotion": e, "status": "error"}

        def ecbss_worker(item):
            e, fk = item
            prompt = rl.ECBSS_USER_TEMPLATE.format(emotion=e, family_name=fk.replace("_", " ").title(),
                                                   family_description=rl.BIAS_FAMILY_DESCRIPTIONS[fk][:600])
            for a in range(4):
                if over_budget():
                    return {"emotion": e, "family_key": fk, "status": "budget"}
                try:
                    res = cl.chat_json(rl.ECBSS_SYSTEM_PROMPT_SINGLE_POINT, prompt, temperature=0.0)
                    return {"emotion": e, "family_key": fk, "ecbss": int(np.clip(int(res["ecbss"]), -1000, 1000)),
                            "confidence": res.get("confidence"), "status": "ok"}
                except Exception as exc:  # noqa: BLE001
                    if a == 3:
                        return {"emotion": e, "family_key": fk, "status": f"error: {exc}"[:200]}
                    time.sleep(1.5 * 2 ** a)
            return {"emotion": e, "family_key": fk, "status": "error"}

        emo = pd.DataFrame(_par(emotions, emo_worker, f"{m['key']} V-A-C-U-S"))
        emo.sort_values("emotion").to_csv(d / "vacus.csv", index=False)
        raw = pd.DataFrame(_par([(e, f) for e in emotions for f in fams], ecbss_worker, f"{m['key']} ECBSS"))
        raw.to_csv(d / "ecbss_raw.csv", index=False)
        mat = raw[raw["status"] == "ok"].pivot_table(index="emotion", columns="family_key", values="ecbss",
                                                      aggfunc="first").reindex(index=emotions, columns=fams)
        mat.to_csv(d / "ecbss.csv")
        after = LEDGER.snapshot()
        meta = {"key": m["key"], "model": m["model"], "provider": m["provider"],
                "n_vacus_ok": int((emo["status"] == "ok").sum()), "n_ecbss_ok": int(mat.notna().sum().sum()),
                "cost_usd": round(after["cost_usd"] - before["cost_usd"], 6),
                "tokens": {k: after[k] - before[k] for k in after if isinstance(after[k], int)},
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (d / "run_metadata.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta))


# ── Part B: per-contrast forecasts ───────────────────────────────────────────

def forecast(only: list[str] | None = None) -> None:
    f09 = _load_module(ROOT / "src/meta_analysis/09_elicit_resolution_preserved.py", "f09")
    df = pd.read_csv(MA_OUT / "06_extractions_validated.csv")
    short = f09.get_family_short_labels()
    for m in CFG["panel"]:
        if m["key"] == "v4flash":  # the primary model's forecasts already exist (three administrations)
            continue
        if only and m["key"] not in only:
            continue
        path = OUT / m["key"] / "forecast_deliberative.csv"
        if path.exists():
            print(f"[{m['key']}] forecasts exist, skipped")
            continue
        if over_budget():
            print("budget reached, stopping")
            break
        path.parent.mkdir(parents=True, exist_ok=True)
        # Deliberative regime: reasoning on (low effort where a model offers levels only).
        mm = dict(m)
        mm["reasoning"] = {"effort": "low"} if "effort" in (m.get("reasoning") or {}) else {"enabled": True}
        mm["max_tokens"] = max(int(m.get("max_tokens") or 0), 6000)
        cl = client_for(mm, timeout=150)
        before = LEDGER.snapshot()
        print(f"[{m['key']}] forecasts, {m['model']}")

        def worker(item):
            i, r = item
            system, prompt = f09.build_prompt(r, short, "deliberative")
            base = {"row_index": i, "record_id": r["record_id"], "study_key": r["study_key"],
                    "emotion_block": r["emotion_block"], "bias_family": r["bias_family"]}
            last = "unknown"
            for a in range(4):
                if over_budget():
                    return {**base, "status": "budget"}
                try:
                    out = f09.parse_forecast(cl.chat_json(system, prompt, temperature=0.0))
                    return {**base, **out, "status": "ok"}
                except Exception as exc:  # noqa: BLE001
                    last = f"{type(exc).__name__}: {exc}"[:160]
                    time.sleep(1.5 * 2 ** a)
            return {**base, "status": f"error: {last}"}

        out = pd.DataFrame(_par(list(df.iterrows()), worker, f"{m['key']} forecast")).sort_values("row_index")
        out.to_csv(path, index=False)
        after = LEDGER.snapshot()
        meta = {"key": m["key"], "n_ok": int((out["status"] == "ok").sum()), "n": int(len(out)),
                "cost_usd": round(after["cost_usd"] - before["cost_usd"], 6)}
        (path.parent / "forecast_metadata.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta))


# ── Analysis ─────────────────────────────────────────────────────────────────

def icc_2(x: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k) for an n x k matrix without missing values (Shrout and Fleiss, 1979)."""
    n, k = x.shape
    gm = x.mean()
    ssr = k * ((x.mean(1) - gm) ** 2).sum()
    ssc = n * ((x.mean(0) - gm) ** 2).sum()
    sse = ((x - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icck = (msr - mse) / (msr + (msc - mse) / n)
    return float(icc1), float(icck)


def kripp_interval(x: np.ndarray) -> float:
    """Krippendorff's alpha, interval metric, units in rows, coders in columns (no missing values)."""
    vals = x.ravel()
    n_pairable = vals.size
    d_o = np.mean([np.mean((row[:, None] - row[None, :]) ** 2) * row.size / (row.size - 1) for row in x])
    d_e = np.mean((vals[:, None] - vals[None, :]) ** 2) * n_pairable / (n_pairable - 1)
    return float(1 - d_o / d_e)


def std_coefs(ecb: pd.DataFrame, vac: pd.DataFrame) -> dict[str, float]:
    """Standardised coefficients of ECBSS on V-A-C-U-S with family fixed effects (subsample OLS)."""
    long = ecb.stack().rename("y").reset_index()
    long.columns = ["emotion", "family", "y"]
    long = long.merge(vac[["emotion"] + DIMS], on="emotion")
    z = lambda s: (s - s.mean()) / s.std(ddof=0)  # noqa: E731
    long["y"] = z(long["y"])
    for dd in DIMS:
        long[dd] = z(long[dd])
    fam = pd.get_dummies(long["family"], drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(long)), long[DIMS].values, fam.values])
    beta, *_ = np.linalg.lstsq(X, long["y"].values, rcond=None)
    return {dd: float(b) for dd, b in zip(DIMS, beta[1:6])}


def analyse() -> None:
    emotions = json.loads((OUT / "subsample_emotions.json").read_text())
    fams = list(rl.BIAS_FAMILY_DESCRIPTIONS.keys())
    ref = pd.read_csv(RUNS / "run1/ecbss_direct.csv", index_col="emotion").reindex(index=emotions, columns=fams)
    rerun = pd.read_csv(RUNS / "run2/ecbss_direct.csv", index_col="emotion").reindex(index=emotions, columns=fams)
    pw = pd.read_csv(RUNS / "v2r1/ecbss_direct.csv", index_col="emotion").reindex(index=emotions, columns=fams)
    pw_vac = pd.read_csv(RUNS / "v2r1/emotion_vacus.csv")
    raters = {}
    vacs = {}
    meta = {}
    for m in CFG["panel"]:
        d = OUT / m["key"]
        if (d / "ecbss.csv").exists():
            raters[m["key"]] = pd.read_csv(d / "ecbss.csv", index_col="emotion").reindex(index=emotions, columns=fams)
            vacs[m["key"]] = pd.read_csv(d / "vacus.csv")
            meta[m["key"]] = json.loads((d / "run_metadata.json").read_text())
    keys = list(raters)  # stated-integer raters, primary model ("v4flash") first
    stack = np.column_stack([raters[k].values.ravel() for k in keys])
    pw_flat = pw.values.ravel()
    v1_flat = ref.values.ravel()
    ok = np.isfinite(stack).all(1) & np.isfinite(pw_flat) & np.isfinite(v1_flat)
    X = stack[ok]
    PW = pw_flat[ok]
    V1 = v1_flat[ok]
    res: dict = {"n_cells": int(ok.sum()), "n_emotions": len(emotions), "raters": keys}
    res["icc21_all"], res["icc2k_all"] = icc_2(X)
    res["kripp_alpha_interval_all"] = kripp_interval(X)
    panel_only = X[:, 1:]  # the five other models, without the primary model
    res["icc21_panel"], res["icc2k_panel"] = icc_2(panel_only)
    retest = np.column_stack([ref.values.ravel(), rerun.values.ravel()])
    rok = np.isfinite(retest).all(1)
    res["retest_reference"] = {"pearson_r": float(stats.pearsonr(*retest[rok].T)[0]),
                               "icc21": icc_2(retest[rok])[0]}
    per = {}
    panel_mean = panel_only.mean(1)  # mean of the five other models
    for j, k in enumerate(keys):
        x = X[:, j]
        per[k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                  "pct_amplifying": float((x > 0).mean() * 100),
                  "r_with_reference": float(stats.pearsonr(x, X[:, 0])[0]),
                  "sign_agreement_with_reference": float((np.sign(x) == np.sign(X[:, 0])).mean() * 100),
                  "r_with_panel_mean": float(stats.pearsonr(x, panel_mean)[0]),
                  "r_with_primary_v2_probability_weighted": float(stats.pearsonr(x, PW)[0]),
                  "r_with_primary_v1": float(stats.pearsonr(x, V1)[0]),
                  "n_distinct_values": int(len(np.unique(x))),
                  "pct_multiple_of_50": float(np.mean(x % 50 == 0) * 100)}
    per["v4flash_v2_probability_weighted"] = {
        "mean": float(PW.mean()), "sd": float(PW.std(ddof=1)), "pct_amplifying": float((PW > 0).mean() * 100),
        "r_with_panel_mean": float(stats.pearsonr(PW, panel_mean)[0]), "r_with_primary_v1": float(stats.pearsonr(PW, V1)[0]),
        "n_distinct_values": int(len(np.unique(PW))), "pct_multiple_of_50": float(np.mean(PW % 50 == 0) * 100)}
    res["icc21_panel_plus_pw"], res["icc2k_panel_plus_pw"] = icc_2(np.column_stack([X, PW]))
    res["per_rater"] = per
    res["pairwise_r"] = pd.DataFrame(np.corrcoef(X.T), index=keys, columns=keys).round(3).to_dict()
    # family marginals: does every rater order the families the same way?
    fam_means = pd.DataFrame({k: raters[k].mean(0) for k in keys})
    res["family_marginal_rank_agreement"] = {
        k: float(stats.spearmanr(fam_means[k], fam_means[keys[0]])[0]) for k in keys}
    # conclusion level: standardised component coefficients per rater
    coefs = {k: std_coefs(raters[k], vacs[k]) for k in keys}
    coefs["v4flash_v2_probability_weighted"] = std_coefs(pw, pw_vac)
    res["std_coefficients"] = coefs
    cdf = pd.DataFrame(coefs)
    res["coefficient_sign_agreement_with_reference"] = {
        k: int((np.sign(cdf[k]) == np.sign(cdf[keys[0]])).sum()) for k in keys}
    res["coefficient_rank_rho_with_reference"] = {
        k: float(stats.spearmanr(cdf[k], cdf[keys[0]])[0]) for k in keys}
    # V-A-C-U-S agreement per component
    vac_icc = {}
    for dd in DIMS:
        cols = []
        for k in keys:
            v = vacs[k].set_index("emotion").reindex(emotions)[dd].astype(float).values  # stated raters only
            cols.append(v)
        M = np.column_stack(cols)
        M = M[np.isfinite(M).all(1)]
        vac_icc[dd] = icc_2(M)[0]
    res["vacus_icc21"] = vac_icc
    res["cost_usd_instrument"] = round(sum(v.get("cost_usd", 0) for v in meta.values()), 6)

    # Part B: forecast validity per model and for the pre-specified ensemble
    crit = pd.read_csv(MA_OUT / "10_criterion_effect.csv")
    keycols = ["study_key", "family_key", "emotion_block"]
    fc = {"v4flash_composite": crit.set_index(keycols)["g_delib_mean"]}
    fmeta = {}
    for m in CFG["panel"]:
        p = OUT / m["key"] / "forecast_deliberative.csv"
        if not p.exists():
            continue
        f = pd.read_csv(p)
        fmeta[m["key"]] = {"n_ok": int((f["status"] == "ok").sum()), "n": int(len(f))}
        f = f[f["status"] == "ok"].rename(columns={"bias_family": "family_key"})
        fc[m["key"]] = f.groupby(keycols)["g_hat"].mean()
    if len(fc) > 1:
        F = pd.DataFrame(fc).reindex(crit.set_index(keycols).index)
        y = crit.set_index(keycols)["g_obs"]
        eligible = [k for k in F.columns if k == "v4flash_composite"
                    or fmeta[k]["n_ok"] >= 0.9 * fmeta[k]["n"]]
        F["ensemble"] = F[eligible].mean(1, skipna=False)
        val = {}
        rng = np.random.default_rng(20261212)
        for c in F.columns:
            d = pd.concat([F[c], y], axis=1).dropna()
            x, yy = d.iloc[:, 0].values, d.iloc[:, 1].values
            boots = [stats.pearsonr(*(lambda i: (x[i], yy[i]))(rng.integers(0, len(x), len(x))))[0]
                     for _ in range(2000)]
            slope = float(np.polyfit(x, yy, 1)[0]) if x.std() > 0 else np.nan
            val[c] = {"n": int(len(d)), "pearson_r": float(stats.pearsonr(x, yy)[0]),
                      "r_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                      "spearman_rho": float(stats.spearmanr(x, yy)[0]), "mae": float(np.abs(x - yy).mean()),
                      "slope_obs_on_pred": slope}
        res["forecast_validity"] = val
        res["forecast_ensemble_members"] = eligible
        res["forecast_call_status"] = fmeta
        res["forecast_intercorrelation"] = F.drop(columns="ensemble").corr().round(3).to_dict()
        F.reset_index().to_csv(OUT / "forecast_effect_level.csv", index=False)
    res["cost_usd_total_stage"] = round(LEDGER.snapshot()["cost_usd"], 6)
    (OUT / "panel_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ["n_cells", "icc21_all", "icc2k_all", "kripp_alpha_interval_all",
                                          "retest_reference"]}, indent=2))
    if "forecast_validity" in res:
        print(json.dumps(res["forecast_validity"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["instrument", "forecast", "analyse"])
    ap.add_argument("--only", default="", help="comma-separated panel keys (forecast)")
    ap.add_argument("--max-usd", type=float, default=None, help="hard cap for this process")
    a = ap.parse_args()
    PROCESS_CAP = a.max_usd
    if a.part == "forecast":
        forecast([k for k in a.only.split(",") if k] or None)
    else:
        {"instrument": instrument, "analyse": analyse}[a.part]()
