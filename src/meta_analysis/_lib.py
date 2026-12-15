"""Shared infrastructure for the meta-analytic calibration benchmark (Stage 18).

Provides canonical paths, lexicon access, record normalisation, and the
effect-size conversion algebra used to place every extracted estimate on a
common Cohen's d metric.
"""

from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

PKG = ROOT / "src/meta_analysis"
LEX_DIR = PKG / "lexicons"
DATA_DIR = PKG / "data"
STAGE = ROOT / "src/review_stages/18_meta_analytic_calibration"
OUT = STAGE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Every outgoing request carries this generic client name and nothing else: no
# contact address, no mailto or email parameter, no personal identifier.
USER_AGENT = "cbias-meta-analysis/3.0"
DIMS = ["V", "A", "C", "U", "S"]


# ── Lexicons ──────────────────────────────────────────────────────────────────

def load_bias_lexicon() -> dict[str, dict]:
    return json.loads((LEX_DIR / "bias_constructs.json").read_text())


def load_emotion_lexicon_blocks() -> dict[str, dict]:
    return json.loads((LEX_DIR / "emotion_constructs.json").read_text())["blocks"]


# ── Text normalisation ────────────────────────────────────────────────────────

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^a-z0-9 ]+")


def norm_text(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("-", " ").replace("’", "'")
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip()


def norm_title_key(title: str | None) -> str:
    t = norm_text(title)
    return "".join(t.split())[:140]


def invert_abstract(inv: dict | None) -> str:
    """Reconstruct plain abstract text from an OpenAlex inverted index."""
    if not inv:
        return ""
    try:
        pos: list[tuple[int, str]] = []
        for word, idxs in inv.items():
            for i in idxs:
                pos.append((int(i), word))
        pos.sort()
        return " ".join(w for _, w in pos)
    except Exception:  # noqa: BLE001 - malformed index is non-fatal
        return ""


# ── Effect-size algebra: everything becomes Cohen's d ─────────────────────────

def hedges_J(df: float) -> float:
    """Small-sample bias correction factor (Hedges, 1981)."""
    if df is None or df <= 1:
        return 1.0
    return 1.0 - 3.0 / (4.0 * df - 1.0)


def var_d_independent(d: float, n1: float, n2: float) -> float:
    n1 = max(float(n1), 2.0)
    n2 = max(float(n2), 2.0)
    return (n1 + n2) / (n1 * n2) + d * d / (2.0 * (n1 + n2))


def var_d_paired(d: float, n: float, r_ww: float = 0.5) -> float:
    """Variance of a within-subject d expressed on the between-subject metric."""
    n = max(float(n), 2.0)
    return (1.0 / n + d * d / (2.0 * n)) * 2.0 * (1.0 - r_ww)


def r_to_d(r: float) -> float:
    r = float(np.clip(r, -0.999, 0.999))
    return 2.0 * r / math.sqrt(1.0 - r * r)


def d_to_r(d: float) -> float:
    return float(d / math.sqrt(d * d + 4.0))


def eta2_to_r(eta2: float) -> float:
    return math.sqrt(max(float(eta2), 0.0))


def f_to_d(f: float, df2: float) -> float:
    """F(1, df2) from a two-group contrast → d."""
    return 2.0 * math.sqrt(max(float(f), 0.0) / max(float(df2), 1.0))


def t_to_d_independent(t: float, n1: float, n2: float) -> float:
    return float(t) * math.sqrt(1.0 / max(n1, 1.0) + 1.0 / max(n2, 1.0))


def t_to_d_paired(t: float, n: float, r_ww: float = 0.5) -> float:
    """Paired t → between-subject-comparable d (Dunlap et al., 1996)."""
    return float(t) * math.sqrt(2.0 * (1.0 - r_ww) / max(float(n), 1.0))


def or_to_d(odds_ratio: float) -> float:
    """Chinn (2000) logit-to-d transformation."""
    return math.log(max(float(odds_ratio), 1e-6)) * math.sqrt(3.0) / math.pi


def beta_to_d(beta: float) -> float:
    """Standardised regression slope approximated as r, then to d (flagged approximate)."""
    return r_to_d(float(np.clip(beta, -0.95, 0.95)))


def smd_from_means(m1: float, m2: float, sd1: float, sd2: float, n1: float, n2: float) -> float:
    sp2 = ((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / max(n1 + n2 - 2, 1)
    return (m1 - m2) / math.sqrt(max(sp2, 1e-12))


# ── Random-effects meta-analysis ──────────────────────────────────────────────

def dersimonian_laird(y: np.ndarray, v: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, float)
    v = np.asarray(v, float)
    k = len(y)
    if k == 0:
        return {"k": 0}
    w = 1.0 / np.maximum(v, 1e-12)
    mu_fe = float((w * y).sum() / w.sum())
    Q = float((w * (y - mu_fe) ** 2).sum())
    dfree = k - 1
    C = float(w.sum() - (w**2).sum() / w.sum()) if w.sum() > 0 else 0.0
    tau2 = max(0.0, (Q - dfree) / C) if C > 0 else 0.0
    return {"k": k, "Q": Q, "df": dfree, "tau2": tau2, "C": C, "mu_fe": mu_fe}


def reml_tau2(y: np.ndarray, v: np.ndarray, max_iter: int = 200, tol: float = 1e-8) -> float:
    """Iterative REML estimate of the between-study variance."""
    y = np.asarray(y, float)
    v = np.asarray(v, float)
    k = len(y)
    if k < 2:
        return 0.0
    tau2 = max(dersimonian_laird(y, v).get("tau2", 0.0), 0.0)
    for _ in range(max_iter):
        w = 1.0 / np.maximum(v + tau2, 1e-12)
        sw = w.sum()
        mu = (w * y).sum() / sw
        num = ((w**2) * ((y - mu) ** 2 - v)).sum() + ((w**2).sum() / sw)
        den = (w**2).sum()
        new = max(0.0, num / max(den, 1e-12))
        if abs(new - tau2) < tol:
            tau2 = new
            break
        tau2 = new
    return float(tau2)


def random_effects(y: Iterable[float], v: Iterable[float], method: str = "REML") -> dict[str, Any]:
    """Random-effects pooling with heterogeneity statistics and a Knapp-Hartung CI."""
    y = np.asarray(list(y), float)
    v = np.asarray(list(v), float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    if k == 0:
        return {"k": 0, "estimate": np.nan}
    dl = dersimonian_laird(y, v)
    tau2 = reml_tau2(y, v) if method.upper() == "REML" else dl["tau2"]
    w = 1.0 / (v + tau2)
    sw = w.sum()
    mu = float((w * y).sum() / sw)
    se = float(math.sqrt(1.0 / sw))
    Q, dfree = dl["Q"], dl["df"]
    I2 = float(max(0.0, (Q - dfree) / Q) * 100.0) if Q > 0 and dfree > 0 else 0.0
    H2 = float(Q / dfree) if dfree > 0 else 1.0
    # Knapp-Hartung small-sample adjustment
    if k > 1:
        s2 = float((w * (y - mu) ** 2).sum() / (k - 1))
        se_kh = float(math.sqrt(max(s2, 1e-12) / sw))
    else:
        se_kh = se
    from scipy import stats

    crit = float(stats.t.ppf(0.975, max(k - 1, 1))) if k > 1 else 1.96
    z = mu / se if se > 0 else 0.0
    p = float(2 * (1 - stats.norm.cdf(abs(z)))) if se > 0 else np.nan
    return {
        "k": int(k),
        "estimate": mu,
        "se": se,
        "se_kh": se_kh,
        "ci_low": mu - 1.96 * se,
        "ci_high": mu + 1.96 * se,
        "ci_low_kh": mu - crit * se_kh,
        "ci_high_kh": mu + crit * se_kh,
        "z": z,
        "p": p,
        "tau2": float(tau2),
        "tau": float(math.sqrt(tau2)),
        "Q": float(Q),
        "df": int(dfree),
        "I2": I2,
        "H2": H2,
        "pi_low": mu - 1.96 * math.sqrt(tau2 + se**2),
        "pi_high": mu + 1.96 * math.sqrt(tau2 + se**2),
    }


def eggers_test(y: Iterable[float], v: Iterable[float]) -> dict[str, float]:
    """Egger's regression test for funnel-plot asymmetry (Sterne & Egger precision form)."""
    import statsmodels.api as sm

    y = np.asarray(list(y), float)
    v = np.asarray(list(v), float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    if len(y) < 4:
        return {"k": int(len(y)), "intercept": np.nan, "p": np.nan}
    se = np.sqrt(v)
    prec = 1.0 / se
    snd = y / se
    X = sm.add_constant(prec)
    fit = sm.OLS(snd, X).fit()
    return {
        "k": int(len(y)),
        "intercept": float(fit.params[0]),
        "se": float(fit.bse[0]),
        "t": float(fit.tvalues[0]),
        "p": float(fit.pvalues[0]),
        "slope": float(fit.params[1]),
    }


def trim_and_fill(y: Iterable[float], v: Iterable[float], side: str = "auto") -> dict[str, Any]:
    """Duval & Tweedie L0 trim-and-fill adjusted random-effects estimate."""
    y = np.asarray(list(y), float)
    v = np.asarray(list(v), float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    if k < 4:
        return {"k0": 0, "adjusted": float(random_effects(y, v)["estimate"]) if k else np.nan}
    base = random_effects(y, v)["estimate"]
    if side == "auto":
        side = "right" if np.mean(y) > base else "left"
    sgn = 1.0 if side == "right" else -1.0
    yy, vv = y.copy(), v.copy()
    k0 = 0
    for _ in range(k):
        mu = random_effects(yy, vv)["estimate"]
        dev = sgn * (yy - mu)
        order = np.argsort(np.abs(yy - mu))
        ranks = np.empty(len(yy))
        ranks[order] = np.arange(1, len(yy) + 1)
        Tn = float(np.sum(ranks[dev > 0]))
        n = len(yy)
        expected = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        new_k0 = int(max(0, round((4 * Tn - n * (n + 1)) / (2 * n - 1)))) if n > 1 else 0
        if new_k0 <= k0 or new_k0 >= n:
            break
        k0 = new_k0
        keep = np.argsort(sgn * (y - mu))[: k - k0]
        yy, vv = y[keep], v[keep]
        _ = expected, sd
    if k0 <= 0:
        return {"k0": 0, "adjusted": float(base), "side": side}
    mu = random_effects(yy, vv)["estimate"]
    imputed_idx = np.argsort(sgn * (y - mu))[-k0:]
    imputed_y = 2 * mu - y[imputed_idx]
    filled_y = np.concatenate([y, imputed_y])
    filled_v = np.concatenate([v, v[imputed_idx]])
    return {
        "k0": int(k0),
        "side": side,
        "adjusted": float(random_effects(filled_y, filled_v)["estimate"]),
        "unadjusted": float(base),
    }


def icc_two_way(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """ICC(2,1) absolute agreement and ICC(3,1) consistency for two ratings per target."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return {"icc21": np.nan, "icc31": np.nan, "n": int(n)}
    M = np.column_stack([x, y])
    k = 2
    grand = M.mean()
    ms_r = k * ((M.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    ms_c = n * ((M.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    ss_t = ((M - grand) ** 2).sum()
    ss_e = ss_t - (n - 1) * ms_r - (k - 1) * ms_c
    ms_e = ss_e / ((n - 1) * (k - 1))
    icc21 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    icc31 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)
    return {"icc21": float(icc21), "icc31": float(icc31), "n": int(n)}


def save_json(obj: Any, name: str, where: Path | None = None) -> Path:
    path = (where or OUT) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))
    return path


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if (isinstance(o, float) and not np.isfinite(o)) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Series, pd.DataFrame)):
        return json.loads(o.to_json())
    return str(o)
