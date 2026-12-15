"""Full-text eligibility prefilter and extraction packets for the agent extraction.

Two deterministic steps on each cached full text, used by _build_extraction_batches.py:

prefilter(text)      drops a report only when its text cannot contain an eligible
                     contrast (EXTRACTION_PROTOCOL.md section 1). Three conditions,
                     each conservative, each logged:
                       affect     an emotion, mood, affect or stress term next to an
                                  induction, manipulation, condition or state-measure term
                       statistic  an inferential statistic or descriptive comparison
                                  (F, t, r, beta, d, eta squared, chi square, OR, z,
                                  p-value, M and SD) in the body
                       outcome    a bias, judgment, decision, choice, evaluation,
                                  estimate, memory, attention, trust or similar outcome term
                     A report fails only if a condition is absent from the whole body
                     (reference list excluded); the rule is validated against the
                     records coded in round 1.
build_packet(...)    the passages an agent needs instead of the whole paper: title and
                     abstract, the method passages (participants, design, manipulation or
                     state measure, outcome measures, procedure), and every passage of the
                     body that carries a statistic, each labelled with where it was found
                     (page for PDFs, section heading for XML, passage number otherwise),
                     in document order and within a character budget.

Token counts are estimated as characters / 3.5 (scientific text with many numbers).
"""

from __future__ import annotations

import re
import textwrap

CHARS_PER_TOKEN = 3.5

_EMO = (r"emotion\w*|affect(?:ive)?|mood\w*|feeling\w*|anger|angry|fear\w*|anxi\w+|sad\w*|happ\w+|joy\w*|"
        r"disgust\w*|guilt\w*|shame\w*|embarrass\w*|pride|proud|gratitude|grateful|awe|nostalgi\w*|"
        r"envy|jealous\w*|contempt|stress\w*|frustrat\w+|loneli\w+|lonely|bored\w*|boredom|hope\w*|"
        r"relief|excite\w+|calm\w*|arous\w+|valence|distress\w*|worr\w+|regret\w*|threat\w*|panic|"
        r"craving|outrage|elat\w+|amuse\w+|depress\w+|dysphori\w+|tension|upset|irritat\w+|ostraci\w+|"
        r"exclu\w+|rejection|cortisol")
_STATE = (r"induc\w+|manipulat\w+|condition\w*|prime\w*|priming|film|video|clip\w*|recall\w*|imagin\w+|"
          r"imagery|stressor|tsst|trier|cold[- ]pressor|cyberball|feedback|music|scenario|vignette|"
          r"panas|stai|state[- ](?:anxiety|anger|affect|mood)|current(?:ly)?|momentary|daily|diary|"
          r"ecological|perceived stress|pss|poms|self-assessment manikin|\bsam\b|rating\w*|scale\w*|"
          r"questionnaire|inventory|measured|reported|level\w*|group\w*|experiment\w*|random\w*|"
          r"neutral|control|baseline|exposure|exposed|elicit\w+|evok\w+")
AFFECT_STATE_RE = re.compile(rf"\b(?:{_EMO})\b[^.\n]{{0,120}}\b(?:{_STATE})|\b(?:{_STATE})\b[^.\n]{{0,120}}\b(?:{_EMO})",
                             re.I)

_NUM = r"[-+−]?\d*\.?\d+"
STAT_RE = re.compile(
    rf"\bF\s*\(\s*\d+\s*[,;]\s*\d+(?:\.\d+)?\s*\)\s*[=<>]|\bt\s*\(\s*\d+(?:\.\d+)?\s*\)\s*[=<>]"
    rf"|(?:η|eta|ηp)\s*[_ ]?p?\s*(?:2|²|\^2|\s*squared|-squared)\s*[=<>]|\b[dg]\s*[=<>]\s*{_NUM}"
    rf"|\br\s*(?:\(\s*\d+\s*\))?\s*[=<>]\s*{_NUM}|\b(?:OR|odds\s+ratio)\s*[=<>]\s*{_NUM}"
    rf"|(?:β|beta|\bB)\s*=\s*{_NUM}|\bz\s*[=<>]\s*{_NUM}|(?:χ2|χ²|chi-?square[d]?)\s*\(|"
    rf"\bp\s*[<>=≤]\s*0?\.\d|\bM\s*=\s*{_NUM}|\bSD\s*=\s*{_NUM}|95\s*%\s*CI|\bCI\s*[=:\[]", re.I)
_COMPARE_RE = re.compile(r"condition|group|versus|\bvs\.?\b|compared|correlat\w+|regress\w+|predict\w+|"
                         r"interaction|effect of|effects of|difference|differed|associated|relationship|"
                         r"main effect|between|within", re.I)

OUTCOME_TERM_RE = re.compile(
    r"bias\w*|heuristic\w*|judg\w+|decision\w*|choice\w*|choos\w+|risk\w*|evaluat\w+|apprais\w+|estimat\w+|"
    r"memor\w+|recall\w*|recogni\w+|attention\w*|attentional|trust\w*|credib\w+|conform\w+|complian\w+|"
    r"persua\w+|discount\w+|framing|anchor\w+|overconfiden\w+|confidence|disclos\w+|suscept\w+|belief\w*|"
    r"willingness|preference\w*|intention\w*|purchas\w+|donat\w+|deceiv\w+|decept\w+|misinformation|"
    r"interpret\w+|perception\w*|prediction\w*|forecast\w*|probabilit\w+|attribut\w+|stereotyp\w+|"
    r"moral|blame|punish\w+|helping|cooperat\w+|advice|reliance|gambl\w+|optimis\w+|pessimis\w+", re.I)

_REF_HEAD = re.compile(r"^\s*(references|reference list|literature cited|bibliography|works cited)\s*:?\s*$", re.I)
_HEAD = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|background|method|methods|materials and methods|"
                   r"methodology|participants|design|procedure|materials|measures|stimuli|results|discussion|"
                   r"general discussion|conclusions?|experiment\s+\d+|study\s+\d+|data analysis|"
                   r"statistical analys[ie]s|limitations)\b[^\n]{0,60}$", re.I)
_METHOD_CUE = re.compile(
    r"participants|subjects|respondents|sample|recruited|students|aged|years old|\bN\s*=|randomly|random assign|"
    r"assigned|allocated|between-subjects|within-subjects|design|condition|induc\w+|manipulat\w+|film|clip|"
    r"recall|imagine|stressor|tsst|cold pressor|cyberball|procedure|instructed|task|questionnaire|scale|"
    r"inventory|measured|panas|stai|rated|rating|dependent variable|outcome measure|manipulation check", re.I)
_PAGE = re.compile(r"^\[page (\d+)\]$")


def _units(text: str) -> list[str]:
    """Passages: paragraph lines for structured bodies, blank-line blocks for
    hard-wrapped PDF text, groups of about three sentences for single-line bodies."""
    lines = [ln for ln in text.split("\n")]
    nonempty = [ln for ln in lines if ln.strip()]
    if not nonempty:
        return []
    lens = sorted(len(ln) for ln in nonempty)
    median = lens[len(lens) // 2]
    if len(nonempty) <= 3 and max(lens) > 3000:  # single-line body of an earlier run
        sents = re.split(r"(?<=[.!?;])\s+(?=[A-Z(\[])", " ".join(nonempty))
        units, buf = [], ""
        for s in sents:
            if len(buf) + len(s) > 700 and buf:
                units.append(buf)
                buf = s
            else:
                buf = f"{buf} {s}".strip()
        if buf:
            units.append(buf)
        return units
    if len(nonempty) > 20 and median < 120:  # hard-wrapped PDF text: rebuild blocks
        units = []
        for block in re.split(r"\n\s*\n", text):
            b = block.strip()
            if not b:
                continue
            first = b.split("\n", 1)[0].strip()
            if _PAGE.match(first):
                units.append(first)
                b = b.split("\n", 1)[1] if "\n" in b else ""
            b = " ".join(b.split())
            if b:
                units.append(b)
        return units
    return [ln.strip() for ln in nonempty]


def _body(units: list[str]) -> list[str]:
    """Units without the reference list (cut at the last reference heading in the
    final 45% of the text)."""
    start = int(len(units) * 0.55)
    cut = None
    for i in range(len(units) - 1, start - 1, -1):
        if _REF_HEAD.match(units[i][:40]) and len(units[i]) < 40:
            cut = i
            break
    return units[:cut] if cut is not None else units


def prefilter(text: str) -> tuple[bool, list[str], dict]:
    """(keep, reasons for dropping, signal counts)."""
    body = _body(_units(text))
    joined = "\n".join(body)
    n_affect = len(AFFECT_STATE_RE.findall(joined))
    stat_units = [u for u in body if STAT_RE.search(u)]
    n_stat = len(stat_units)
    n_compare = sum(1 for u in stat_units if _COMPARE_RE.search(u))
    n_outcome = len(OUTCOME_TERM_RE.findall(joined))
    reasons = []
    if n_affect == 0:
        reasons.append("no_affective_state_term_with_induction_or_measure")
    if n_stat == 0:
        reasons.append("no_statistic_in_body")
    elif n_compare == 0:
        reasons.append("no_comparison_with_statistic")
    if n_outcome == 0:
        reasons.append("no_bias_or_judgment_outcome_term")
    return (not reasons), reasons, {"n_affect_cues": n_affect, "n_stat_passages": n_stat,
                                    "n_compare_stat_passages": n_compare, "n_outcome_terms": n_outcome}


def _trim(unit: str, limit: int = 1800) -> str:
    """A long passage keeps its statistic sentences, each with the sentence before it."""
    if len(unit) <= limit:
        return unit
    sents = re.split(r"(?<=[.!?;])\s+(?=[A-Z(\[])", unit)
    keep: list[int] = []
    for i, s in enumerate(sents):
        if STAT_RE.search(s):
            keep += [i - 1, i] if i > 0 else [i]
    keep = sorted(set(k for k in keep if k >= 0))
    if not keep:
        return unit[:limit] + " [...]"
    out, last = [], -2
    for k in keep:
        if k != last + 1:
            out.append("[...]")
        out.append(sents[k])
        last = k
    return " ".join(out)[: limit * 2]


def build_packet(text: str, header: str, abstract: str, method_budget: int = 9000,
                 results_budget: int = 24000) -> str:
    """Title/abstract, method passages and every statistic passage, each labelled."""
    units = _body(_units(text))
    labelled: list[tuple[int, str, str]] = []  # (index, label, text)
    page, section = None, ""
    for i, u in enumerate(units):
        m = _PAGE.match(u)
        if m:
            page = int(m.group(1))
            continue
        h = _HEAD.match(u) if len(u) < 90 else None
        if h:
            section = u.strip()[:60]
            continue
        label = f"p. {page}" if page is not None else (section or f"passage {i + 1}")
        labelled.append((i, label, u))

    # Method passages: in a method section, or rich in method cues outside statistic passages.
    meth = []
    for i, label, u in labelled:
        cues = len(_METHOD_CUE.findall(u))
        if cues >= 2 and not STAT_RE.search(u[:300]):
            meth.append((i, label, u, cues + (2 if AFFECT_STATE_RE.search(u) else 0)))
    meth.sort(key=lambda x: -x[3])
    chosen_m, used = [], 0
    for i, label, u, _s in meth:
        t = u if len(u) <= 1500 else u[:1500] + " [...]"
        if used + len(t) > method_budget:
            continue
        chosen_m.append((i, label, t))
        used += len(t)
    chosen_m.sort()

    # Statistic passages: all of them in document order, trimmed; if over budget, keep the
    # ones that name an affective state or an outcome first.
    stats = [(i, label, _trim(u)) for i, label, u in labelled if STAT_RE.search(u)]
    total = sum(len(t) for _, _, t in stats)
    if total > results_budget:
        pri = sorted(stats, key=lambda x: -(2 * bool(AFFECT_STATE_RE.search(x[2]))
                                              + bool(OUTCOME_TERM_RE.search(x[2]))))
        keep, used = [], 0
        for item in pri:
            if used + len(item[2]) > results_budget:
                continue
            keep.append(item)
            used += len(item[2])
        stats = sorted(keep)
        omitted = total - used
    else:
        omitted = 0

    w = lambda s: textwrap.fill(" ".join(s.split()), 150, break_long_words=True)  # noqa: E731
    out = [header, "", "ABSTRACT", w(abstract or "(no abstract)"), "",
           "METHOD PASSAGES (verbatim from the full text; [label] = where in the report)"]
    out += [w(f"[{label}] {t}") for _, label, t in chosen_m] or ["(none found)"]
    out += ["", "RESULT PASSAGES WITH STATISTICS (verbatim from the full text, document order)"]
    out += [w(f"[{label}] {t}") for _, label, t in stats] or ["(none found)"]
    if omitted:
        out.append(f"[{omitted} characters of further statistic passages omitted for length]")
    return "\n".join(out) + "\n"


def tokens(s: str) -> int:
    return int(round(len(s) / CHARS_PER_TOKEN))
