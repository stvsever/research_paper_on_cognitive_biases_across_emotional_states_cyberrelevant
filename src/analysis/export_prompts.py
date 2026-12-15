"""Export every prompt and response instruction used by the study to docs/prompts/.

One Markdown file per instrument, plus docs/prompts/README.md as the index. Prompt texts are
read from the source files (string constants are parsed, not executed) or, for the affective
component instrument, built by its own function, so the documentation always matches the
code. The index also holds the model settings of every instrument (model id, developer,
provider, readout, calls per cell, temperature, reasoning), read from the settings files in
src/reliability/settings/ (full_rescore.yaml, Stage 22; leaf_rescore.yaml, Stage 23).
Rerun after any prompt or settings change: python3 src/analysis/export_prompts.py
"""
from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "prompts"
FULL_YAML = "src/reliability/settings/full_rescore.yaml"
LEAF_YAML = "src/reliability/settings/leaf_rescore.yaml"
COMPOSITE_CACHE = "src/review_stages/analysis_outputs/composite_blend_cache.json"


def consts(rel: str) -> dict[str, str]:
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                v = ast.literal_eval(node.value)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(v, str):
                out[node.targets[0].id] = v
    return out


def component_prompts() -> tuple[str, str]:
    sd = importlib.import_module("cbias.scoring.semantic_dimensions")
    es = importlib.import_module("cbias.scoring.emotion_semantic_scoring")
    return sd.build_dimension_system_prompt(), es._build_user_prompt("<emotion term>")  # noqa: SLF001


INSTRUMENTS = [
    # key, title, purpose, paper section, source file, system constant, user constant
    ("01_affective_components", "Affective component ratings (V-A-C-U-S)",
     "Rates one emotion term on valence, arousal, control/coping, uncertainty and social orientation.",
     "Methods 2.2", "src/cbias/scoring/semantic_dimensions.py; src/cbias/scoring/emotion_semantic_scoring.py",
     None, None),
    ("02_bias_shift_bias_level", "Emotion-conditioned bias shift scores, bias level",
     "Scores how one emotional state shifts susceptibility to each bias of a randomised batch (at most 19 per call).",
     "Methods 2.3.1", "src/reliability/09_leaf_rescore.py", "LEAF_SYSTEM_PROMPT", "USER_TEMPLATE"),
    ("03_sensitivity_weights_bias_level", "Dimensional sensitivity weights, bias level",
     "Rates how each affective component modulates susceptibility to each bias (analytical benchmark).",
     "Methods 2.3.3", "src/reliability/09_leaf_rescore.py", "SENS_SYSTEM_PROMPT", "SENS_USER_TEMPLATE"),
    ("04_bias_shift_family_level", "Emotion-conditioned bias shift scores, bias-family level",
     "Family-level instrument of the administrations reported in the current results and in the supplement.",
     "Results; Supplementary Results S5", "src/analysis/ecbss_scorer.py", "SYSTEM_PROMPT", "USER_PROMPT_TEMPLATE"),
    ("05_sensitivity_weights_family_level", "Dimensional sensitivity weights, bias-family level",
     "Family-level sensitivity weights of the analytical benchmark in the current results.",
     "Supplementary Results S4", "src/analysis/bias_profiler.py", "SYSTEM_PROMPT", "USER_PROMPT_TEMPLATE"),
    ("06_composite_emotions", "Composite (blended) emotional states",
     "Scores blended emotional states for the non-additivity analysis.",
     "Supplementary Methods S2", "src/analysis/statistical_analysis.py", "COMPOSITE_SYSTEM_PROMPT", "COMPOSITE_USER_PROMPT_TEMPLATE"),
    ("07_per_contrast_forecast", "Per-contrast forecast of Hedges' g",
     "Blinded forecast of the harmonised effect size of one extracted contrast, with an 80% prediction interval and a sign probability.",
     "Methods 2.5.2", "src/meta_analysis/09_elicit_resolution_preserved.py", "FORECAST_SYSTEM_PROMPT", "FORECAST_USER_TEMPLATE"),
    ("08_leaf_mapping_of_contrasts", "Blinded mapping of extracted contrasts onto emotions and biases",
     "Codes the emotion and the bias of each extracted contrast onto the lexicon and the taxonomy, blind to the result.",
     "Supplementary Methods S1", "src/reliability/11_leaf_criterion_validity.py", "SYSTEM_TEMPLATE", "USER_TEMPLATE"),
]

PROTOCOLS = [
    ("Taxonomy review: construct extraction (extraction agents)", "src/taxonomy_review/EXTRACTION_PROTOCOL.md", "Methods 2.1"),
    ("Meta-analytic benchmark: effect extraction from full texts (extraction agents)", "src/meta_analysis/EXTRACTION_PROTOCOL.md", "Methods 2.5.1; Supplementary Methods S1"),
]


# ── model settings per instrument, from src/reliability/settings/ ──────────────

# instrument key -> (settings file, section); None: not set in the settings files
SETTINGS = {
    "01_affective_components": (FULL_YAML, "scoring"),
    "02_bias_shift_bias_level": (LEAF_YAML, "scoring"),
    "03_sensitivity_weights_bias_level": (LEAF_YAML, "scoring"),
    "04_bias_shift_family_level": (FULL_YAML, "scoring"),
    "05_sensitivity_weights_family_level": (FULL_YAML, "profiles"),
    "06_composite_emotions": None,
    "07_per_contrast_forecast": (FULL_YAML, "forecasts"),
    "08_leaf_mapping_of_contrasts": (LEAF_YAML, "mapping"),
}

SECTION_NOTE = {
    "scoring": "`models[].scoring`",
    "profiles": "`models[].scoring`, models with `profiles: true`",
    "forecasts": "`models[].forecasts`; temperature and reasoning per regime as in `forecast_one` of "
                 "`src/reliability/06_full_rescore.py`",
    "mapping": "`criterion_validity.mapping.coders`; model id and endpoint from `" + FULL_YAML + "`",
}

CALLS_PER = {"scoring": "cell", "profiles": "bias family", "forecasts": "contrast", "mapping": "contrast"}


def header(section: str) -> str:
    return (f"| Model id | Developer | Provider | Readout | Calls per {CALLS_PER[section]} | Temperature | Reasoning |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n")


def anchor(title: str) -> str:
    """GitHub heading anchor: lower case, punctuation removed, spaces to hyphens."""
    return re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")


def _yaml(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def _provider(ep: dict) -> str:
    extra = ["/".join(ep["quantizations"])] if ep.get("quantizations") else []
    if ep.get("service_tier"):
        extra.append(f"{ep['service_tier']} tier")
    return str(ep.get("provider", "?")) + (f" ({', '.join(extra)})" if extra else "")


def _temperature(t) -> str:
    return "provider default (not settable)" if t is None else f"{float(t):g}"


def _reasoning(r: dict | None) -> str:
    r = r or {}
    if "effort" in r:
        return f"{r['effort']} effort"
    if "enabled" in r:
        return "on" if r["enabled"] else "off"
    return "provider default"


def _readout(sc: dict) -> tuple[str, str, str]:
    """(readout, calls per cell, temperature) of one scoring block, as the stage scripts read it."""
    if sc["readout"] == "logprob":
        return "probability-weighted", "1", _temperature(sc.get("temperature", 0.0))
    k = int(sc.get("k", 1))
    return ("stated value" if k == 1 else f"mean of {k} samples"), str(k), _temperature(sc.get("temperature"))


def _row(m: dict, provider: str, readout: str, calls: str, temp: str, reasoning: str) -> str:
    return f"| `{m['model']}` | {m.get('developer', '')} | {provider} | {readout} | {calls} | {temp} | {reasoning} |"


def settings_rows(rel: str, section: str) -> tuple[list[str], list[str]]:
    """Table rows and notes of one instrument."""
    full, cfg = _yaml(FULL_YAML), _yaml(rel)
    rows, notes = [], []
    if section == "scoring":
        for m in cfg["models"]:
            sc = m["scoring"]
            readout, calls, temp = _readout(sc)
            rows.append(_row(m, _provider(sc["endpoint"]), readout, calls, temp, _reasoning(sc.get("reasoning"))))
        if rel == LEAF_YAML:
            notes.append(f"One call scores one emotion against a randomised batch of at most {cfg['max_batch_size']} "
                         "biases; calls per cell counts the independent calls that score each emotion-by-bias cell.")
        else:
            adm = {m["label"]: int(m.get("administrations", 1)) for m in cfg["models"]}
            many = [f"{k} ({v})" for k, v in adm.items() if v > 1]
            if many:
                notes.append("Complete administrations in Stage 22: " + ", ".join(many) + "; one for every other model.")
    elif section == "profiles":
        for m in cfg["models"]:
            if m.get("profiles"):
                sc = m["scoring"]
                rows.append(_row(m, _provider(sc["endpoint"]), "stated value", "1",
                                 _temperature(sc.get("temperature", 0.0)), _reasoning(sc.get("reasoning"))))
        notes.append("Per administration.")
    elif section == "forecasts":
        for m in cfg["models"]:
            sc, fc = m["scoring"], m["forecasts"]
            regimes = fc.get("regimes") or {}
            temp = _temperature(0.0 if sc.get("temperature") is not None else None)
            effort = "effort" in (sc.get("reasoning") or {})
            reasoning = "; ".join(
                f"{name}: " + _reasoning(({"effort": "low"} if effort else {"enabled": True}) if name == "deliberative"
                                         else sc.get("reasoning")) for name in regimes)
            calls = ", ".join(f"{name} {n}" for name, n in regimes.items())
            rows.append(_row(m, _provider(fc["endpoint"]), "stated forecast", calls, temp, reasoning))
        notes.append("Calls per contrast and regime. Regimes: rubric (the bias shift rubric), direct (Hedges' g) "
                     "and deliberative (Hedges' g after reasoning); the mean of the deliberative administrations is "
                     "the forecast of a model.")
    elif section == "mapping":
        by_key = {m["key"]: m for m in full["models"]}
        for c in cfg["criterion_validity"]["mapping"]["coders"]:
            m = by_key[c["key"]]
            ep = m[c.get("endpoint_from", "forecasts")]["endpoint"]
            rows.append(_row(m, _provider(ep), "stated value", "1", _temperature(c.get("temperature")),
                             _reasoning(c.get("reasoning"))))
        notes.append("Two independent coders.")
    return rows, notes


def composite_note() -> str:
    cache = ROOT / COMPOSITE_CACHE
    model = json.loads(cache.read_text(encoding="utf-8")).get("model") if cache.exists() else None
    used = f" The cached scores in `{COMPOSITE_CACHE}` were elicited with `{model}`." if model else ""
    return ("Not set in the settings files: `src/analysis/statistical_analysis.py` reads the model and provider "
            "from the environment (`OPENROUTER_MODEL`, `OPENROUTER_PROVIDER`) and uses the probability-weighted "
            f"readout, one call per blended state and bias family.{used}\n")


def settings_section() -> str:
    out = ["## Model settings\n",
           ("Generated from the settings files in `src/reliability/settings/`. Every call goes through one pinned "
            "OpenRouter endpoint per model and task, without fallback routing. Readout: *probability-weighted* is the "
            "stated sign times the probability-weighted magnitude of the value token (top-20 log-probabilities, one "
            "call); *mean of k samples* averages k independent calls (sign-conditioned for bias shift scores and "
            "sensitivity weights); *stated value* is the value in the JSON answer of one call.\n")]
    for key, title, *_ in INSTRUMENTS:
        spec = SETTINGS.get(key)
        out.append(f"### {title}\n")
        if spec is None:
            out.append(composite_note())
            continue
        rel, section = spec
        rows, notes = settings_rows(rel, section)
        out.append(f"Source: [`{rel}`](../../{rel}), {SECTION_NOTE[section]}.\n")
        out.append(header(section) + "\n".join(rows) + "\n")
        out.extend(n + "\n" for n in notes)
    return "\n".join(out)


def fence(s: str) -> str:
    return "```text\n" + s.strip("\n") + "\n```\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, title, purpose, section, src, sysc, usrc in INSTRUMENTS:
        if sysc is None:
            system, user = component_prompts()
            source = f"`{src}` (`build_dimension_system_prompt`, `_build_user_prompt`)"
        else:
            c = consts(src)
            if sysc not in c or usrc not in c:
                print(f"skip {key}: constant missing in {src}")
                continue
            system, user = c[sysc], c[usrc]
            source = f"`{src}` (`{sysc}`, `{usrc}`)"
        body = (f"# {title}\n\n{purpose}\n\n| | |\n| --- | --- |\n| Paper | {section} |\n| Source | {source} |\n"
                f"| Settings | [model settings](README.md#{anchor(title)}): model id, provider, readout, temperature, "
                f"reasoning |\n\n"
                f"Placeholders in braces are filled per call by the source script.\n\n"
                f"## System prompt\n\n{fence(system)}\n## User prompt\n\n{fence(user)}")
        (OUT / f"{key}.md").write_text(body, encoding="utf-8")
        rows.append(f"| [{title}]({key}.md) | {purpose} | {section} |")
    for title, rel, section in PROTOCOLS:
        exists = (ROOT / rel).exists()
        link = f"[{title}](../../{rel})" if exists else f"{title} (`{rel}`)"
        rows.append(f"| {link} | Written protocol followed by the extraction agents | {section} |")
    readme = ("# Prompts and protocols\n\nEvery instruction given to a language model in this study, one file per instrument, "
              "generated from the code by `src/analysis/export_prompts.py`. The model settings of every instrument are "
              "listed below the index ([Model settings](#model-settings)).\n\n"
              "| Instrument | What it does | Paper |\n| --- | --- | --- |\n" + "\n".join(rows) + "\n\n"
              + settings_section())
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
