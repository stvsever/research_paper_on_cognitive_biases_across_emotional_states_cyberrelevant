"""Export every prompt and response instruction used by the study to docs/prompts/.

One Markdown file per instrument, plus docs/prompts/README.md as the index. Prompt texts are
read from the source files (string constants are parsed, not executed) or, for the affective
component instrument, built by its own function, so the documentation always matches the
code. Rerun after any prompt change: python3 src/analysis/export_prompts.py
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "prompts"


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
                f"| Settings | see `config/` (endpoints, temperature, reasoning, providers) |\n\n"
                f"Placeholders in braces are filled per call by the source script.\n\n"
                f"## System prompt\n\n{fence(system)}\n## User prompt\n\n{fence(user)}")
        (OUT / f"{key}.md").write_text(body, encoding="utf-8")
        rows.append(f"| [{title}]({key}.md) | {purpose} | {section} |")
    for title, rel, section in PROTOCOLS:
        exists = (ROOT / rel).exists()
        link = f"[{title}](../../{rel})" if exists else f"{title} (`{rel}`)"
        rows.append(f"| {link} | Written protocol followed by the extraction agents | {section} |")
    readme = ("# Prompts and protocols\n\nEvery instruction given to a language model in this study, one file per instrument, "
              "generated from the code by `src/analysis/export_prompts.py`. Decoding settings, endpoints and providers are in `config/`.\n\n"
              "| Instrument | What it does | Paper |\n| --- | --- | --- |\n" + "\n".join(rows) + "\n")
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
