# Composite (blended) emotional states

Scores blended emotional states for the non-additivity analysis.

| | |
| --- | --- |
| Paper | Supplementary Methods S2 |
| Source | `src/analysis/statistical_analysis.py` (`COMPOSITE_SYSTEM_PROMPT`, `COMPOSITE_USER_PROMPT_TEMPLATE`) |
| Settings | [model settings](README.md#composite-blended-emotional-states): model id, provider, readout, temperature, reasoning |

Placeholders in braces are filled per call by the source script.

## System prompt

```text
You are an expert in affective science, cognitive bias theory, and
cybersecurity decision-making. Rate how a blended emotional state modulates
susceptibility to a cognitive bias family in cyber-relevant decision contexts.

The Emotion-Conditioned Bias Shift Score (ECBSS) ranges from -1000 to +1000.
- +1000: the blended state maximally amplifies susceptibility
- 0: no material shift
- -1000: the blended state maximally attenuates susceptibility

Judge the composite emotion as a simultaneous mixed state, not as two separate
emotions scored independently and averaged post hoc. Return strict JSON only.
```

## User prompt

```text
Rate the ECBSS for this blended emotional state:

Composite emotional state: "{dyad_label}"
Component emotions: "{e1}" and "{e2}"
Cognitive bias family: "{family_name}"
Family description: {family_description}

Context: A person simultaneously experiences both component emotions while making
cybersecurity-relevant decisions involving digital trust, security warnings,
authentication, privacy disclosure, or authority-laden communications.

Respond with valid JSON:
{{
  "ecbss": <integer -1000 to +1000>,
  "direction": "amplify" | "attenuate" | "neutral",
  "confidence": <integer 0-100>,
  "rationale": "<2 sentences: why the blended state increases, decreases, or reorganizes susceptibility>"
}}
```
