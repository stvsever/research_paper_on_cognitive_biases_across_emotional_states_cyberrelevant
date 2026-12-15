# Dimensional sensitivity weights, bias-family level

Family-level sensitivity weights of the analytical benchmark in the current results.

| | |
| --- | --- |
| Paper | Supplementary Results S4 |
| Source | `src/analysis/bias_profiler.py` (`SYSTEM_PROMPT`, `USER_PROMPT_TEMPLATE`) |
| Settings | [model settings](README.md#dimensional-sensitivity-weights-bias-family-level): model id, provider, readout, temperature, reasoning |

Placeholders in braces are filled per call by the source script.

## System prompt

```text
You are an expert cognitive psychologist specializing in cognitive biases and
their modulation by emotional states in cybersecurity decision contexts. You provide precise,
research-grade dimensional sensitivity assessments grounded in dual-process theory and appraisal
theory of emotions.
```

## User prompt

```text
For the cognitive bias family: "{family_name}"

Description: {family_description}

Rate how each of the following affective components modulates susceptibility to biases in this
family when a person makes cyber-security relevant decisions (e.g., evaluating email legitimacy,
deciding on software installation, assessing digital trustworthiness, responding to security alerts,
managing access controls, handling urgent notifications).

Components, with the direction each one increases in:
- V (valence): from negative affective tone toward positive affective tone
- A (arousal): from low activation and calm toward high activation and agitation
- C (control): from low perceived control and helplessness toward high control and mastery
- U (uncertainty): from high certainty and predictability toward uncertainty and unexpectedness
- S (social orientation): from self-focused toward other-focused

For each component, rate what happens to susceptibility as that component INCREASES in the
direction named above, holding the other four components fixed:
- Positive score (+1 to +100): increasing the component AMPLIFIES susceptibility to this family
- Negative score (-100 to -1): increasing the component ATTENUATES susceptibility to this family
- Zero: the component has little or no effect on this family

Resolution anchors (mirrored on the negative side): 80-100 dominant driver of this family;
45-79 substantial driver; 15-44 modest but reliable influence; 1-14 marginal influence.
Use intermediate values; the five components need not sum to anything in particular, and they
need not all be non-zero.

Respond with valid JSON:
{{
  "V": <integer -100 to +100>,
  "A": <integer -100 to +100>,
  "C": <integer -100 to +100>,
  "U": <integer -100 to +100>,
  "S": <integer -100 to +100>,
  "rationale": "<3-4 sentences explaining the key component drivers for this bias family>"
}}
```
