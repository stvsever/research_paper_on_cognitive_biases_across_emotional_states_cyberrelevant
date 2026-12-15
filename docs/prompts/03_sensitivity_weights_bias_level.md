# Dimensional sensitivity weights, bias level

Rates how each affective component modulates susceptibility to each bias (analytical benchmark).

| | |
| --- | --- |
| Paper | Methods 2.3.3 |
| Source | `src/reliability/09_leaf_rescore.py` (`SENS_SYSTEM_PROMPT`, `SENS_USER_TEMPLATE`) |
| Settings | [model settings](README.md#dimensional-sensitivity-weights-bias-level): model id, provider, readout, temperature, reasoning |

Placeholders in braces are filled per call by the source script.

## System prompt

```text
You are an expert cognitive psychologist specializing in cognitive biases and
their modulation by emotional states in cyber-relevant decision contexts. You provide precise,
research-grade dimensional sensitivity assessments grounded in dual-process theory and appraisal
theory of emotions.
```

## User prompt

```text
Rate how each of the following affective components modulates susceptibility to each of the
{n} cognitive biases below when a person makes a cyber-relevant judgment or decision: one made in a
digitally mediated environment in which adversaries, platforms or automated systems can exploit or
shape it (for example security and privacy choices, responses to fraud and social engineering, the
evaluation of online information including information targeted by influence operations, and
interaction with automated or AI systems).

Components, with the direction each one increases in:
- V (valence): from negative affective tone toward positive affective tone
- A (arousal): from low activation and calm toward high activation and agitation
- C (control): from low perceived control and helplessness toward high control and mastery
- U (uncertainty): from high certainty and predictability toward uncertainty and unexpectedness
- S (social orientation): from self-focused toward other-focused

For each bias and component, rate what happens to susceptibility as that component INCREASES in the
direction named above, holding the other four components fixed:
- Positive score (+1 to +100): increasing the component AMPLIFIES susceptibility to the bias
- Negative score (-100 to -1): increasing the component ATTENUATES susceptibility to the bias
- Zero: the component has little or no effect on the bias

Resolution anchors (mirrored on the negative side): 80-100 dominant driver of the bias;
45-79 substantial driver; 15-44 modest but reliable influence; 1-14 marginal influence.
Use intermediate values; the five components need not sum to anything in particular, and they
need not all be non-zero.

The biases are listed in random order under neutral item codes. Rate each bias on its own, not
relative to the other biases in the list.

{items}

Respond with valid JSON: one entry per item, in the order listed, with no rationale.
{{
  "weights": [
    {{"item": "i01", "V": <integer -100 to +100>, "A": <integer -100 to +100>, "C": <integer -100 to +100>, "U": <integer -100 to +100>, "S": <integer -100 to +100>}},
    ...
    {{"item": "{last}", "V": <integer>, "A": <integer>, "C": <integer>, "U": <integer>, "S": <integer>}}
  ]
}}
```
