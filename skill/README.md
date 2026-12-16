# Cognitive vulnerability patching: agent skill

An agent skill that applies the emotion-by-bias map of this study to design work. A coding or design agent uses it to find the decision points in an interface, flow, warning, prompt or AI output where people make security, privacy or trust decisions. For each point it estimates the emotional states users are likely to be in and rates how those states shift the cognitive biases at stake. It then proposes design patches and the user tests to run. Defensive use only.

The folder works on its own; the rest of the repository is not needed.

| File | Contents |
| --- | --- |
| [`COGNITIVE_VULNERABILITY_PATCH.md`](COGNITIVE_VULNERABILITY_PATCH.md) | The playbook: rules of use, how to read a cell, a query helper, the workflow, a patch library, a worked example, a record format and the limits. |
| [`ecbss_matrix.csv`](ecbss_matrix.csv) | The complete bias-level map: 239 emotional states (rows) x 258 cognitive biases (columns), mean of five language models, in rubric points from -1000 to +1000 against a neutral state. |

## Use

- **Claude Code:** copy the folder to `.claude/skills/cognitive-vulnerability-patch/` in a project (or `~/.claude/skills/` for all projects) and rename the playbook to `SKILL.md`.
- **Other agents:** copy the folder into the project and point the agent to the playbook.
- **Directly:** read the playbook; its query helper needs Python with pandas and numpy.

```python
import pandas as pd

M = pd.read_csv("ecbss_matrix.csv", index_col="emotion")   # 239 x 258, rubric points
(M.loc["stressed"] / 156.5).nlargest(5)                     # biases this state raises most, in SD units
```

## Citation

Van Severen, S., Lo Bue, S., and De Bie, T. (in preparation). *Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts*. Code, data and BibTeX entry: [repository README](../README.md#citation).
