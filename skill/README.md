# Cognitive vulnerability patching: agent skill

An agent skill that applies the emotion-by-bias map of this study to design work. A coding or design agent uses it to find the decision points in an interface, flow, warning, prompt or AI output where people make security, privacy or trust decisions. For each point it estimates the emotional states users are likely to be in and rates how those states shift the cognitive biases at stake. It then proposes design patches and the user tests to run. Defensive use only.

The folder works on its own; the rest of the repository is not needed.

| File | Contents |
| --- | --- |
| [`COGNITIVE_VULNERABILITY_PATCH.md`](COGNITIVE_VULNERABILITY_PATCH.md) | The playbook: rules of use, how to read a cell, a query helper, the workflow, a patch library, a worked example, a record format and the limits. |
| [`ecbss_matrix.csv`](ecbss_matrix.csv) | The complete bias-level map: 239 emotional states (rows) x 258 cognitive biases (columns), mean of five language models, in rubric points from -1000 to +1000 against a neutral state. |

## Use

- **With an agent:** copy the folder into the project, or into the folder from which the agent loads skills, and point the agent to the playbook. If the agent expects a fixed file name for skills, such as `SKILL.md`, rename the playbook accordingly.
- **Directly:** read the playbook; its query helper needs Python with pandas and numpy.

```python
import pandas as pd

M = pd.read_csv("ecbss_matrix.csv", index_col="emotion")   # 239 x 258, rubric points
(M.loc["stressed"] / 156.5).nlargest(5)                     # biases this state raises most, in SD units
```

## Research partnerships

Collaborations that test this patching skill in real-world cyber environments are warmly welcome. Organisations that build or run security-relevant interfaces are invited to get in touch to measure its effect in a randomised controlled trial, comparing designs patched with the skill against unpatched ones.

The skill is part of the ongoing VIGILIA project ("VIrtual GuardIan AngeLs for the post-truth Information Age"; ERC Advanced Grant 101142229) at Ghent University, which develops AI assistants that help people recognise and resist the triggers of cognitive biases online.

Contact: Stijn Van Severen, [stijn.vanseveren@ugent.be](mailto:stijn.vanseveren@ugent.be).

## Citation

Van Severen, S., Lo Bue, S., and De Bie, T. (in preparation). *Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts*. Code, data and BibTeX entry: [repository README](../README.md#citation).
