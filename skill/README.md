# Cognitive vulnerability patching: agent skill

An agent skill that finds, rates and patches **cognitive vulnerabilities**: decision points where the emotional state people are in, or that someone can induce, raises a cognitive bias enough to make a harmful security, privacy or trust decision likely. A coding, design or review agent maps the decision points of an interface, flow, message, warning, prompt or AI output, estimates the states at each, looks up how those states shift the biases at stake in the emotion-by-bias map of this study, rates the risk on OWASP-style likelihood and impact scales with CAPEC and ATT&CK tags, and proposes proportionate patches, from removing the dependence on the judgment to in-the-moment support, with a verification plan. It runs at design time, in code and content review, on AI output, at runtime, in awareness and simulation design, and after incidents. Defensive use only.

The folder [`cognitive-vulnerability-patch/`](cognitive-vulnerability-patch/) follows the open [Agent Skills](https://agentskills.io/specification) format and works on its own; the rest of the repository is not needed.

```text
cognitive-vulnerability-patch/
├── SKILL.md                 rules of use, modes, workflow, output
├── scripts/ecbss.py         query the map and compute ratings (import or command line)
├── references/
│   ├── evidence.md          what a cell means, data files, limits, citation
│   ├── risk-rating.md       likelihood and impact factors, severity, confidence, framework tags
│   ├── patching.md          hierarchy of controls, levers, triggers, decision types
│   ├── lifecycle.md         place in the development and operations cycle, modes, runtime design
│   ├── evaluation.md        optional standardised evaluation of patches
│   └── worked-example.md    a complete run
└── assets/
    ├── ecbss_matrix.csv     the map: 239 states x 258 biases, five-model mean, rubric points
    └── finding-record.md    record template for the risk register
```

## Use

- **With an agent:** copy `cognitive-vulnerability-patch/` into the folder from which your agent loads skills, or into the project, and let the agent read `SKILL.md`. Agents that support the Agent Skills format pick it up by its name and description; for others, point the agent to `SKILL.md`.
- **Directly:** follow `SKILL.md`; the helper needs Python 3.10+ with pandas and numpy.

```bash
cd cognitive-vulnerability-patch
python scripts/ecbss.py scan stressed intimidated --top 10
python scripts/ecbss.py cells --states stressed panicked --biases urgency_bias authority_bias
python scripts/ecbss.py rate --inducibility 9 --exposure 7 --prevalence 7 --bias-shift 9 --dependence 9 --recoverability 8 --impact 9 7 5 4
```

## Research partnerships

Collaborations that test this skill in real-world cyber environments are warmly welcome. Organisations that build or run security-relevant interfaces are invited to get in touch to measure its effect in a randomised controlled trial, comparing designs patched with the skill against unpatched ones.

The skill is part of the ongoing VIGILIA project ("VIrtual GuardIan AngeLs for the post-truth Information Age"; ERC Advanced Grant 101142229) at Ghent University, which develops AI assistants that help people recognise and resist the triggers of cognitive biases online.

Contact: Stijn Van Severen, [stijn.vanseveren@ugent.be](mailto:stijn.vanseveren@ugent.be).

## Citation

Van Severen, S., Lo Bue, S., and De Bie, T. (in preparation). *Cognitive Bias Vulnerability Across Emotional States in Cyber-Relevant Decision Contexts*. Code, data and BibTeX entry: [repository README](../README.md#citation).
