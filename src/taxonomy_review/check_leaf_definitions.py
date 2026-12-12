"""Check leaf_definitions.json against the taxonomy and the definition rules."""
import json
import re
import sys
from pathlib import Path

REPO = Path("/Users/stijnvanseveren/PythonProjects/research_paper_on_cognitive_biases_across_emotional_states")
TAX_DIR = REPO / "src/ontologies/taxonomy"
EMO_FILE = REPO / "src/ontologies/emotions/emotional_states.txt"

# Noun and other forms not in the emotional-state list, plus generic affect terms.
EXTRA_EMOTION = """emotion emotions emotional emotionally mood moods feel feels feeling feelings felt affect affects
affective affectively fear fears feared anger anxiety anxieties sad sadness joy happiness disgust shame guilt pride
regret regrets dread panic worry worries stress stressful distress frustration boredom bored excitement surprise
relief relieve hope hopes envy jealousy contempt love hate hatred grief despair embarrassment curiosity impatience
confusion suspicion distrust mistrust vulnerability arousal optimism pessimism hostility insecurity empathy sympathy
compassion nostalgia pleasure displeasure pain comfort discomfort tension calmness serenity gratitude humiliation
loneliness helplessness hopelessness outrage rage fury irritation annoyance awe delight enthusiasm terror horror
desire craving satisfaction dissatisfaction liking likes betrayal concern""".split()
CYBER = "cyber phish phishing password passwords malware hacker hackers hack attack attacks breach scam fraud spam ransomware firewall credential credentials encryption virus security".split()
EVALUATIVE = "irrational foolish stupid silly careless lazy sloppy flawed faulty wrong wrongly mistaken mistakenly naive poor bad".split()

errors = []


def err(msg):
    errors.append(msg)


v3 = TAX_DIR / "taxonomy_cognitive_biases_cyberrelevant_v3.json"
tax_path = v3 if v3.exists() else TAX_DIR / "taxonomy_cognitive_biases_cyberrelevant.json"
(root,) = json.loads(tax_path.read_text()).values()
tax = {leaf: (fam, clu) for fam, cs in root.items() for clu, ls in cs.items() for leaf in ls}
defs = json.loads((TAX_DIR / "leaf_definitions.json").read_text())

# Coverage and placement
if set(defs) != set(tax):
    err(f"missing: {sorted(set(tax) - set(defs))}; extra: {sorted(set(defs) - set(tax))}")
for leaf, v in defs.items():
    if set(v) != {"label", "definition", "family", "cluster", "note"}:
        err(f"{leaf}: keys {sorted(v)}")
    if leaf in tax and (v["family"], v["cluster"]) != tax[leaf]:
        err(f"{leaf}: family/cluster mismatch")

# Unique labels
seen = {}
for leaf, v in defs.items():
    k = v["label"].strip().lower()
    if k in seen:
        err(f"duplicate label '{v['label']}': {seen[k]}, {leaf}")
    seen[k] = leaf

emotion_words = {w.strip().lower() for w in EMO_FILE.read_text().replace("\n", ",").split(",") if w.strip()}
emotion_words |= set(EXTRA_EMOTION)


def find_words(text, words):
    low = text.lower()
    return sorted(w for w in words if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", low))


max_words = 0
for leaf, v in defs.items():
    d = v["definition"]
    n = len(d.split())
    max_words = max(max_words, n)
    if n > 30:
        err(f"{leaf}: {n} words")
    if not d.endswith(".") or re.search(r"[.!?;]\s", d[:-1]) or d.count(".") != 1:
        err(f"{leaf}: not a single sentence")
    for field in ("definition", "note", "label"):
        if "—" in v[field] or "–" in v[field]:
            err(f"{leaf}: dash in {field}")
    if re.search(r"\b(19|20)\d\d\b|et al", d):
        err(f"{leaf}: citation-like text")
    for name, words in (("emotion", emotion_words), ("cyber", CYBER), ("evaluative", EVALUATIVE)):
        hits = find_words(d, words)
        if hits:
            err(f"{leaf}: {name} word(s) {hits}")

print(f"taxonomy: {tax_path.name}; leaves {len(tax)}; defined {len(defs)}; unique labels {len(seen)}; "
      f"longest definition {max_words} words; emotion terms checked {len(emotion_words)}; "
      f"flagged notes {sum(1 for v in defs.values() if v['note'])}")
if errors:
    print(f"{len(errors)} problem(s):")
    for e in errors:
        print("  " + e)
    sys.exit(1)
print("all checks passed")
