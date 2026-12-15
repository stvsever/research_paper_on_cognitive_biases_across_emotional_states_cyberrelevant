"""Snapshot of the Wikipedia "List of cognitive biases" as a search-term catalogue (round 3).

The bottom-up round searches with generic bias terms and with the named constructs of external,
published catalogues, never with the leaves of an earlier taxonomy. terms.CATALOGUE_TERMS holds the
catalogue entries chosen in round 2, which by construction left out every entry that was already a
leaf of the v2 taxonomy (confirmation bias, anchoring, availability heuristic, ...). Round 3 therefore
reads the Wikipedia list itself, in two pinned revisions:

  current  revision 1387885229 (25 Nov 2026), the list as retrieved on 15 Dec 2026;
  2016     revision 736071955 (25 Aug 2016), the list from which the Cognitive Bias Codex
           (Benson and Manoogian 2016) was compiled.

Parsing. 2016: the first cell of every table row. Current: the name part of every bullet item
(the text before the first colon or comma, else the first link when the item starts with it).
Names joined by "or", "/", "aka" or "&" are split; a parenthetical alias is kept as a name. A short
fix table (FIXES, below) resolves the few items whose name part is a sentence fragment. Excluded
from the search terms, each with its reason in the output file: names whose only sense in the
literature is technical or statistical (the screening rule S6 patterns: selection bias, systematic
bias), names whose modifier is on the stop list of the screening pattern rule S5 (gender, implicit,
unconscious bias: in the harvested literature they mostly name demographic, algorithmic or
implicit-attitude bias), and items that are not construct names.

Writes src/taxonomy_review/catalogues/wikipedia_list_of_cognitive_biases.json (names, sources,
revision ids, retrieval date); terms.py reads it. Run once: `.venv/bin/python
src/taxonomy_review/catalogue_wikipedia.py`. Requests carry the generic User-Agent of round 3 only.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
OUT_FILE = HERE / "catalogues" / "wikipedia_list_of_cognitive_biases.json"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "cbias-taxonomy-review/2.0"
REVISIONS = {"current": 1387885229, "2016": 736071955}

# Name parts that are sentence fragments or carry a qualifier: explicit replacement.
FIXES: dict[str, list[str]] = {
    "Truth bias is people's inclination towards believing": ["truth bias"],
    "Anthropomorphism is characterization of animals": ["anthropomorphism"],
    "Cue-dependent forgetting context effect": ["cue-dependent forgetting", "context effect"],
    "Experimenter's or expectation bias": ["experimenter's bias", "expectation bias"],
    "Triviality / Parkinson's Law of": ["law of triviality"],
    "Conservatism or regressive bias": ["conservatism bias", "regressive bias"],
    "Conservatism or Regressive bias": ["conservatism bias", "regressive bias"],
    "Conservatism (belief revision)": ["conservatism bias"],
    "Mere exposure effect or familiarity principle (in social psychology)": ["mere exposure effect",
                                                                             "familiarity principle"],
    "Positivity effect (Socioemotional selectivity theory)": ["positivity effect"],
    "Primacy effect, recency effect & serial position effect": ["primacy effect", "recency effect",
                                                                "serial position effect"],
    "Anchoring or focalism": ["anchoring", "focalism"],
}
NOT_A_NAME = {
    "Gender differences in eyewitness memory": "a research topic, not a construct name",
    "Persistence": "single word with many unrelated senses (memory persistence in the list)",
}
EXCLUDE_TECHNICAL = {"selection bias", "systematic bias"}          # screening rule S6 patterns
EXCLUDE_STOP_MODIFIER = {"gender bias", "implicit bias", "unconscious bias"}   # S5 pattern stop list


def fetch(revid: int) -> dict:
    params = {"action": "query", "prop": "revisions", "revids": revid, "rvprop": "ids|timestamp|content",
              "rvslots": "main", "format": "json", "formatversion": 2}
    for attempt in range(5):
        r = requests.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
        if r.status_code == 200:
            rev = r.json()["query"]["pages"][0]["revisions"][0]
            return {"revid": rev["revid"], "timestamp": rev["timestamp"], "text": rev["slots"]["main"]["content"]}
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"revision {revid} not retrieved")


def _strip_refs(s: str) -> str:
    s = re.sub(r"<ref[^>]*/>", "", s)
    return re.sub(r"<ref[^>]*>.*?</ref>", "", s)


def _demarkup(s: str) -> str:
    s = re.sub(r"\{\{\s*vanchor\s*\|([^{}|]+)(\|[^{}]*)?\}\}", r"\1", s, flags=re.I)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    s = s.replace("'''", "").replace("''", "")
    return re.sub(r"\s+", " ", s).strip()


def _body(t: str) -> str:
    m = re.search(r"==\s*See also\s*==", t)
    return t[:m.start()] if m else t


def name_parts_current(t: str) -> list[str]:
    out = []
    for line in _body(t).split("\n"):
        s = line.strip()
        if not s.startswith("*"):
            continue
        item = _strip_refs(s.lstrip("*").strip())
        plain = _demarkup(item)
        m = re.match(r"^(The |An? )?(.{2,80}?)(:| – | - )", plain) or re.match(r"^(The |An? )?(.{2,60}?),", plain)
        if m:
            out.append(m.group(2).strip())
            continue
        lm = re.search(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]", item)
        if lm and lm.start() <= 6:
            out.append((lm.group(2) or lm.group(1)).strip())
    return out


def name_parts_2016(t: str) -> list[str]:
    out = []
    for row in re.split(r"\n\|-", _body(t)):
        cells = [ln for ln in row.split("\n") if ln.startswith("|") and not ln.startswith(("|}", "|-", "{|"))]
        if cells:
            out.append(_demarkup(_strip_refs(cells[0].lstrip("|").split("||")[0])))
    return out


def query_form(name: str) -> str:
    """Lower case, ASCII-folded, en and em dashes as hyphens, single spaces."""
    t = name.replace("\u2013", "-").replace("\u2014", "-")          # en and em dash
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", t).strip(" .")


def split_names(part: str) -> list[str]:
    if part in FIXES:
        return FIXES[part]
    pieces = re.split(r"\s+or\s+|\s*/\s*|\s*\(aka\s+|\s*\(|\)|\s*&\s*|,\s*", part)
    return [p.strip() for p in pieces if p and p.strip()]


def main() -> None:
    revs = {k: fetch(v) for k, v in REVISIONS.items()}
    parsers = {"current": name_parts_current, "2016": name_parts_2016}
    entries: dict[str, dict] = {}
    dropped: list[dict] = []
    for tag, rev in revs.items():
        for part in parsers[tag](rev["text"]):
            if part in NOT_A_NAME:
                dropped.append({"name": part, "revision": tag, "reason": NOT_A_NAME[part]})
                continue
            for nm in split_names(part):
                q = query_form(nm)
                if not q or len(q) < 4:
                    continue
                if q in EXCLUDE_TECHNICAL or q in EXCLUDE_STOP_MODIFIER:
                    reason = ("technical or statistical sense only (screening rule S6)" if q in EXCLUDE_TECHNICAL
                              else "modifier on the stop list of the screening pattern rule (S5)")
                    dropped.append({"name": q, "revision": tag, "reason": reason})
                    continue
                e = entries.setdefault(q, {"term": q, "listed_as": [], "revisions": []})
                if nm not in e["listed_as"]:
                    e["listed_as"].append(nm)
                if tag not in e["revisions"]:
                    e["revisions"].append(tag)
    seen, uniq = set(), []
    for d in dropped:
        k = (d["name"], d["reason"])
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    out = {
        "source": "Wikipedia, List of cognitive biases (https://en.wikipedia.org/wiki/List_of_cognitive_biases)",
        "retrieved": time.strftime("%Y-%m-%d"),
        "revisions": {tag: {"revid": rev["revid"], "timestamp": rev["timestamp"],
                            "role": ("the list as retrieved on the run date" if tag == "current" else
                                     "the list from which the Cognitive Bias Codex (Benson and Manoogian 2016) was compiled")}
                      for tag, rev in revs.items()},
        "parsing": __doc__.split("Parsing.")[1].split("Writes")[0].strip().replace("\n", " "),
        "n_terms": len(entries),
        "terms": sorted(entries.values(), key=lambda e: e["term"]),
        "dropped": uniq,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(entries)} terms ({sum('current' in e['revisions'] for e in entries.values())} in the current list, "
          f"{sum('2016' in e['revisions'] for e in entries.values())} in the 2016 list); dropped {len(uniq)}")


if __name__ == "__main__":
    main()
