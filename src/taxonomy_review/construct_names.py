"""Normalisation of construct names (bottom-up rounds): one key per spelling variant of a name.

Used by the snowball stage (15) to tell whether an extracted name was already searched, and by the
bottom-up consolidation (16) to merge names into leaves. The key ignores

  case, accents and punctuation       common.norm_text
  hyphenation and spacing             "in-group bias" = "ingroup bias" = "in group bias"
  possessives                         "gambler's fallacy" = "gamblers' fallacy" = "gambler fallacy"
  British and American spelling       BRIT_AMER table and the -isation / -ise stems in ISE_STEMS
  plural of the head noun             "confirmation biases" = "confirmation bias", "sunk costs"
  a final 'effect', 'bias' or         "anchoring effect" = "anchoring bias" = "anchoring heuristic"
  'heuristic'                         = "anchoring", except for the stems in SUFFIX_DISTINCT, where
                                      the suffix variants name different constructs (truth bias,
                                      the truth-default tendency, is not the truth effect of
                                      repetition; machine bias is algorithmic bias, not the
                                      machine heuristic)
  a leading article

The key is for matching only; labels are always surface forms that the sources used.
"""

from __future__ import annotations

import re

from common import norm_text

BRIT_AMER = {
    "behaviour": "behavior", "behaviours": "behaviors", "behavioural": "behavioral", "favour": "favor",
    "favourable": "favorable", "favouritism": "favoritism", "favourite": "favorite", "judgement": "judgment",
    "judgements": "judgments", "colour": "color", "honour": "honor", "humour": "humor", "rumour": "rumor",
    "rumours": "rumors", "labour": "labor", "neighbour": "neighbor", "endeavour": "endeavor", "armour": "armor",
    "flavour": "flavor", "savour": "savor", "valour": "valor", "vapour": "vapor", "odour": "odor",
    "harbour": "harbor", "centre": "center", "theatre": "theater", "metre": "meter", "defence": "defense",
    "offence": "offense", "licence": "license", "ageing": "aging", "sceptic": "skeptic", "sceptical": "skeptical",
    "scepticism": "skepticism", "programme": "program", "catalogue": "catalog", "analyse": "analyze",
    "paralyse": "paralyze", "modelling": "modeling", "labelling": "labeling", "travelling": "traveling",
    "fulfil": "fulfill", "enrolment": "enrollment", "acknowledgement": "acknowledgment", "grey": "gray",
    "anaesthesia": "anesthesia", "practise": "practice", "dependance": "dependence",
}
# Stems whose -ise, -ised, -ising, -isation forms are spelled -ize in American English.
ISE_STEMS = ["polar", "rational", "personal", "normal", "general", "categor", "priorit", "minim", "maxim", "optim",
             "recogn", "familiar", "stigmat", "legitim", "trivial", "social", "internal", "external", "visual",
             "emphas", "organ", "real", "util", "special", "central", "standard", "summar", "moral", "human",
             "anthropomorph", "dehuman", "radical", "neutral", "global", "individual", "memor", "satir", "author",
             "sensit", "desensit", "monet", "custom", "character", "conceptual", "contextual", "operational",
             "maxim", "anonym", "democrat", "commercial", "digit"]
_ISE = re.compile(r"\b(" + "|".join(sorted(set(ISE_STEMS), key=len, reverse=True)) + r")is(e|es|ed|ing|ation|ations)\b")
SUFFIXES = ("effect", "bias", "heuristic")
SUFFIX_DISTINCT = {"truth", "machine", "exposure", "positivity"}
PLURAL_FIX = {"biases": "bias", "heuristics": "heuristic", "fallacies": "fallacy", "illusions": "illusion",
              "effects": "effect", "errors": "error", "principles": "principle", "paradoxes": "paradox",
              "blindnesses": "blindness", "aversions": "aversion", "gaps": "gap", "costs": "cost",
              "numbers": "number", "gamblers": "gambler", "rates": "rate", "illusion": "illusion"}
_NO_SINGULAR = ("ss", "us", "is", "ics", "news")


def _singular(w: str) -> str:
    if w in PLURAL_FIX:
        return PLURAL_FIX[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith("s") and len(w) > 4 and not w.endswith(_NO_SINGULAR):
        return w[:-1]
    return w


def _singular_last(tokens: list[str]) -> list[str]:
    """Singular head noun: the last word, and a word followed by 'of' ('illusions of control')."""
    if not tokens:
        return tokens
    out = [(_singular(w) if i + 1 < len(tokens) and tokens[i + 1] == "of" else w) for i, w in enumerate(tokens[:-1])]
    return out + [_singular(tokens[-1])]


def spelling_form(name: str) -> str:
    """Normalised words of a name: folded, possessives removed, American spelling, singular head noun,
    no leading article. Spaces are kept (see key() for the compact form)."""
    t = (name or "").replace("’", "'").replace("‘", "'")
    t = re.sub(r"(\w)'s\b", r"\1", t)          # possessive 's
    t = re.sub(r"(\w)s'(\s|$)", r"\1\2", t)    # plural possessive s' (gamblers' = gambler)
    t = norm_text(t)
    t = re.sub(r"^(the|a|an) ", "", t)
    t = _ISE.sub(lambda m: m.group(1) + "iz" + m.group(2), t)
    toks = [BRIT_AMER.get(w, w) for w in t.split()]
    return " ".join(_singular_last(toks))


def strip_suffix(form: str) -> str:
    """Drop a final 'effect', 'bias' or 'heuristic' unless the rest is in SUFFIX_DISTINCT or empty."""
    toks = form.split()
    if len(toks) >= 2 and toks[-1] in SUFFIXES and " ".join(toks[:-1]) not in SUFFIX_DISTINCT:
        return " ".join(toks[:-1])
    return form


def generic_keys() -> set[str]:
    """Keys of bare category words, which name no construct ('heuristics', 'bias', 'effect', ...)."""
    words = ["heuristic", "bias", "effect", "fallacy", "illusion", "error", "paradox", "principle", "cognitive bias",
             "cognitive heuristic", "cognitive illusion", "cognitive error", "decision bias", "judgment bias",
             "behavioral bias", "human bias", "psychological bias", "thinking error", "mental shortcut"]
    return {key(w) for w in words}


def key(name: str) -> str:
    """Matching key: spelling form without the variant suffix, spaces removed."""
    return strip_suffix(spelling_form(name)).replace(" ", "")


def key_with_suffix(name: str) -> str:
    """Matching key that keeps the suffix (for synonym look-ups that must not merge suffix variants)."""
    return spelling_form(name).replace(" ", "")


def label(name: str) -> str:
    """Readable label of a surface name: lower case, single spaces, original hyphens kept."""
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def slug(name: str) -> str:
    """Snake-case leaf key of a label (leading article dropped)."""
    t = re.sub(r"^(the|a|an) ", "", norm_text(name))
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", t)).strip("_")
