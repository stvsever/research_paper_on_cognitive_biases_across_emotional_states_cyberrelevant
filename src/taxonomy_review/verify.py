"""Verbatim verification of extracted construct names against the title and abstract.

Moved unchanged from 09_extract_llm.py so that the LLM extraction of round 2 (stage 09) and the
ingest of agent extractions (_ingest_agent_extractions.py) apply the same check. A construct is
verified when its span, or failing that its name, occurs in the title or abstract after
normalisation (common.norm_text: lower case, ASCII-folded, hyphens, slashes and apostrophes
turned into spaces, other punctuation removed).
"""

from __future__ import annotations

from common import norm_text

# Decision functions of round 2 (the protocol's six functions plus 'other'). Round 3 has no list of
# decision functions; agent extractions carry function "other" so that stages 10 and 12 can read them.
FUNCTIONS = ["trust_credibility", "urgency_time_pressure", "search_evidence_evaluation",
             "privacy_disclosure_self_presentation", "compliance_exception_management",
             "authority_social_influence", "other"]


def span_in_text(span: str, text_norm: str) -> bool:
    """True when the normalised span is a substring of the normalised title and abstract."""
    sn = norm_text(span or "")
    return bool(sn) and sn in text_norm


def verify(constructs: list, text_norm: str) -> list[dict]:
    out = []
    for c in constructs or []:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name") or "").strip().lower()
        span = str(c.get("span") or "").strip()
        if not name:
            continue
        sn, nn = norm_text(span), norm_text(name)
        how = "span" if sn and sn in text_norm else ("name" if nn and nn in text_norm else "")
        out.append({
            "name": name, "span": span, "kind": str(c.get("kind") or ""),
            "definition": str(c.get("definition") or "")[:300],
            "function": c.get("function") if c.get("function") in FUNCTIONS else "other",
            "role": "studied" if c.get("role") == "studied" else "mentioned",
            "verified": bool(how), "verified_by": how,
        })
    return out
