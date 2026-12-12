"""Stage 09: abstract-level eligibility and concept extraction (LLM-assisted, verified).

Input: records that passed screening and have an abstract. Order: tier 1, 2, 3, 4 (stage 08),
then the number of construct terms found at screening (descending), then record id, so that if
the cost cap is reached the records most likely to name a construct have been assessed first;
any record not assessed is reported as such (E1).

For every record the model returns the named bias constructs (name, verbatim span, kind,
one-line definition, decision function, role), whether the record concerns human judgment,
and its decision context. A construct is kept only if its span (or name) occurs in the title
or abstract after normalisation: the abstract must name the construct.

Eligibility at abstract level (first failing rule is the reason):
  E1 not assessed (LLM call failed or cost cap reached)
  E2 no human judgment or decision study (systems, algorithms or data only)
  E3 outside the review context (offline decisions only)
  E4 no named bias construct verified in the title or abstract
  included: at least one verified construct

Writes outputs/extraction.jsonl (one line per assessed record) and outputs/eligibility_log.csv.
Usage: python 09_extract_llm.py [--limit N] [--workers W]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from common import OUT, append_jsonl, norm_text, now_iso, read_jsonl  # noqa: E402
from llm import Client, Ledger, live_price_check  # noqa: E402

EXTRACTION = OUT / "extraction.jsonl"
EXTRACTION_STOP_USD = 1.68   # leaves USD 0.12 under the 1.80 stop for consolidation (stage 10)
FUNCTIONS = ["trust_credibility", "urgency_time_pressure", "search_evidence_evaluation",
             "privacy_disclosure_self_presentation", "compliance_exception_management",
             "authority_social_influence", "other"]
CONTEXTS = ["security", "privacy", "misinformation", "fraud_scam", "human_automation", "other_online", "offline"]

SYSTEM = f"""You extract named cognitive-bias constructs from one scientific record (title and abstract). Return JSON only.

A construct qualifies only if the text names it explicitly: a named cognitive bias, heuristic, judgment or decision effect, fallacy or illusion (e.g. "optimism bias", "authority heuristic", "illusory truth effect"), or a named principle of social influence used as a psychological mechanism (e.g. "scarcity principle", "reciprocity").
Do NOT return: generic mentions ("cognitive biases", "heuristics", "biases"); statistical or methodological biases (selection, publication, sampling, response, common-method bias); biases of algorithms, models or data; computational heuristics; personality traits or individual differences (impulsivity, need for cognition); emotions or states (fear, stress, fatigue) unless named as a bias or effect; theories and models (dual-process theory, privacy calculus, protection motivation theory); attack or persuasion techniques; generic variables (trust, risk perception, awareness).

For each construct give:
- "name": its standard name in the psychology or behavioural-economics literature, lower case (normalise spelling variants, but never merge distinct constructs);
- "span": the exact words of the title or abstract that name it, copied verbatim;
- "kind": bias | heuristic | effect | fallacy | illusion | influence_principle;
- "definition": one general sentence of at most 25 words;
- "function": the decision function it mainly affects: {" | ".join(FUNCTIONS)};
- "role": "studied" if the study measures, manipulates or models it; "mentioned" if it is only background or explanation.
Also give "human_judgment": true if the record studies or discusses human (or human-in-the-loop) judgment, belief, choice or behaviour; false if it concerns only algorithms, AI models, systems or data (including biases shown by language models).
And "context", the decision setting of the record: security (cybersecurity, phishing, social engineering, authentication, security warnings or compliance) | privacy (privacy and disclosure decisions) | misinformation (misinformation, disinformation, online deception, news credibility) | fraud_scam (scams, fraud, victimisation) | human_automation (reliance on automation, algorithms, AI or decision support, including clinical alerts) | other_online (other online, digital or technology-mediated decisions, e.g. e-commerce, social media) | offline (none of these: decisions without a digital, security, fraud or automation component).

Format: {{"human_judgment": true, "context": "...", "constructs": [{{"name": "...", "span": "...", "kind": "...", "definition": "...", "function": "...", "role": "..."}}]}}. Use an empty list when no construct qualifies."""


def user_prompt(title: str, abstract: str) -> str:
    return f"Title: {title.strip()}\nAbstract: {abstract.strip()[:3000]}"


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tiers", default="1,2,3,4", help="screening tiers to assess, e.g. 1 or 1,2")
    args = ap.parse_args()

    price = live_price_check()
    (OUT / "llm_price_check.json").write_text(json.dumps(price, indent=1))
    print("pinned endpoint:", price["pinned"])

    scr = pd.read_csv(OUT / "screening_log.csv.gz", dtype=str, keep_default_na=False)
    rec = pd.read_csv(OUT / "records.csv.gz", dtype=str, keep_default_na=False).set_index("record_id")
    todo = scr[(scr.decision == "include") & (scr.has_abstract == "True")].copy()
    todo["tier"] = todo["tier"].astype(int)
    todo = todo[todo["tier"].isin([int(t) for t in args.tiers.split(",")])]
    # Within a tier, records naming more distinct construct terms (stage 08 evidence) go first.
    todo["n_terms"] = [sum(len(v) for k, v in json.loads(e).items() if k != "context_terms") for e in todo.evidence]
    todo = todo.sort_values(["tier", "n_terms", "record_id"], ascending=[True, False, True])
    done = {r["record_id"] for r in read_jsonl(EXTRACTION) if r.get("status") == "ok"}
    todo = todo[~todo.record_id.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"to assess: {len(todo)} (already done: {len(done)})", flush=True)

    ledger = Ledger()
    client = Client(ledger, stage="extraction", max_tokens=900, stop_at=EXTRACTION_STOP_USD)
    lock = threading.Lock()

    def work(rid: str) -> dict:
        r = rec.loc[rid]
        parsed, usage, status = client.chat_json(SYSTEM, user_prompt(r["title"], r["abstract"]))
        row = {"record_id": rid, "status": status, "at": now_iso(),
               "cost_usd": float(usage.get("cost") or 0.0), "provider": usage.get("provider"),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}
        if parsed is not None:
            text_norm = norm_text(f"{r['title']} {r['abstract']}")
            row["human_judgment"] = bool(parsed.get("human_judgment", True))
            ctx = parsed.get("context")
            row["context"] = ctx if ctx in CONTEXTS else "other_online"
            row["constructs"] = verify(parsed.get("constructs"), text_norm)
        return row

    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(work, rid): rid for rid in todo.record_id}
        for fut in as_completed(futs):
            row = fut.result()
            with lock:
                append_jsonl(EXTRACTION, row)
                n += 1
                if n % 200 == 0:
                    ledger.save()
                    print(f"  {n}/{len(todo)} cost so far USD {ledger.cost:.4f}", flush=True)
            if row["status"] == "budget_stop":
                pass
    ledger.save()
    print(f"done; cumulative LLM cost USD {ledger.cost:.4f}", flush=True)
    eligibility()


def eligibility() -> None:
    scr = pd.read_csv(OUT / "screening_log.csv.gz", dtype=str, keep_default_na=False)
    passed = scr[scr.decision == "include"]
    ext = {}
    for r in read_jsonl(EXTRACTION):
        if r.get("status") == "ok" or r["record_id"] not in ext:
            ext[r["record_id"]] = r
    rows = []
    for r in passed.itertuples(index=False):
        if r.has_abstract != "True":
            rows.append({"record_id": r.record_id, "stage": "retrieval", "decision": "not_retrieved",
                         "reason": "R1 abstract not retrievable (title-only record)"})
            continue
        e = ext.get(r.record_id)
        if not e or e.get("status") != "ok":
            st = (e or {}).get("status", "not_run")
            rows.append({"record_id": r.record_id, "stage": "eligibility", "decision": "exclude",
                         "reason": f"E1 not assessed ({'cost cap reached' if st in ('budget_stop', 'not_run') else 'LLM call failed'})"})
            continue
        cons = [c for c in e.get("constructs", []) if c.get("verified")]
        if not e.get("human_judgment", True):
            reason = "E2 no human judgment or decision study"
        elif e.get("context") == "offline":
            reason = "E3 outside the review context (offline decisions only)"
        elif not cons:
            reason = "E4 no named bias construct verified in the title or abstract"
        else:
            reason = ""
        rows.append({"record_id": r.record_id, "stage": "eligibility",
                     "decision": "include" if not reason else "exclude", "reason": reason,
                     "n_constructs": len(cons), "context": e.get("context")})
    log = pd.DataFrame(rows)
    log.to_csv(OUT / "eligibility_log.csv", index=False)
    print(log.groupby(["stage", "decision", "reason"]).size().to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eligibility":
        eligibility()
    else:
        main()
