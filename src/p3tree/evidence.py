"""Mechanical evidence eligibility, independent of state-reference annotations."""
from datetime import date


def eligible_facts(facts, event_id, node, observed_date, as_of=None):
    """Require an operational record about the requested event/node and date.

    Passing this check does not prove spatial scope or semantic entailment.
    Historical mode additionally requires a verified publication date, so a
    retrospective reconstruction cannot silently become an as-of prediction.
    """
    day=date.fromisoformat(observed_date)
    cutoff=date.fromisoformat(as_of) if as_of else None
    accepted,rejected=[],[]
    for fact in facts:
        reasons=[]
        if fact["event_id"]!=event_id:reasons.append("other_event")
        if fact["node"]!=node:reasons.append("other_node")
        if fact["evidence_kind"]!="observed":reasons.append("not_operational_observation")
        start=date.fromisoformat(fact["observed_date"])
        end=date.fromisoformat(fact.get("valid_until",fact["observed_date"]))
        if end<start:raise ValueError("Invalid observation interval")
        if not start<=day<=end:reasons.append("outside_observation_interval")
        if cutoff:
            pub=fact.get("verified_publication_date")
            if not pub or date.fromisoformat(pub)>cutoff:
                reasons.append("unavailable_at_cutoff")
        if reasons:rejected.append({"fact_id":fact["id"],"reasons":reasons})
        else:accepted.append(fact)
    return accepted,rejected
