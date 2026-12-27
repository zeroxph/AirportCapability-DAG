"""Exact small-DAG service constraints, retaining direct/derived disagreement."""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path

UNKNOWN = frozenset((0, 1, 2))


def states(values):
    result = frozenset(values)
    if not result or any(type(x) is not int or x not in UNKNOWN for x in result):
        raise ValueError(f"Invalid ordinal states: {values!r}")
    return result


def direction(before, after):
    before, after = states(before), states(after)
    differences = {b - a for a in before for b in after}
    if min(differences) > 0:
        return "restored"
    if max(differences) < 0:
        return "declined"
    if len(before) == len(after) == 1 and before == after:
        return "stable"
    return "undetermined"


def evaluate(graph, observations, assignment_limit=100000):
    """Enumerate unique exogenous node assignments, preserving shared identity.

    Internal direct observations are audited after propagation, and never silently
    substituted for child evidence. Structural groupings are exogenous unknowns.
    No probabilistic or numerical capacity interpretation is implied.
    """
    nodes = {row["id"]: row for row in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]):
        raise ValueError("Duplicate node ID")
    if type(assignment_limit) is not int or assignment_limit < 1:
        raise ValueError("Invalid assignment limit")
    order, visiting, done = [], set(), set()

    def visit(key):
        if key not in nodes:
            raise ValueError(f"Missing node: {key}")
        if key in visiting:
            raise ValueError("Cyclic graph")
        if key in done:
            return
        visiting.add(key)
        node = nodes[key]
        op = node.get("op", "LEAF")
        if op not in ("LEAF", "AND", "OR", "GROUP"):
            raise ValueError(f"Invalid operation: {op}")
        children = node.get("children", [])
        if op in ("AND", "OR", "GROUP") and not children:
            raise ValueError("Internal node needs children")
        if op == "LEAF" and children:
            raise ValueError("Leaf cannot have children")
        if op in ("AND", "OR") and type(node.get("confirmed")) is not bool:
            raise ValueError("AND/OR requires explicit boolean confirmation")
        if op in ("AND", "OR") and node["confirmed"] and not node.get("relation_source"):
            raise ValueError("Confirmed dependency needs a relation source")
        for child in children:
            visit(child)
        visiting.remove(key)
        done.add(key)
        order.append(key)

    for key in nodes:
        visit(key)
    for key, obs in observations.items():
        if key not in nodes:
            raise ValueError(f"Unknown observation node: {key}")
        states(obs["states"])
        if not obs.get("evidence_ids"):
            raise ValueError("Direct state needs evidence IDs")
    exogenous = [key for key in order if nodes[key].get("op", "LEAF") == "LEAF"
                 or nodes[key].get("op") == "GROUP" or not nodes[key].get("confirmed", False)]
    domains = []
    for key in exogenous:
        # Unconfirmed group membership never turns observations into dependencies.
        obs = observations.get(key) if nodes[key].get("op", "LEAF") == "LEAF" else None
        domains.append(sorted(states(obs["states"]) if obs else UNKNOWN))
    count = math.prod(map(len, domains))
    if count > assignment_limit:
        raise ValueError(f"Exact assignment limit exceeded: {count}>{assignment_limit}")
    allowed = {key: set() for key in nodes}
    for assignment in itertools.product(*domains):
        values = dict(zip(exogenous, assignment))
        for key in order:
            if key not in values:
                row = nodes[key]
                function = min if row["op"] == "AND" else max
                values[key] = function(values[ch] for ch in row["children"])
            allowed[key].add(values[key])
    evidence = {}
    result = {}
    for key in order:
        row, obs = nodes[key], observations.get(key)
        direct = states(obs["states"]) if obs else None
        derived = allowed[key]
        active = row.get("op") in ("AND", "OR") and row.get("confirmed") is True
        ids = set(obs.get("evidence_ids", [])) if obs else set()
        if active:
            ids.update(e for child in row["children"] for e in evidence[child])
        evidence[key] = sorted(ids)
        conflict = bool(active and direct is not None and direct.isdisjoint(derived))
        result[key] = {
            "derived_states": sorted(derived),
            "direct_states": sorted(direct) if direct is not None else None,
            "conflict": conflict,
            "evidence_ids": evidence[key],
            "dependency_active": active,
            "relation_source": row.get("relation_source"),
        }
    return {"assignment_count": count, "nodes": result}


def evaluate_bidirectional(graph, observations, assignment_limit=100000):
    """Exact joint constraint filtering; input observations must be eligible.

    AND=min and OR=max apply only to confirmed dependencies. LEAF, GROUP and
    unconfirmed internal nodes are independent exogenous variables. Observed
    leaves restrict their initial domains; ALL observations (including internal
    and exogenous group observations) also filter complete joint assignments.
    Marginal sets do not encode independence between nodes or between dates.

    A conflict returns empty feasible sets, never a replacement for the source
    observations. conflict_observation_nodes is the entire inconsistent set,
    not a claim to identify a minimal unsatisfiable core or a faulty source.
    The assignment limit is an exactness guard: exceeding it raises, never
    truncates enumeration or returns approximate sets.
    """
    bottom = evaluate(graph, observations, assignment_limit)
    nodes = {row["id"]: row for row in graph["nodes"]}
    order = list(bottom["nodes"])
    exogenous = [key for key in order if not bottom["nodes"][key]["dependency_active"]]
    domains = [sorted(states(observations[key]["states"]))
               if nodes[key].get("op", "LEAF") == "LEAF" and key in observations
               else sorted(UNKNOWN) for key in exogenous]
    constraints = {key: states(obs["states"]) for key, obs in observations.items()}
    allowed = {key: set() for key in nodes}
    rejections = {key: 0 for key in constraints}
    feasible = 0
    for assignment in itertools.product(*domains):
        values = dict(zip(exogenous, assignment))
        for key in order:
            if key not in values:
                row = nodes[key]
                operation = min if row["op"] == "AND" else max
                values[key] = operation(values[ch] for ch in row["children"])
        failed = [key for key, domain in constraints.items() if values[key] not in domain]
        for key in failed:
            rejections[key] += 1
        if failed:
            continue
        feasible += 1
        for key, value in values.items():
            allowed[key].add(value)
    conflict = feasible == 0
    result = {}
    for key, row in bottom["nodes"].items():
        result[key] = {
            **row,
            "bottom_up_states": row["derived_states"],
            "bidirectional_states": sorted(allowed[key]),
            "removed_states": sorted(set(row["derived_states"]) - allowed[key]),
            "narrowed": not conflict and allowed[key] < set(row["derived_states"]),
        }
    return {
        "assignment_count": bottom["assignment_count"],
        "feasible_assignment_count": feasible,
        "global_conflict": conflict,
        "conflict_observation_nodes": sorted(constraints) if conflict else [],
        "conflict_set_is_minimal": False if conflict else None,
        "observations": {key: {**obs, "states": sorted(constraints[key])}
                         for key, obs in observations.items()},
        "constraint_rejection_counts": rejections,
        "narrowed_nodes": [key for key in order if result[key]["narrowed"]],
        "nodes": result,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = evaluate(payload["graph"], payload["observations"])
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
