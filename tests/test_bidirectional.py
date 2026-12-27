import copy
import unittest
from p3tree.engine import evaluate, evaluate_bidirectional, direction


def leaf(key):
    return {"id": key}


def gate(key, op, children, confirmed=True):
    return dict(id=key, op=op, children=children, confirmed=confirmed,
                relation_source="synthetic test dependency, not empirical evidence")


def obs(values):
    return {"states": values, "evidence_ids": ["synthetic fixture"]}


class BidirectionalTests(unittest.TestCase):
    def graph(self, op="AND"):
        return {"nodes": [leaf("a"), leaf("b"), gate("p", op, ["a", "b"])]}

    def test_bottom_up_zero(self):
        r = evaluate_bidirectional(self.graph(), {"a": obs([0])})
        self.assertEqual(r["nodes"]["p"]["bidirectional_states"], [0])
        self.assertEqual(r["feasible_assignment_count"], 3)

    def test_top_down_and_one_does_not_force_all_children_one(self):
        for parent in ([1], [1, 2]):
            r = evaluate_bidirectional(self.graph(), {"p": obs(parent)})
            for child in ("a", "b"):
                self.assertEqual(r["nodes"][child]["bidirectional_states"], [1, 2])
                self.assertEqual(r["nodes"][child]["bottom_up_states"], [0, 1, 2])
        self.assertEqual(evaluate_bidirectional(self.graph(), {"p": obs([1])})[
            "feasible_assignment_count"], 3)

    def test_and_sibling_two_forces_one(self):
        r = evaluate_bidirectional(self.graph(), {"p": obs([1]), "b": obs([2])})
        self.assertEqual(r["nodes"]["a"]["bidirectional_states"], [1])

    def test_and_two(self):
        r = evaluate_bidirectional(self.graph(), {"p": obs([2])})
        self.assertEqual(r["nodes"]["a"]["bidirectional_states"], [2])

    def test_or_alternatives(self):
        r = evaluate_bidirectional(self.graph("OR"), {"p": obs([1])})
        self.assertEqual(r["nodes"]["a"]["bidirectional_states"], [0, 1])
        r = evaluate_bidirectional(self.graph("OR"), {"p": obs([1]), "b": obs([0])})
        self.assertEqual(r["nodes"]["a"]["bidirectional_states"], [1])

    def test_or_active_branch_does_not_bound_unknown_alternative(self):
        r = evaluate_bidirectional(self.graph("OR"), {"a": obs([1])})
        self.assertEqual(r["nodes"]["p"]["bidirectional_states"], [1, 2])

    def test_shared_dag_joint_conflict_not_visible_in_marginals(self):
        g = {"nodes": [leaf("a"), leaf("b"), gate("lo", "AND", ["a", "b"]),
                       gate("hi", "OR", ["a", "b"])]}
        observations = {"lo": obs([2]), "hi": obs([1])}
        self.assertFalse(any(v["conflict"] for v in evaluate(g, observations)["nodes"].values()))
        r = evaluate_bidirectional(g, observations)
        self.assertTrue(r["global_conflict"])
        self.assertEqual(r["conflict_observation_nodes"], ["hi", "lo"])
        self.assertEqual(r["nodes"]["a"]["bidirectional_states"], [])
        self.assertEqual(r["nodes"]["lo"]["direct_states"], [2])
        self.assertFalse(r["nodes"]["a"]["narrowed"])

    def test_shared_dag_couples_branches(self):
        g = {"nodes": [leaf("x"), leaf("y"), leaf("z"),
                       gate("p", "AND", ["x", "y"]), gate("q", "OR", ["x", "z"])]}
        r = evaluate_bidirectional(g, {"p": obs([2])})
        self.assertEqual(r["assignment_count"], 27)
        self.assertEqual(r["nodes"]["q"]["bidirectional_states"], [2])

    def test_leaf_parent_conflict(self):
        r = evaluate_bidirectional(self.graph(), {"a": obs([0]), "p": obs([1, 2])})
        self.assertTrue(r["global_conflict"])
        self.assertEqual(r["nodes"]["a"]["direct_states"], [0])
        self.assertEqual(r["nodes"]["p"]["bottom_up_states"], [0])

    def test_group_and_unconfirmed_are_exogenous(self):
        for op, confirmed in (("GROUP", True), ("AND", False)):
            g = {"nodes": [leaf("a"), gate("p", op, ["a"], confirmed)]}
            r = evaluate_bidirectional(g, {"p": obs([2]), "a": obs([0])})
            self.assertFalse(r["global_conflict"])
            self.assertEqual(r["nodes"]["a"]["bidirectional_states"], [0])
            self.assertEqual(r["nodes"]["p"]["bidirectional_states"], [2])

    def test_direction_change(self):
        r = evaluate_bidirectional(self.graph(), {"p": obs([1])})["nodes"]["a"]
        self.assertEqual(direction([0], r["bottom_up_states"]), "undetermined")
        self.assertEqual(direction([0], r["bidirectional_states"]), "restored")

    def test_validation_and_limit(self):
        with self.assertRaises(ValueError):
            evaluate_bidirectional(self.graph(), {}, 8)
        with self.assertRaises(ValueError):
            evaluate_bidirectional(self.graph(), {"missing": obs([1])})
        with self.assertRaises(ValueError):
            evaluate_bidirectional(self.graph(), {"p": {"states": [1]}})
        self.assertEqual(evaluate_bidirectional(self.graph(), {"a": obs([0])}, 3)["assignment_count"], 3)

    def test_no_mutation_and_compatibility(self):
        g, o = self.graph(), {"p": obs([1])}
        saved = copy.deepcopy((g, o))
        before = evaluate(g, o)
        r = evaluate_bidirectional(g, o)
        self.assertEqual((g, o), saved)
        self.assertEqual(evaluate(g, o), before)
        for key in before["nodes"]:
            self.assertEqual(r["nodes"][key]["bottom_up_states"], before["nodes"][key]["derived_states"])


if __name__ == "__main__":
    unittest.main()
