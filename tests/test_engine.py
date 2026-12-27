import unittest
from p3tree.engine import evaluate, direction


def leaf(key):
    return {"id": key}


def gate(key, op, children, confirmed=True):
    return dict(id=key, op=op, children=children, confirmed=confirmed,
                relation_source="synthetic engineering fixture")


def obs(value):
    return {"states": value, "evidence_ids": ["fixture"]}


class TreeTests(unittest.TestCase):
    def test_unknown_and_zero(self):
        g = {"nodes": [leaf("a"), leaf("b"), gate("p", "AND", ["a", "b"])]}
        self.assertEqual(evaluate(g, {"a": obs([0])})["nodes"]["p"]["derived_states"], [0])
        self.assertEqual(evaluate(g, {"a": obs([2])})["nodes"]["p"]["derived_states"], [0, 1, 2])

    def test_redundant_path(self):
        g = {"nodes": [leaf("a"), leaf("b"), gate("p", "OR", ["a", "b"])]}
        self.assertEqual(evaluate(g, {"a": obs([2])})["nodes"]["p"]["derived_states"], [2])

    def test_shared_identity(self):
        # Both copies of x must use the same world assignment.
        g = {"nodes": [leaf("x"), gate("a", "AND", ["x", "x"]),
                       gate("b", "OR", ["a", "x"])]}
        r = evaluate(g, {})
        self.assertEqual(r["assignment_count"], 3)
        self.assertEqual(r["nodes"]["b"]["derived_states"], [0, 1, 2])

    def test_unconfirmed(self):
        g = {"nodes": [leaf("a"), gate("p", "AND", ["a"], False)]}
        self.assertEqual(evaluate(g, {"a": obs([0])})["nodes"]["p"]["derived_states"], [0, 1, 2])

    def test_direct_conflict_preserved(self):
        g = {"nodes": [leaf("a"), gate("p", "AND", ["a"])]}
        r = evaluate(g, {"a": obs([0]), "p": obs([2])})["nodes"]["p"]
        self.assertTrue(r["conflict"])
        self.assertEqual(r["direct_states"], [2])
        self.assertEqual(r["derived_states"], [0])

    def test_cycle_missing_duplicate(self):
        for nodes in ([gate("a", "AND", ["a"])], [gate("a", "AND", ["missing"])],
                      [leaf("a"), leaf("a")]):
            with self.assertRaises(ValueError):
                evaluate({"nodes": nodes}, {})

    def test_invalid_and_bounded(self):
        for value in ([], [3], [True], [1.0]):
            with self.assertRaises(ValueError):
                evaluate({"nodes": [leaf("a")]}, {"a": obs(value)})
        with self.assertRaises(ValueError):
            evaluate({"nodes": [leaf("a"), leaf("b")]}, {}, assignment_limit=8)

    def test_temporal(self):
        self.assertEqual(direction([0], [1, 2]), "restored")
        self.assertEqual(direction([2], [0, 1]), "declined")
        self.assertEqual(direction([1], [1]), "stable")
        self.assertEqual(direction([0, 1], [1, 2]), "undetermined")
        self.assertEqual(direction([0, 1, 2], [0, 1, 2]), "undetermined")


if __name__ == "__main__":
    unittest.main()
