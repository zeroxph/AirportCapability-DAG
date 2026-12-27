import unittest
from p3tree.evidence import eligible_facts


def fact(**kwargs):
    return dict(id="F1",event_id="E1",node="power",observed_date="2024-10-21",
                evidence_kind="observed",**kwargs)


class EvidenceTests(unittest.TestCase):
    def test_exact_observation_not_carried_forward(self):
        f=fact()
        self.assertEqual(len(eligible_facts([f],"E1","power","2024-10-21")[0]),1)
        self.assertEqual(len(eligible_facts([f],"E1","power","2024-10-22")[0]),0)

    def test_plan_physical_and_other_event(self):
        for key,value in [("evidence_kind","planned"),("evidence_kind","physical"),
                          ("event_id","other"),("node","communication")]:
            f=fact();f[key]=value
            self.assertEqual(eligible_facts([f],"E1","power","2024-10-21")[0],[])

    def test_publication_cutoff(self):
        f=fact(verified_publication_date="2025-01-01")
        self.assertEqual(eligible_facts([f],"E1","power","2024-10-21",as_of="2024-10-21")[0],[])
        self.assertEqual(len(eligible_facts([f],"E1","power","2024-10-21")[0]),1)


if __name__=="__main__":unittest.main()
