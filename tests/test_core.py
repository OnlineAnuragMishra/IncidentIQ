import unittest
from incidentiq.core import triage

class TriageTests(unittest.TestCase):
    def test_storage_incident_retrieves_storage_evidence(self):
        result = triage("VM datastore disk latency increased after storage pool expansion")
        self.assertEqual(result["suggested_category"], "Storage")
        self.assertTrue(result["similar_incidents"])
        self.assertTrue(result["runbook_evidence"])
        self.assertTrue(result["human_review_required"])

    def test_empty_description_rejected(self):
        with self.assertRaises(ValueError):
            triage("   ")

    def test_top_k_is_bounded(self):
        result = triage("backup network repository", top_k=100)
        self.assertLessEqual(len(result["similar_incidents"]), 6)

if __name__ == "__main__":
    unittest.main()
