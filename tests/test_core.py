import os
import unittest
from unittest.mock import patch

from incidentiq.core import clear_index_cache, triage


class TriageTests(unittest.TestCase):
    def setUp(self):
        self.mode = patch.dict(os.environ, {
            "RETRIEVAL_MODE": "tfidf",
            "CHROMA_PERSIST_DIR": ".test-chroma",
        })
        self.mode.start()
        clear_index_cache()

    def tearDown(self):
        clear_index_cache()
        self.mode.stop()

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
        self.assertLessEqual(len(result["runbook_evidence"]), 3)

    def test_semantic_results_are_used_when_available(self):
        class FakeSemanticIndex:
            def __init__(self, records, collection_name, persist_dir=".chroma"):
                self.records = records
            def search(self, query, top_k=3):
                source = self.records[0][1]
                return [{"source": source, "score": 0.93}]

        with patch.dict(os.environ, {"RETRIEVAL_MODE": "semantic"}):
            with patch("incidentiq.core.SemanticIndex", FakeSemanticIndex):
                clear_index_cache()
                result = triage("storage latency")
        self.assertEqual(result["similar_incidents"][0]["id"], "INC-001")
        self.assertAlmostEqual(result["similar_incidents"][0]["similarity"], 0.93)

    def test_semantic_search_failure_uses_tfidf_fallback(self):
        class BrokenSemanticIndex:
            def __init__(self, records, collection_name, persist_dir=".chroma"):
                pass
            def search(self, query, top_k=3):
                raise RuntimeError("simulated vector store failure")

        with patch.dict(os.environ, {"RETRIEVAL_MODE": "semantic"}):
            with patch("incidentiq.core.SemanticIndex", BrokenSemanticIndex):
                clear_index_cache()
                result = triage("VM datastore disk latency after storage pool expansion")
        self.assertEqual(result["suggested_category"], "Storage")
        self.assertTrue(result["similar_incidents"])

    def test_invalid_top_k_rejected(self):
        with self.assertRaises(ValueError):
            triage("backup failure", top_k=0)


if __name__ == "__main__":
    unittest.main()
