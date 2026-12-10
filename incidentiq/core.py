"""Hybrid semantic and lexical incident/runbook retrieval over synthetic examples."""
from __future__ import annotations

from functools import lru_cache
from typing import Any
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .semantic import SemanticIndex


INCIDENTS = [
    {"id": "INC-001", "category": "Storage", "severity": "High", "description": "Virtual machines show elevated disk latency and datastore response time after storage pool expansion.", "resolution": "Check pool capacity, drive health, controller events, and workload distribution."},
    {"id": "INC-002", "category": "Backup", "severity": "Medium", "description": "Scheduled backup jobs fail because the backup proxy cannot reach the repository over the network.", "resolution": "Verify routing, DNS, firewall rules, repository availability, and proxy connectivity."},
    {"id": "INC-003", "category": "Network", "severity": "High", "description": "Application servers lose connectivity after a VLAN trunk or switch configuration change.", "resolution": "Compare the approved change, VLAN tagging, trunk allowed list, and port status; escalate before rollback."},
    {"id": "INC-004", "category": "Virtualization", "severity": "Medium", "description": "VM provisioning is slow and hosts report high memory contention.", "resolution": "Review host memory pressure, reservations, overcommitment, and recent placement changes."},
    {"id": "INC-005", "category": "Storage", "severity": "Medium", "description": "Replication lag increases between primary and secondary storage systems.", "resolution": "Check link utilization, replication queue, target health, and recent bandwidth changes."},
    {"id": "INC-006", "category": "Compute", "severity": "High", "description": "GPU workload nodes become unavailable after a driver or firmware maintenance window.", "resolution": "Check node health, driver compatibility, maintenance records, and cluster scheduler events."},
]

RUNBOOKS = [
    {"id": "RB-STORAGE-01", "topic": "Storage latency", "text": "For storage latency, inspect array health and alerts, pool utilization, drive status, controller events, host multipathing, and workload changes. Compare metrics before and after the incident window."},
    {"id": "RB-BACKUP-01", "topic": "Backup connectivity", "text": "For backup connectivity failures, validate DNS resolution, routes, firewall policy, proxy service health, repository capacity, and a controlled connectivity test. Confirm the approved network change record."},
    {"id": "RB-NETWORK-01", "topic": "Network change validation", "text": "For connectivity after a network change, compare running configuration with the approved change, check VLAN membership and trunk allow-lists, inspect interface errors, and engage the network owner. Follow the rollback approval process."},
    {"id": "RB-VIRTUAL-01", "topic": "Virtualization capacity", "text": "For VM performance issues, review host CPU and memory contention, reservations, datastore latency, placement events, and recent capacity changes."},
    {"id": "RB-COMPUTE-01", "topic": "GPU node health", "text": "For accelerator node issues, review hardware health, driver and firmware compatibility, scheduler events, and maintenance logs. Validate compatibility against vendor documentation."},
]


class SearchIndex:
    def __init__(self, records, field, collection, retrieval_mode="semantic", persist_dir=".chroma"):
        if not records:
            raise ValueError("SearchIndex requires at least one record.")
        self.records = records
        self.field = field
        self.semantic = None
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([record[field] for record in records])
        if retrieval_mode == "semantic":
            try:
                self.semantic = SemanticIndex(
                    [(record[field], record.get("id", str(i)), i) for i, record in enumerate(records)],
                    collection,
                    persist_dir=persist_dir,
                )
            except Exception:
                self.semantic = None

    def search(self, query: str, top_k: int = 3):
        if not query.strip() or top_k < 1:
            return []
        if self.semantic:
            try:
                found = self.semantic.search(query, top_k)
                by_id = {str(record.get("id", i)): record for i, record in enumerate(self.records)}
                semantic_results = [
                    {**by_id[item["source"]], "similarity": float(item["score"])}
                    for item in found if item["source"] in by_id
                ]
                if semantic_results:
                    return semantic_results
            except Exception:
                pass
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        order = np.argsort(scores)[::-1][:min(top_k, len(self.records))]
        return [
            {**self.records[int(i)], "similarity": round(float(scores[i]), 4)}
            for i in order if scores[i] > 0
        ]


@lru_cache(maxsize=4)
def _get_search_indexes(retrieval_mode: str, persist_dir: str):
    """Create the two indexes lazily and reuse them for the selected configuration."""
    incidents = SearchIndex(INCIDENTS, "description", "incidentiq_incidents", retrieval_mode, persist_dir)
    runbooks = SearchIndex(RUNBOOKS, "text", "incidentiq_runbooks", retrieval_mode, persist_dir)
    return incidents, runbooks


def clear_index_cache() -> None:
    """Clear cached indexes after changing the synthetic corpus or retrieval settings."""
    _get_search_indexes.cache_clear()


def triage(description: str, top_k: int = 3) -> dict[str, Any]:
    if not description.strip():
        raise ValueError("Incident description must not be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    mode = os.getenv("RETRIEVAL_MODE", "semantic").lower()
    if mode not in {"semantic", "tfidf"}:
        mode = "tfidf"
    incidents, runbooks = _get_search_indexes(mode, os.getenv("CHROMA_PERSIST_DIR", ".chroma"))
    matches = incidents.search(description, min(top_k, 6))
    guidance = runbooks.search(description, min(top_k, 3))
    return {
        "incident_summary": description.strip(),
        "suggested_category": matches[0]["category"] if matches else "Unclassified",
        "severity_hint": matches[0]["severity"] if matches else "Unknown",
        "similar_incidents": matches,
        "runbook_evidence": guidance,
        "recommended_checks": [item["text"] for item in guidance],
        "human_review_required": True,
        "disclaimer": "Similarity-based suggestions only. Validate evidence and follow approved incident/change procedures; no root cause is confirmed.",
    }
