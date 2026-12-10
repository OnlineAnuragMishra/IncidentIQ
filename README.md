# IncidentIQ — AI Incident Triage Assistant

IncidentIQ is a portfolio prototype for triaging infrastructure incidents using a small, transparent retrieval baseline. It compares an incoming incident description with a synthetic incident knowledge base using TF-IDF and cosine similarity, retrieves related runbook guidance, and returns evidence-linked hypotheses and human-reviewed next steps.

> Demo only: all records are synthetic. This is not connected to monitoring, ticketing, or production systems.

## Features
- Similar-incident retrieval using scikit-learn TF-IDF.
- Category and severity hints from retrieved examples (not a trained production classifier).
- Runbook retrieval with source IDs and similarity scores.
- Evidence-linked response with an explicit human-review warning.
- FastAPI endpoint and CLI.
- Unit tests using synthetic data.

## Quick start
Python 3.10+:
```bash
git clone https://github.com/OnlineAnuragMishra/IncidentIQ.git
cd IncidentIQ
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m incidentiq.cli --description "Virtual machines report intermittent storage latency"
uvicorn incidentiq.api:app --reload
```
Open `http://127.0.0.1:8000/docs` and call `POST /triage`.

## API
```json
{"description":"Backup jobs are failing after a network change","top_k":3}
```
Response includes retrieved incidents, related runbook passages, likely category/severity hints, and next checks. Similarity is not proof of root cause.

## Tests
```bash
python -m unittest discover -s tests -v
```

## Architecture
1. Normalize the incident description.
2. Vectorize it with the synthetic incident corpus using TF-IDF.
3. Rank similar historical examples by cosine similarity.
4. Retrieve relevant runbook guidance independently.
5. Present evidence and safe diagnostic checks; require a human to validate.

## Limitations and responsible use
- TF-IDF is lexical retrieval, not semantic embeddings or a trained classifier.
- Similarity-based labels are suggestions, not predictions with calibrated confidence.
- The sample set is tiny and synthetic; no operational root cause is established.
- Never run disruptive remediation from this output. Follow approved change and incident procedures.
- Do not upload customer, personal, or proprietary logs to this public demo.

## Roadmap
Semantic embeddings, evaluation against a labelled dataset, ticketing integration, access controls, and human feedback capture.
