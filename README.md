# IncidentIQ — AI Incident Triage Assistant

IncidentIQ is a portfolio prototype for infrastructure incident triage. It retrieves similar synthetic incidents and relevant runbook passages using semantic embeddings (Sentence Transformers + ChromaDB), with TF-IDF lexical fallback. It returns evidence-linked category and severity hints, diagnostic checks, and an explicit human-review requirement.

> Demo only: all records are synthetic. It is not connected to monitoring, ticketing, or production systems.

## Features
- Semantic retrieval for incident descriptions and runbook passages.
- TF-IDF fallback if semantic dependencies, model initialization, or a semantic query are unavailable.
- Category and severity hints from the nearest synthetic incident; this is similarity-based retrieval, not a trained classifier.
- Evidence-linked runbook checks and human-review safeguards.
- FastAPI endpoint, CLI, synthetic data, unit tests, and GitHub Actions.
- Optional OpenAI-compatible LLM-generated triage notes grounded in retrieved runbook evidence.

## Quick start
Python 3.10+:

```bash
git clone https://github.com/OnlineAnuragMishra/IncidentIQ.git
cd IncidentIQ
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m incidentiq.cli --description "Virtual machines report intermittent storage latency"
uvicorn incidentiq.api:app --reload
```

Open `http://127.0.0.1:8000/docs` and call `POST /triage`.

## Configuration
- `RETRIEVAL_MODE=semantic` enables embeddings and ChromaDB; use `tfidf` to force lexical retrieval.
- `CHROMA_PERSIST_DIR=.chroma` sets the local persistent vector-store directory.
- `LLM_API_KEY`, `LLM_MODEL`, and `LLM_BASE_URL` configure optional OpenAI-compatible triage notes. The LLM is optional; never commit secrets.

The first semantic run may download the embedding model. If initialization fails, the application falls back to TF-IDF.

## API
Example request:

```json
{"description":"Backup jobs are failing after a network change","top_k":3}
```

The response includes similar incidents, runbook evidence, category/severity hints, and recommended checks. Similarity is not proof of root cause or calibrated confidence.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Architecture
1. Compare the incident description against the synthetic incident corpus.
2. Retrieve related runbook passages independently.
3. Prefer semantic vector retrieval when available; otherwise use TF-IDF.
4. Return supporting evidence and cautious diagnostic suggestions.
5. Require a human to validate the evidence and follow approved procedures.

## Limitations and responsible use
- The sample corpus is small and synthetic; results are not validated against a labelled production dataset.
- Category and severity are nearest-example hints, not predictions from a trained classifier.
- No root cause is confirmed and no remediation is executed.
- Never run disruptive remediation from this output. Follow approved incident and change procedures.
- Do not upload customer, personal, or proprietary logs to this public demo.

## Roadmap
Retrieval evaluation, labelled-data benchmarking, ticketing integration, access controls, and human feedback capture.
