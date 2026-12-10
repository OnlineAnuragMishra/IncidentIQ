from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from incidentiq.core import triage

app = FastAPI(title="IncidentIQ API", version="0.1.0", description="Synthetic-data incident triage demo.")

class TriageRequest(BaseModel):
    description: str = Field(min_length=5, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=6)

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/triage")
def triage_incident(request: TriageRequest):
    try:
        return triage(request.description, request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
