import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI
from incidentiq.core import triage
load_dotenv()
app=FastAPI(title="IncidentIQ API",version="0.2.0",description="Hybrid semantic incident triage over synthetic data.")
class TriageRequest(BaseModel):
 description:str=Field(min_length=5,max_length=4000)
 top_k:int=Field(default=3,ge=1,le=6)
@app.get("/health")
def health():return {"status":"ok"}
@app.post("/triage")
def triage_incident(request:TriageRequest):
 try:result=triage(request.description,request.top_k)
 except ValueError as exc:raise HTTPException(status_code=400,detail=str(exc)) from exc
 if os.getenv("LLM_API_KEY") and result["runbook_evidence"]:
  try:
   client=OpenAI(api_key=os.environ["LLM_API_KEY"],base_url=os.getenv("LLM_BASE_URL") or None)
   evidence="\n".join(x["text"] for x in result["runbook_evidence"])
   answer=client.chat.completions.create(model=os.getenv("LLM_MODEL","gpt-4o-mini"),temperature=0,
    messages=[{"role":"system","content":"You are an incident triage assistant. Use only supplied synthetic incident and runbook evidence. Do not claim a confirmed root cause or recommend disruptive remediation. Provide concise hypotheses and safe checks."},
    {"role":"user","content":f"Incident: {request.description}\nEvidence:\n{evidence}"}])
   result["llm_triage_notes"]=answer.choices[0].message.content
  except Exception as exc:result["llm_warning"]=f"LLM unavailable ({type(exc).__name__}); retrieval output retained."
 return result
