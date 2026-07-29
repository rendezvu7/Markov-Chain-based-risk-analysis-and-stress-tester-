# backend/app.py
import json
import os
import threading
from fastapi import FastAPI, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.pipeline import refresh_all_results, scheduler, process_new_ticker, RESULTS_PATH

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("outputs/graph_results", exist_ok=True)  
app.mount("/graph_results", StaticFiles(directory="outputs/graph_results"), name="graph_results")

class AssetRequest(BaseModel):
    ticker: str
    note: str = ""

@app.get("/api/results")
def get_results():
    if not os.path.exists(RESULTS_PATH):
        return {"status": "pending", "message": "Initial computation still running, try again shortly."}
    with open(RESULTS_PATH) as f:
        return json.load(f)

@app.post("/api/request-asset")
def request_asset(req: AssetRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(process_new_ticker, req.ticker, req.note)
    return {"status": "queued", "ticker": req.ticker}

@app.on_event("startup")
def start_background_jobs():
    threading.Thread(target=refresh_all_results, daemon=True).start()  
    threading.Thread(target=scheduler, daemon=True).start()             
