import json, logging
from datetime import datetime
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, make_asgi_app
from sentinel.core import load, score, TYPES, MERCHANTS, COUNTRIES

app = FastAPI(title="SentinelGuard")
app.mount("/metrics", make_asgi_app())
DECISIONS = Counter("sentinel_decisions_total", "Decisions", ["decision"])
LATENCY = Histogram("sentinel_latency_seconds", "Scoring time", buckets=(.01, .025, .05, .1, .25, 1))
bundle = load()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("predictions")

class Txn(BaseModel):
    amount: float = Field(gt=0)
    timestamp: datetime
    type: Literal[tuple(TYPES)]
    merchant_category: Literal[tuple(MERCHANTS)]
    country: Literal[tuple(COUNTRIES)]
    device_risk: float = Field(ge=0, le=1)
    ip_risk: float = Field(ge=0, le=1)

@app.get("/health")
def health():
    return {"status": "ok", "model": bundle["metrics"]["model"]}

@app.post("/score")
def score_one(txn: Txn, explain: bool = False):
    with LATENCY.time():
        result = score(bundle, txn.model_dump(), why=explain)
    DECISIONS.labels(result["decision"]).inc()
    log.info(json.dumps({k: result[k] for k in ("decision", "fraud_probability", "latency_ms")}))
    return result
