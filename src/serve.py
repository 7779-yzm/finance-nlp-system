"""FastAPI 服务：双任务分派接口。

启动：
    uvicorn src.serve:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import DEMO_DIR, MODEL_DIR, REPORT_DIR, load_json, rules_spec, taxonomy
from .pipeline import ComplaintPipeline

app = FastAPI(title="金融消费者投诉分类与风险分级", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    customer_age: int | None = Field(default=None, ge=0, le=120)
    history_repeat: int = Field(default=0, ge=0, le=100)
    customer_id: str | None = None


class BatchRequest(BaseModel):
    items: list[PredictRequest] = Field(..., max_length=200)


@lru_cache(maxsize=1)
def get_pipeline() -> ComplaintPipeline:
    return ComplaintPipeline()


@app.get("/")
def index():
    path = DEMO_DIR / "index.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="演示页尚未导出，请先执行 python -m src.export_demo")
    return FileResponse(path)


@app.get("/api/health")
def health():
    pipeline = get_pipeline()
    return {"status": "ok", "model": "dual_head_linear", "lines": len(pipeline.line_clf.classes_)}


@app.get("/api/metrics")
def metrics():
    try:
        return load_json(REPORT_DIR / "evaluation.json")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="尚未生成评测报告，请先执行 python -m src.evaluate")


@app.get("/api/taxonomy")
def get_taxonomy():
    return {"taxonomy": taxonomy(), "routing": rules_spec().get("routing", {})}


@app.post("/api/predict")
def predict(req: PredictRequest):
    pipeline = get_pipeline()
    result = pipeline.predict(req.text, {"customer_age": req.customer_age,
                                         "history_repeat": req.history_repeat})
    return {"result": result, "model": "dual_head_linear", "version": "1.0.0"}


@app.post("/api/predict/batch")
def predict_batch(req: BatchRequest):
    pipeline = get_pipeline()
    results = [
        pipeline.predict(item.text, {"customer_age": item.customer_age,
                                     "history_repeat": item.history_repeat})
        for item in req.items
    ]
    return {"results": results, "count": len(results)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
