"""
Image Search API Server

Start: python server.py
Visit: http://0.0.0.0:50001
"""
import sys
import os
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from contextlib import asynccontextmanager
from fastapi import FastAPI, Query, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import tempfile

# Global engine instances
simple_engine = None
two_stage_engine = None

IMAGE_DIR = PROJECT_ROOT / "data" / "images"


@asynccontextmanager
async def lifespan(app):
    global simple_engine, two_stage_engine

    # Load two-stage search engine (embedding + reranker)
    from src.two_stage_search import TwoStageImageSearch, TwoStageConfig
    cfg = TwoStageConfig(
        recall_top_k=10,
        rerank_top_k=10,
        use_reranker=True,
        reranker_type="qwen",
    )
    two_stage_engine = TwoStageImageSearch(search_cfg=cfg)
    two_stage_engine.initialize(load_index=True)

    # 预加载 reranker 模型，避免首次查询延迟
    if two_stage_engine.reranker is not None:
        print("预加载 Reranker 模型...")
        if hasattr(two_stage_engine.reranker, '_load_model'):
            two_stage_engine.reranker._load_model()
        elif hasattr(two_stage_engine.reranker, 'qwen_reranker'):
            # HybridReranker
            if two_stage_engine.reranker.qwen_reranker:
                two_stage_engine.reranker.qwen_reranker._load_model()
            if two_stage_engine.reranker.deepseek_reranker:
                two_stage_engine.reranker.deepseek_reranker._load_model()

    # Load single-stage search engine (shared encoder, metadata db only)
    from src.image_search import ImageSearchEngine
    simple_engine = ImageSearchEngine()
    simple_engine.initialize(load_index=True, load_ocr=False)

    print("\nServer ready! http://0.0.0.0:50001")
    yield


app = FastAPI(title="Image Search", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = PROJECT_ROOT / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/api/search")
async def search(
    q: str = Query(..., description="Search query text"),
    top_k: int = Query(20, ge=1, le=100),
    mode: str = Query("two_stage", pattern="^(simple|two_stage)$"),
):
    if mode == "two_stage":
        resp = two_stage_engine.search(query=q, rerank_top_k=top_k)
        results = []
        for r in resp.results:
            fname = Path(r.path).name
            results.append({
                "filename": fname,
                "image_url": f"/images/{fname}",
                "score": round(r.final_score, 4),
                "embedding_score": round(r.embedding_score, 4),
                "reranker_score": round(r.reranker_score, 4),
            })
        return {
            "query": resp.query,
            "results": results,
            "total": resp.final_count,
            "latency_ms": round(resp.total_latency_ms, 1),
            "stage1_ms": round(resp.stage1_latency_ms, 1),
            "stage2_ms": round(resp.stage2_latency_ms, 1),
            "mode": "two_stage",
        }
    else:
        resp = simple_engine.search(query=q, top_k=top_k, search_type="clip")
        results = []
        for r in resp.results:
            fname = Path(r.path).name
            results.append({
                "filename": fname,
                "image_url": f"/images/{fname}",
                "score": round(r.combined_score, 4),
                "embedding_score": round(r.clip_score, 4),
                "reranker_score": 0,
            })
        return {
            "query": resp.query,
            "results": results,
            "total": resp.total_found,
            "latency_ms": round(resp.latency_ms, 1),
            "stage1_ms": round(resp.latency_ms, 1),
            "stage2_ms": 0,
            "mode": "simple",
        }


@app.post("/api/search_image")
async def search_image(
    file: UploadFile = File(...),
    top_k: int = Query(20, ge=1, le=100),
    mode: str = Query("two_stage", pattern="^(simple|two_stage)$"),
):
    suffix = Path(file.filename).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        if mode == "two_stage":
            resp = two_stage_engine.search_by_image(tmp_path, rerank_top_k=top_k)
            results = []
            for r in resp.results:
                fname = Path(r.path).name
                results.append({
                    "filename": fname,
                    "image_url": f"/images/{fname}",
                    "score": round(r.final_score, 4),
                    "embedding_score": round(r.embedding_score, 4),
                    "reranker_score": round(r.reranker_score, 4),
                })
            return {
                "query": "[image]",
                "results": results,
                "total": resp.final_count,
                "latency_ms": round(resp.total_latency_ms, 1),
                "mode": "two_stage",
            }
        else:
            resp = simple_engine.search_by_image(tmp_path, top_k=top_k)
            results = []
            for r in resp.results:
                fname = Path(r.path).name
                results.append({
                    "filename": fname,
                    "image_url": f"/images/{fname}",
                    "score": round(r.combined_score, 4),
                    "embedding_score": round(r.clip_score, 4),
                    "reranker_score": 0,
                })
            return {
                "query": "[image]",
                "results": results,
                "total": resp.total_found,
                "latency_ms": round(resp.latency_ms, 1),
                "mode": "simple",
            }
    finally:
        os.unlink(tmp_path)


@app.get("/images/{filename}")
async def get_image(filename: str):
    # Prevent path traversal
    safe_name = Path(filename).name
    file_path = IMAGE_DIR / safe_name
    if not file_path.exists():
        return {"error": "not found"}, 404
    return FileResponse(file_path)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=50001)
