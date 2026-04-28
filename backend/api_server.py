"""
FastAPI web server for chatbot controller
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from config import API_CONFIG, DATA_PATHS
from main import ChatbotController


# systemd journald가 stdout을 받으니 별도 핸들러는 불필요. 레벨/형식만 정렬.
logging.basicConfig(
    level=os.environ.get('CHATBOT_LOG_LEVEL', 'INFO').upper(),
    format='%(asctime)s %(levelname)s %(name)s: %(message)s',
)
logger = logging.getLogger('chatbot.api')


# GPU toggle: env var CHATBOT_USE_GPU=1|0 (default: 1 if CUDA available)
def _resolve_use_gpu() -> bool:
    raw = os.environ.get('CHATBOT_USE_GPU')
    if raw is not None:
        return raw.strip() not in ('0', 'false', 'False', '')
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# Module-level singleton, populated in lifespan startup so reload doesn't
# re-instantiate the GPU pipeline on every code change.
controller: Optional[ChatbotController] = None

# Single-slot semaphore: serialize GPU work so concurrent SD/LM calls
# don't race on VRAM and OOM the device.
gpu_lock = asyncio.Semaphore(1)


def _resolve_eager_load() -> bool:
    """CHATBOT_EAGER_LOAD=1 forces all heavy models to load at startup."""
    raw = os.environ.get('CHATBOT_EAGER_LOAD', '0')
    return raw.strip() in ('1', 'true', 'True')


def _cleanup_old_images(max_age_days: int = 7) -> int:
    """Drop generated images older than max_age_days; returns count removed."""
    base = Path(DATA_PATHS['generated_images'])
    if not base.is_dir():
        return 0
    import time
    threshold = time.time() - max_age_days * 86400
    removed = 0
    for p in base.iterdir():
        try:
            if p.is_file() and p.stat().st_mtime < threshold:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed


@asynccontextmanager
async def lifespan(app: FastAPI):
    global controller
    controller = ChatbotController(use_gpu=_resolve_use_gpu())

    max_age = int(os.environ.get('CHATBOT_IMAGE_TTL_DAYS', '7') or 7)
    if max_age > 0:
        removed = await asyncio.to_thread(_cleanup_old_images, max_age)
        if removed:
            logger.info("Cleaned up %d old generated image(s) (>%dd)", removed, max_age)

    if _resolve_eager_load():
        # Heavy GPU loads run off the event loop so health checks stay responsive.
        await asyncio.to_thread(controller.load_all_models)
    yield
    controller = None


# Initialize FastAPI app
app = FastAPI(
    title="AI Chatbot API",
    description="API for chatbot with prediction and image generation capabilities",
    version="1.0.0",
    lifespan=lifespan,
)


# CORS — dev에서 Vite(:5173) 직접 호출 허용. prod는 StaticFiles 단일 호스트라 same-origin.
_cors_env = os.environ.get(
    'CHATBOT_CORS_ORIGINS',
    'http://localhost:5173,http://127.0.0.1:5173',
)
_cors_origins = [o.strip() for o in _cors_env.split(',') if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class MessageRequest(BaseModel):
    """Request model for chat messages"""
    message: str
    user_id: Optional[str] = None


class MessageResponse(BaseModel):
    """Response model for chat messages"""
    intent: str
    response_text: str
    chatbot_response: Optional[str] = None
    prediction_type: Optional[str] = None  # 'stock' | 'real_estate' (intent='prediction'일 때)
    prediction_result: Optional[dict] = None
    image_url: Optional[str] = None
    prompt: Optional[str] = None


class PredictionRequest(BaseModel):
    """Request model for prediction"""
    type: str  # 'stock' or 'real_estate'
    target: str  # stock name or location
    days_ahead: Optional[int] = 7


class ImageGenerationRequest(BaseModel):
    """Request model for image generation"""
    prompt: str
    num_inference_steps: Optional[int] = 30
    guidance_scale: Optional[float] = 7.5
    width: Optional[int] = 512
    height: Optional[int] = 512
    # 'en' → skip the built-in Korean→English dict translator (fed straight to SD).
    prompt_lang: Optional[str] = None


def _to_image_url(image_path: Optional[str]) -> Optional[str]:
    """Map a server-side absolute/relative path to a public /api/image/<basename> URL."""
    if not image_path:
        return None
    return f"/api/image/{os.path.basename(image_path)}"


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Chatbot API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/api/chat",
            "predict": "/api/predict",
            "generate": "/api/generate-image",
            "health": "/api/health"
        }
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": bool(controller and controller.models_loaded),
        "gpu": bool(controller and controller.use_gpu),
    }


@app.post("/api/chat", response_model=MessageResponse)
async def chat(request: MessageRequest):
    """
    Main chat endpoint
    Processes user message and routes to appropriate model
    """
    if controller is None:
        raise HTTPException(status_code=503, detail="Server initializing")

    try:
        async with gpu_lock:
            response = await asyncio.to_thread(
                controller.process_message, request.message
            )
        # Strip non-serializable fields (e.g. PIL.Image) and translate
        # internal image_path to a public image_url for the frontend.
        payload = {k: v for k, v in response.items() if k in MessageResponse.model_fields}
        if response.get('image_path'):
            payload['image_url'] = _to_image_url(response['image_path'])
        return MessageResponse(**payload)

    except Exception as e:
        logger.exception("Request failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict")
async def predict(request: PredictionRequest):
    """
    Direct prediction endpoint
    """
    if controller is None:
        raise HTTPException(status_code=503, detail="Server initializing")

    try:
        if request.type == 'stock':
            result = await asyncio.to_thread(
                controller.stock_predictor.predict_stock_price,
                request.target,
                request.days_ahead,
            )
        elif request.type == 'real_estate':
            result = await asyncio.to_thread(
                controller.real_estate_predictor.predict_real_estate_price,
                request.target,
                12,
            )
        else:
            raise HTTPException(status_code=400, detail="Invalid prediction type")

        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Request failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate-image")
async def generate_image(request: ImageGenerationRequest):
    """
    Direct image generation endpoint
    """
    if controller is None:
        raise HTTPException(status_code=503, detail="Server initializing")

    try:
        skip_translation = (request.prompt_lang or '').lower() == 'en'
        async with gpu_lock:
            image, filepath = await asyncio.to_thread(
                controller.image_generator.generate_and_save,
                request.prompt,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.guidance_scale,
                width=request.width,
                height=request.height,
                skip_translation=skip_translation,
            )

        return {
            "message": "Image generated successfully",
            "image_url": _to_image_url(filepath),
            "prompt": request.prompt,
        }

    except Exception as e:
        logger.exception("Request failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/image/{filename}")
async def get_image(filename: str):
    """
    Retrieve generated image. Resolves the filename inside the configured
    output directory and rejects any path-traversal attempts.
    """
    base = Path(DATA_PATHS['generated_images']).resolve()
    target = (base / filename).resolve()

    try:
        target.relative_to(base)
    except ValueError:
        raise HTTPException(status_code=404, detail="Image not found")

    if not target.is_file():
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(
        target,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.delete("/api/conversation")
async def clear_conversation():
    """
    Clear conversation history
    """
    if controller is None:
        raise HTTPException(status_code=503, detail="Server initializing")

    try:
        await asyncio.to_thread(controller.clear_conversation)
        return {"message": "Conversation history cleared"}

    except Exception as e:
        logger.exception("Request failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history")
async def get_conversation_history():
    """
    Get conversation history
    """
    if controller is None:
        raise HTTPException(status_code=503, detail="Server initializing")

    try:
        if hasattr(controller.chatbot, 'get_conversation_history'):
            history = controller.chatbot.get_conversation_history()
            return {"history": history}
        return {"history": []}

    except Exception as e:
        logger.exception("Request failed")
        raise HTTPException(status_code=500, detail=str(e))


# Production: serve the built frontend (frontend/dist → backend/static) from the
# same uvicorn process. Mount last so /api/* routes win. Skipped when the dir
# isn't present (typical during dev — Vite serves the SPA on :5173).
_static_dir = Path(__file__).parent / 'static'
if _static_dir.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")


def start_server(
    host: str = None,
    port: int = None,
    reload: bool = None
):
    """
    Start the FastAPI server

    Args:
        host: Server host
        port: Server port
        reload: Enable auto-reload (off by default to avoid double-loading GPU models)
    """
    host = host or API_CONFIG['host']
    port = port or API_CONFIG['port']
    if reload is None:
        # Reload is unsafe with GPU pipelines; explicit opt-in only.
        reload = bool(API_CONFIG.get('reload', False))

    logger.info("Starting server at http://%s:%s", host, port)
    logger.info("API documentation available at http://%s:%s/docs", host, port)

    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    start_server()
