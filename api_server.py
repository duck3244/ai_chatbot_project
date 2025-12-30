"""
FastAPI web server for chatbot controller
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn
from main import ChatbotController
from config import API_CONFIG


# Initialize FastAPI app
app = FastAPI(
    title="AI Chatbot API",
    description="API for chatbot with prediction and image generation capabilities",
    version="1.0.0"
)

# Initialize controller
controller = ChatbotController(use_gpu=False)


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
    prediction_result: Optional[dict] = None
    image_path: Optional[str] = None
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
        "models_loaded": controller.models_loaded
    }


@app.post("/api/chat", response_model=MessageResponse)
async def chat(request: MessageRequest):
    """
    Main chat endpoint
    Processes user message and routes to appropriate model
    """
    try:
        response = controller.process_message(request.message)
        return MessageResponse(**response)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict")
async def predict(request: PredictionRequest):
    """
    Direct prediction endpoint
    """
    try:
        if request.type == 'stock':
            result = controller.stock_predictor.predict_stock_price(
                stock_name=request.target,
                days_ahead=request.days_ahead
            )
        elif request.type == 'real_estate':
            result = controller.real_estate_predictor.predict_real_estate_price(
                location=request.target,
                months_ahead=12
            )
        else:
            raise HTTPException(status_code=400, detail="Invalid prediction type")
        
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate-image")
async def generate_image(request: ImageGenerationRequest):
    """
    Direct image generation endpoint
    """
    try:
        image, filepath = controller.image_generator.generate_and_save(
            prompt=request.prompt,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            width=request.width,
            height=request.height
        )
        
        return {
            "message": "Image generated successfully",
            "image_path": filepath,
            "prompt": request.prompt
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/image/{filename}")
async def get_image(filename: str):
    """
    Retrieve generated image
    """
    from config import DATA_PATHS
    import os
    
    filepath = os.path.join(DATA_PATHS['generated_images'], filename)
    
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Image not found")
    
    return FileResponse(filepath, media_type="image/png")


@app.delete("/api/conversation")
async def clear_conversation():
    """
    Clear conversation history
    """
    try:
        controller.clear_conversation()
        return {"message": "Conversation history cleared"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history")
async def get_conversation_history():
    """
    Get conversation history
    """
    try:
        if hasattr(controller.chatbot, 'get_conversation_history'):
            history = controller.chatbot.get_conversation_history()
            return {"history": history}
        else:
            return {"history": []}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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
        reload: Enable auto-reload
    """
    host = host or API_CONFIG['host']
    port = port or API_CONFIG['port']
    reload = reload if reload is not None else API_CONFIG['reload']
    
    print(f"Starting server at http://{host}:{port}")
    print(f"API documentation available at http://{host}:{port}/docs")
    
    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    start_server()
