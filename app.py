from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers.chat import router as chat_router
from .services.chat import ChatbotService, get_chatbot_service, set_chatbot_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service = ChatbotService()
    service.load()
    set_chatbot_service(service)
    try:
        yield
    finally:
        set_chatbot_service(None)


app = FastAPI(
    title="Batik Riana Kesuma AI Engine",
    description=(
        "Inference API untuk Product Discovery Chatbot Batik Riana Kesuma "
        "(Intent Classifier + ChromaDB RAG + Gemini API)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins_raw = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
cors_origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api/v1")


@app.get("/", tags=["health"])
def root() -> dict[str, Any]:
    info = get_chatbot_service().health_info()
    return {
        "service": "Batik Riana Kesuma AI Engine (A26-CS304)",
        "version": app.version,
        "status": info.get("status", "ok"),
        "mode": info.get("mode", "model"),
        "ready": info.get("ready", False),
        "endpoints": {
            "health": "/health",
            "chat": "/api/v1/chat",
            "docs": "/docs",
            "openapi": "/openapi.json",
        },
    }


@app.get("/health", tags=["health"])
def health() -> dict[str, Any]:
    return get_chatbot_service().health_info()
