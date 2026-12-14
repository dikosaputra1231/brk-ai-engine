import os
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, status

from ..schemas.chat import ChatRequest, ChatResponse
from ..services.chat import get_chatbot_service

router = APIRouter(tags=["chat"])


def verify_optional_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key ONLY when AI_ENGINE_API_KEY env var is explicitly configured."""
    expected = os.getenv("AI_ENGINE_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_optional_api_key)])
def chat(request: ChatRequest) -> ChatResponse:
    service = get_chatbot_service()
    return service.reply(request)
