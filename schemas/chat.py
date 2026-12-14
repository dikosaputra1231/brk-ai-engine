from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..intents import Intent

ChatStatus = Literal["ok", "clarify", "no_data", "out_of_scope", "service_degraded"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"message": "Ada dress batik sutra warna biru buat kondangan?"},
                {"message": "Berapa harga dan bahan produk ini?", "product_id": "BRK-004"},
            ]
        },
    )

    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]
    product_id: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ] | None = None


class SourceReference(BaseModel):
    source_id: str
    source_type: Literal["product", "faq"]
    product_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    status: ChatStatus
    intent: Intent | None = None
    references: list[SourceReference] = Field(default_factory=list)
    mode: Literal["mock", "model"]
    detail: str | None = None
