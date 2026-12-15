from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ClassificationResult(BaseModel):
    """Structured LLM response for message classification: spam flag and type."""

    is_spam: bool
    message_type: Literal["Frage", "Kommentar"]


class ClusterSummary(BaseModel):
    """Structured LLM response: short cluster summary."""

    summary: str


class MessageCreate(BaseModel):
    """Incoming request body for POST /api/sessions/{session_id}/messages."""

    text: str


class MessageAddressedUpdate(BaseModel):
    """Lecturer toggle for the per-message addressed marker."""

    addressed: bool


class SessionResponse(BaseModel):
    """Response returned when a session is created."""

    session_id: str
    created_at: str


class Token(BaseModel):
    """JWT returned by POST /api/auth/login."""

    access_token: str
    token_type: str = "bearer"


class MessageResponse(BaseModel):
    """Response returned after successful ingestion."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    text: str


class MessageRow(BaseModel):
    """Full database row representation."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    text: str
    type: str | None = None
    is_spam: bool = False
    processed: bool = False
    retry_count: int = 0
