"""Page and real-time streaming routes (server-rendered chat + SSE)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sse_starlette.sse import EventSourceResponse

from backend.auth.auth import get_current_user_query
from backend.core.database import get_session_messages, session_exists
from backend.core.web import templates
from backend.services.sse import broadcaster, dashboard_generator, event_generator

router = APIRouter(tags=["pages"])


@router.get("/s/{session_id}")
async def chat_page(session_id: str, request: Request):
    """Serve the student chat page with server-rendered history (SSR cold start)."""
    if not await session_exists(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    return templates.TemplateResponse(
        request,
        "chat.html",
        {"session_id": session_id, "messages": await get_session_messages(session_id)},
    )


@router.get("/api/sessions/{session_id}/stream")
async def stream(session_id: str):
    """Student SSE stream: processed messages for a given session."""
    return EventSourceResponse(event_generator(broadcaster.subscribe(), session_id=session_id))


@router.get("/api/sessions/{session_id}/dashboard/stream")
async def dashboard_stream(
    session_id: str, current_user: str = Depends(get_current_user_query)
):
    """Teacher SSE stream: per-message events plus dashboard_update snapshots."""
    return EventSourceResponse(dashboard_generator(broadcaster.subscribe(), session_id=session_id))