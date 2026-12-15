from __future__ import annotations

import logging
import secrets
import string

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from backend.auth.auth import get_current_user
from backend.core.config import settings
from backend.core.database import (
    create_session,
    delete_session,
    get_session_messages,
    get_vote_counts,
    insert_message,
    insert_vote,
    session_exists,
    set_message_addressed,
)
from backend.models.models import (
    MessageAddressedUpdate,
    MessageCreate,
    MessageResponse,
    SessionResponse,
)
from backend.services.embedding_store import drop_session_store
from backend.services.llm_gateway import is_trivial_spam
from backend.services.sse import broadcaster

router = APIRouter(prefix="/api/sessions", tags=["sessions"])

logger = logging.getLogger(__name__)


def _new_session_id() -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(settings.session_id_length))


@router.post(
    "",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_session_route(
    current_user: str = Depends(get_current_user),
) -> SessionResponse:
    """Create a new session and return its id (lecturer-only)."""
    session_id = _new_session_id()
    created_at = await create_session(session_id)
    return SessionResponse(session_id=session_id, created_at=created_at)


@router.post(
    "/{session_id}/messages",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_message(session_id: str, body: MessageCreate) -> MessageResponse:
    """Reject unknown sessions, then reject trivial spam and insert raw message.

    The message is NOT broadcast here; the batch scheduler broadcasts it
    via SSE only after successful LLM classification.
    """
    if not await session_exists(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    if is_trivial_spam(body.text):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message rejected",
        )
    row_id = await insert_message(session_id=session_id, text=body.text)
    return MessageResponse(id=row_id, text=body.text)


@router.patch("/{session_id}/messages/{message_id}/addressed")
async def update_message_addressed(
    session_id: str,
    message_id: int,
    body: MessageAddressedUpdate,
    current_user: str = Depends(get_current_user),
) -> dict:
    """Persist the lecturer's per-message addressed marker."""
    updated = await set_message_addressed(
        session_id, message_id, body.addressed
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found or not visible",
        )
    return {"message_id": message_id, "addressed": body.addressed}


@router.post("/{session_id}/messages/{message_id}/vote")
async def upvote_message(session_id: str, message_id: int, request: Request) -> JSONResponse:
    """Record one anonymous upvote from X-Client-Token (idempotent per client).

    Vote eligibility is strictly limited to chat-visible messages (classified,
    non-spam, non-'Unklassifiziert'); everything else returns 404 so filtered
    messages cannot be upvoted to game the score. Duplicate votes return 200
    with the (unchanged) official count instead of failing (F15).
    """
    token = request.headers.get("X-Client-Token")
    if not token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="X-Client-Token header required",
        )
    visible = await get_session_messages(session_id)
    if message_id not in {row["id"] for row in visible}:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found or not visible",
        )
    inserted = await insert_vote(message_id, token)
    counts = await get_vote_counts([message_id])
    return JSONResponse(
        status_code=status.HTTP_201_CREATED if inserted else status.HTTP_200_OK,
        content={
            "message_id": message_id,
            "upvotes": counts[message_id],
            "status": "voted" if inserted else "already_voted",
        },
    )


@router.delete("/{session_id}")
async def end_session(
    session_id: str, current_user: str = Depends(get_current_user)
) -> dict:
    """Hard-delete all session data, drop its store, and notify connected students."""
    if not await session_exists(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    drop_session_store(session_id)
    await delete_session(session_id)
    logger.info("Session %s ended; all session data deleted", session_id)
    await broadcaster.broadcast({"session_ended": True, "session_id": session_id})
    return {"status": "session_deleted", "session_id": session_id}