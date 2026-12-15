"""Shared helpers for offline backend tests."""

from __future__ import annotations

from backend.core import database
from backend.models.models import MessageRow


async def create_visible_message(session_id: str, text: str) -> int:
    """Insert a raw message and mark it processed/non-spam as the scheduler would.

    Such a message is "chat-visible" and therefore eligible to be upvoted.
    """
    msg_id = await database.insert_message(session_id, text)
    await database.update_message(
        MessageRow(
            id=msg_id,
            session_id=session_id,
            text=text,
            type="Kommentar",
            is_spam=False,
            processed=True,
            retry_count=0,
        )
    )
    return msg_id