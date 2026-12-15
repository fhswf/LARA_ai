from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict

from backend.core.config import settings
from backend.core.database import (
    assign_cluster,
    fetch_session_metadata,
    get_all_upvote_counts,
    get_classified_samples,
    get_messages_text_by_ids,
    get_unprocessed_messages,
    insert_cluster,
    insert_summary,
    reset_session_clusters,
    update_message,
)
from backend.models.models import MessageRow
from backend.services import vector_service
from backend.services.clustering import (
    cluster_by_type,
    rank_state_clusters,
)
from backend.services.embedding_store import get_store, registry
from backend.services.llm_gateway import llm_client
from backend.services.sse import broadcaster

logger = logging.getLogger(__name__)


def _majority_type(member_types: list[str | None]) -> str:
    """Majority of Frage/Kommentar; ties and empty input fall back to Kommentar."""
    counts: dict[str, int] = {}
    for t in member_types:
        if t in ("Frage", "Kommentar"):
            counts[t] = counts.get(t, 0) + 1
    if not counts:
        return "Kommentar"
    return max(counts, key=lambda t: (counts[t], 1 if t == "Kommentar" else 0))


class BatchScheduler:
    """Background scheduler: poll, classify, re-cluster, summarize, sync votes.

    Owns the delta-only summary cache and the last-broadcast vote counts so
    neither leaks out as module-level state. The scheduler is created per
    application run and stopped via the ``stop_event``.
    """

    def __init__(self) -> None:
        self.poll_interval_seconds = settings.scheduler_poll_interval_seconds
        self.llm_timeout_seconds = settings.llm_timeout_seconds
        self.cluster_summary_timeout_seconds = settings.llm_timeout_seconds
        self.llm_reasoning_effort = settings.llm_reasoning_effort
        self.max_retry_count = settings.max_retry_count
        self.summary_cache_cap = settings.summary_cache_cap

        # Delta-only summary cache: cluster membership fingerprint -> last summary text.
        # Clusters whose members are unchanged reuse the cached summary (no LLM call).
        self._summary_cache: OrderedDict[frozenset[str], str] = OrderedDict()

        # Last broadcast vote counts per session (session_id -> {message_id: count}).
        # vote_sync events are only emitted when these numbers actually change,
        # keeping the SSE stream silent on idle ticks (N7).
        self._last_vote_sync: dict[str, dict[int, int]] = {}

    async def _broadcast_vote_sync(self) -> None:
        """Broadcast per-session upvote counts to students only when they changed."""
        current = await get_all_upvote_counts()
        for sid in set(current) | set(self._last_vote_sync):
            if current.get(sid, {}) != self._last_vote_sync.get(sid, {}):
                await broadcaster.broadcast(
                    {
                        "event": "vote_sync",
                        "session_id": sid,
                        "upvotes": current.get(sid, {}),
                    }
                )
        self._last_vote_sync.clear()
        self._last_vote_sync.update(current)

    def _cache_summary(self, key: frozenset[str], text: str) -> None:
        """Store a summary and evict the least-recently used entry beyond the cap."""
        self._summary_cache[key] = text
        self._summary_cache.move_to_end(key)
        while len(self._summary_cache) > self.summary_cache_cap:
            self._summary_cache.popitem(last=False)

    async def run(self, stop_event: asyncio.Event) -> None:
        """Poll the database: classify messages, re-cluster, sync votes."""
        logger.info(
            "Batch scheduler started (interval=%ss, llm_timeout=%ss)",
            self.poll_interval_seconds,
            self.llm_timeout_seconds,
        )
        await self._rebuild_embedding_store()
        while not stop_event.is_set():
            try:
                rows = await get_unprocessed_messages()
                batch_sessions: set[str] = set()
                if rows:
                    logger.info("Found %d unprocessed message(s)", len(rows))
                    for row in rows:
                        msg = MessageRow(
                            id=row["id"],
                            session_id=row["session_id"],
                            text=row["text"],
                            type=row["type"],
                            is_spam=bool(row["is_spam"]),
                            processed=bool(row["processed"]),
                            retry_count=row["retry_count"],
                        )
                        await self._process_message(msg)
                        batch_sessions.add(msg.session_id)
                    await self._run_clustering_step(batch_sessions)
                await self._broadcast_vote_sync()
            except Exception:
                logger.exception("Batch scheduler error")
            await asyncio.sleep(self.poll_interval_seconds)
        logger.info("Batch scheduler stopped")

    async def _rebuild_embedding_store(self) -> None:
        """Recompute per-session stores from persisted non-spam messages (recovery)."""
        try:
            samples = await get_classified_samples()
        except Exception:
            logger.exception("Failed to read classified samples; starting with empty stores")
            return
        if not samples:
            logger.info("No classified messages to rebuild the embedding stores from")
            return
        by_session: dict[str, list[tuple[str, str]]] = {}
        for msg_id, text, session_id in samples:
            by_session.setdefault(session_id, []).append((msg_id, text))
        for session_id, pairs in by_session.items():
            store = get_store(session_id, vector_service.embedding_dimension())
            await store.rebuild_from_texts(pairs, vector_service.embed_batch)
        logger.info(
            "Rebuilt embedding stores for %d session(s) from %d classified message(s)",
            len(by_session),
            len(samples),
        )

    async def _process_message(self, msg: MessageRow) -> None:
        """Classify one message; persist its state; broadcast only final states."""
        try:
            vector = await vector_service.get_embedding(msg.text)
            store = get_store(msg.session_id, vector_service.embedding_dimension())
        except Exception:
            logger.exception("Embedding failed for id=%s; skipping this poll", msg.id)
            return
        try:
            result = await asyncio.wait_for(
                llm_client.classify_message(
                    msg.text,
                    reasoning_effort=self.llm_reasoning_effort,
                ),
                timeout=self.llm_timeout_seconds,
            )
            msg.type = result["message_type"]
            msg.is_spam = result["is_spam"]
            msg.processed = True
            await update_message(msg)
            if not msg.is_spam:
                if msg.type != "Unklassifiziert":
                    store.add(str(msg.id), vector)
                await broadcaster.broadcast(msg)
            logger.info(
                "  -> id=%s session=%s type=%s is_spam=%s text=%r",
                msg.id,
                msg.session_id,
                msg.type,
                msg.is_spam,
                msg.text[:60],
            )
        except Exception as exc:  # noqa: BLE001 — intentional poison-pill catch-all
            msg.retry_count += 1
            if msg.retry_count >= self.max_retry_count:
                msg.processed = True
                msg.is_spam = False
                msg.type = "Unklassifiziert"
                await update_message(msg)
                logger.warning(
                    "  -> id=%s session=%s exhausted %d retries; marked %s (not broadcast)",
                    msg.id,
                    msg.session_id,
                    msg.retry_count,
                    msg.type,
                )
            else:
                await update_message(msg)
                logger.warning(
                    "  -> id=%s session=%s LLM failed (%s: %s); retry_count=%d, will retry",
                    msg.id,
                    msg.session_id,
                    type(exc).__name__,
                    exc,
                    msg.retry_count,
                )

    async def _run_clustering_step(self, batch_sessions: set[str]) -> None:
        """Re-cluster, summarize only changed clusters, persist metadata, broadcast state.

        Cluster IDs are regenerated from scratch each batch. Summaries are cached
        by membership fingerprint: clusters whose members are unchanged since the
        last batch reuse the cached summary and never call the LLM (delta-only).

        Deleted sessions are handled gracefully: only sessions still present in the
        global store registry are processed, so a session popped by DELETE is simply
        skipped (no crash, no store resurrection).
        """
        sessions = set(batch_sessions) | set(registry.stores.keys())
        for sid in sorted(sessions):
            try:
                store = registry.stores.get(sid)
                if store is None or not store.ids:
                    continue
                text_map = dict(await get_messages_text_by_ids(store.ids))
                types = [
                    text_map.get(mid, ("", "", "Kommentar"))[2] or "Kommentar"
                    for mid in store.ids
                ]
                clusters = cluster_by_type(
                    store.ids, store.similarity_matrix(), types
                )
                await reset_session_clusters(sid)
                await self._persist_clusters(clusters, text_map)
                state = await fetch_session_metadata(sid)
                rank_state_clusters(state)
                await broadcaster.broadcast(state)
            except Exception:
                logger.exception("Clustering/summarization failed for session %s", sid)

    async def _persist_clusters(
        self,
        clusters: list[list[str]],
        text_map: dict[str, tuple[str, str, str]],
    ) -> None:
        """Summarize delta clusters in parallel, then persist cluster/summary rows."""
        missing: list[frozenset[str]] = []
        for cluster in clusters:
            key = frozenset(cluster)
            if key not in self._summary_cache:
                missing.append(key)

        if missing:
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(
                        *(
                            llm_client.summarize_cluster(
                                [text_map[i][0] for i in key],
                                reasoning_effort=self.llm_reasoning_effort,
                            )
                            for key in missing
                        ),
                        return_exceptions=True,
                    ),
                    timeout=self.cluster_summary_timeout_seconds,
                )
                for key, res in zip(missing, results):
                    summary = res if isinstance(res, str) else "Zusammenfassung nicht verfügbar"
                    self._cache_summary(key, summary)
            except TimeoutError:
                logger.warning(
                    "Cluster summarization timed out after %ss",
                    self.cluster_summary_timeout_seconds,
                )

        for cluster in clusters:
            key = frozenset(cluster)
            summary = self._summary_cache.get(key, "Zusammenfassung nicht verfügbar")
            first_id = cluster[0]
            session_id = text_map.get(first_id, ("", ""))[1]
            cluster_type = _majority_type([text_map[i][2] for i in cluster if i in text_map])
            cluster_id = await insert_cluster(session_id, len(cluster), cluster_type)
            await insert_summary(cluster_id, session_id, summary)
            await assign_cluster([int(i) for i in cluster], cluster_id)