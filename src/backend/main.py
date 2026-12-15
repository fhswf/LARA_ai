from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import FastAPI

from backend.core.database import close_db, init_db
from backend.core.web import FRONTEND_DIR, NoCacheStaticFiles
from backend.routes import auth as auth_router
from backend.routes import pages as pages_router
from backend.routes.messages import router as messages_router
from backend.services.batch_scheduler import BatchScheduler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup/shutdown: database init and batch scheduler."""
    await init_db()
    logger.info("Database initialised")

    stop_event = asyncio.Event()
    scheduler = BatchScheduler()
    scheduler_task = asyncio.create_task(scheduler.run(stop_event))

    try:
        yield
    finally:
        stop_event.set()
        try:
            await scheduler_task
        except Exception:
            logger.exception("Batch scheduler shutdown failed")
        await close_db()
        logger.info("Shutdown complete")


app = FastAPI(title="Live Feedback API", lifespan=lifespan)

# --- Routes ---
app.include_router(messages_router)
app.include_router(auth_router.router)
app.include_router(pages_router.router)

# --- Static Files (must be last) ---
app.mount("/", NoCacheStaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")