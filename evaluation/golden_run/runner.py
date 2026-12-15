"""Live runner for golden-run sessions.

The runner starts the real FastAPI app in a subprocess against a temporary
SQLite database, posts a labelled dataset in dataset-defined batches, waits
for the scheduler to process each batch, captures both SSE streams, casts a
few votes, and freezes the final state for automatic evaluation.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import aiosqlite
import bcrypt
import httpx

from evaluation.golden_run.dataset import (
    batches_for_dataset,
    dataset_stats,
    load_dataset,
    validate_dataset,
)
from evaluation.golden_run.evaluate import evaluate_run
from evaluation.golden_run.latency import (
    effective_processing_ns,
    first_dashboard_snapshot_ns,
    first_message_event_ns,
)
from evaluation.golden_run.report import render_markdown_report

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_TIMEOUT_SECONDS = 180.0
READY_TIMEOUT_SECONDS = 30.0
VOTE_TIMEOUT_SECONDS = 30.0
LATENCY_DB_POLL_SECONDS = 0.05
PRODUCTION_KEYS = (
    "LLM_MODEL_NAME",
    "LLM_REASONING_EFFORT",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSION",
    "CLUSTER_SIMILARITY_THRESHOLD",
    "CLUSTER_WEIGHT_MSG",
    "CLUSTER_WEIGHT_VOTE",
    "SCHEDULER_POLL_INTERVAL_SECONDS",
    "LLM_TIMEOUT_SECONDS",
    "MAX_RETRY_COUNT",
    "SUMMARY_CACHE_CAP",
)


class RunnerError(RuntimeError):
    """Raised when the live run cannot continue."""


class SSEParser:
    """Incremental parser for server-sent events."""

    def __init__(self) -> None:
        self.event: str | None = None
        self.data: list[str] = []

    def feed_line(self, line: str) -> dict | None:
        """Consume one line; return a complete event on a blank line."""
        line = line.rstrip("\r")
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        field, separator, value = line.partition(":")
        if not separator:
            return None
        value = value.removeprefix(" ")
        if field == "event":
            self.event = value
        elif field == "data":
            self.data.append(value)
        return None

    def _dispatch(self) -> dict | None:
        if not self.data:
            self.event = None
            return None
        payload = "\n".join(self.data)
        event = self.event or "message"
        self.event = None
        self.data = []
        try:
            data: Any = json.loads(payload)
        except json.JSONDecodeError:
            data = payload
        return {"event": event, "data": data}


def utc_now() -> str:
    """Return a compact UTC timestamp."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_env_file(path: str | Path) -> dict[str, str]:
    """Read a simple KEY=VALUE env file."""
    values: dict[str, str] = {}
    env_path = Path(path)
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def build_app_env(
    base: dict[str, str],
    *,
    database_path: str | Path,
    username: str,
    password_hash: str,
    jwt_secret: str,
    port: int,
) -> dict[str, str]:
    """Return the environment for the temporary app process."""
    env = dict(base)
    env.update(
        {
            "DATABASE_URL": str(Path(database_path).resolve()),
            "ADMIN_USERNAME": username,
            "ADMIN_PASSWORD_HASH": password_hash,
            "JWT_SECRET_KEY": jwt_secret,
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "RELOAD": "0",
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


def find_free_port() -> int:
    """Bind an ephemeral port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _log_tail(path: Path, lines: int = 60) -> str:
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _git_value(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return result.stdout.strip()


def git_metadata() -> dict:
    """Return commit/branch/dirty state without modifying the repository."""
    status = _git_value("status", "--porcelain")
    return {
        "commit": _git_value("rev-parse", "HEAD"),
        "branch": _git_value("branch", "--show-current"),
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
    }


def production_metadata(base_env: dict[str, str]) -> dict:
    """Snapshot the production settings relevant to the golden run."""
    values = read_env_file(REPO_ROOT / "config" / ".env")
    for key in PRODUCTION_KEYS:
        if key in base_env:
            values[key] = base_env[key]
    return {
        "settings": {key: values.get(key) for key in PRODUCTION_KEYS},
        "classification_prompt_version": "V3",
        "summary_prompt_version": "V2",
        "llm_gateway_sha256": sha256_file(
            REPO_ROOT / "src" / "backend" / "services" / "llm_gateway.py"
        ),
    }


def start_app_process(
    *,
    runtime_dir: Path,
    env: dict[str, str],
    port: int,
) -> tuple[subprocess.Popen, TextIO, Path]:
    """Start uvicorn against the temporary database and log to a file."""
    log_path = runtime_dir / "server.log"
    log_file = log_path.open("w", encoding="utf-8")
    source_path = str(REPO_ROOT / "src")
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        source_path
        if not existing_pythonpath
        else source_path + os.pathsep + existing_pythonpath
    )
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "info",
    ]
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, log_file, log_path


async def stop_app_process(process: subprocess.Popen, log_file: TextIO) -> None:
    """Stop the app process and close its log file."""
    if process.poll() is None:
        process.terminate()
        try:
            await asyncio.to_thread(process.wait, 10)
        except subprocess.TimeoutExpired:
            process.kill()
            await asyncio.to_thread(process.wait, 5)
    log_file.close()


async def wait_for_server(
    base_url: str, process: subprocess.Popen, log_path: Path, timeout: float
) -> None:
    """Wait until the app serves its index page or exits."""
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RunnerError(
                    "app process exited during startup:\n"
                    + _log_tail(log_path)
                )
            try:
                response = await client.get(f"{base_url}/")
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
    raise RunnerError(
        f"app did not become ready within {timeout:.0f}s:\n" + _log_tail(log_path)
    )


class SSECapture:
    """Read one SSE stream in the background and keep its parsed events."""

    def __init__(
        self,
        *,
        url: str,
        params: dict[str, str] | None,
        name: str,
        events_path: Path,
    ) -> None:
        self.url = url
        self.params = params
        self.name = name
        self.events_path = events_path
        self.events: list[dict] = []
        self.error: str | None = None
        self.parser = SSEParser()
        self.client = httpx.AsyncClient(timeout=None)
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            async with self.client.stream(
                "GET", self.url, params=self.params
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    event = self.parser.feed_line(line)
                    if event is None:
                        continue
                    event["stream"] = self.name
                    event["received_at"] = utc_now()
                    event["received_monotonic_ns"] = time.monotonic_ns()
                    self.events.append(event)
                    _append_jsonl(self.events_path, event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — reported to the runner
            self.error = f"{type(exc).__name__}: {exc}"
            _append_jsonl(
                self.events_path,
                {
                    "event": "stream_error",
                    "stream": self.name,
                    "received_at": utc_now(),
                    "error": self.error,
                },
            )

    def count(self, event_name: str) -> int:
        """Number of captured events with the given SSE event name."""
        return sum(1 for event in self.events if event.get("event") == event_name)

    def latest_dashboard(self) -> dict | None:
        """Return the most recent dashboard snapshot."""
        for event in reversed(self.events):
            if event.get("event") == "dashboard_update":
                data = event.get("data")
                return data if isinstance(data, dict) else None
        return None

    async def wait_for_event_count(
        self, event_name: str, minimum: int, timeout: float
    ) -> None:
        """Wait until at least ``minimum`` events of a type arrived."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.error is not None:
                raise RunnerError(f"{self.name} stream failed: {self.error}")
            if self.count(event_name) >= minimum:
                return
            await asyncio.sleep(0.2)
        raise RunnerError(
            f"timeout waiting for {minimum} {event_name!r} event(s) "
            f"on the {self.name} stream (got {self.count(event_name)})"
        )

    async def wait_for_message_ids(
        self, message_ids: set[int], timeout: float
    ) -> None:
        """Wait until every given message id arrived as an SSE message event."""
        required = {int(message_id) for message_id in message_ids}
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.error is not None:
                raise RunnerError(f"{self.name} stream failed: {self.error}")
            present = {
                int(event["data"]["id"])
                for event in self.events
                if event.get("event") == "message"
                and isinstance(event.get("data"), dict)
                and "id" in event["data"]
            }
            if required <= present:
                return
            await asyncio.sleep(0.05)
        raise RunnerError(
            f"timeout waiting for {len(required)} message event(s) "
            f"on the {self.name} stream"
        )

    async def wait_for_dashboard_containing(
        self, message_ids: set[int], timeout: float
    ) -> dict | None:
        """Wait until a dashboard snapshot contains all given message ids."""
        required = {int(message_id) for message_id in message_ids}
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.error is not None:
                raise RunnerError(f"{self.name} stream failed: {self.error}")
            for event in reversed(self.events):
                if event.get("event") != "dashboard_update":
                    continue
                data = event.get("data")
                if not isinstance(data, dict):
                    continue
                present = {
                    int(message["id"])
                    for message in data.get("messages", [])
                    if isinstance(message, dict) and "id" in message
                }
                if required <= present:
                    return data
            await asyncio.sleep(0.2)
        raise RunnerError(
            "timeout waiting for a dashboard snapshot containing "
            f"{len(required)} batch message(s)"
        )

    async def stop(self) -> None:
        """Cancel the reader task and close the HTTP client."""
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.task
        await self.client.aclose()


async def wait_for_processed(
    database_path: Path,
    message_ids: set[int],
    timeout: float,
    *,
    poll_interval: float = 0.05,
) -> tuple[dict[int, dict], dict[int, int]]:
    """Wait until every given message row is processed; record first-seen times."""
    if not message_ids:
        return {}, {}
    ids = sorted(int(message_id) for message_id in message_ids)
    placeholders = ",".join("?" * len(ids))
    deadline = time.monotonic() + timeout
    last: dict[int, dict] = {}
    first_seen: dict[int, int] = {}
    async with aiosqlite.connect(database_path) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA busy_timeout=5000")
        while time.monotonic() < deadline:
            cursor = await db.execute(
                "SELECT id, text, type, is_spam, processed, retry_count, cluster_id "
                f"FROM messages WHERE id IN ({placeholders})",
                ids,
            )
            rows = await cursor.fetchall()
            observed_ns = time.monotonic_ns()
            last = {int(row["id"]): dict(row) for row in rows}
            for message_id, row in last.items():
                if bool(row["processed"]) and message_id not in first_seen:
                    first_seen[message_id] = observed_ns
            if len(last) == len(ids) and all(
                bool(row["processed"]) for row in last.values()
            ):
                return last, first_seen
            await asyncio.sleep(poll_interval)
    missing = [message_id for message_id in ids if message_id not in last]
    pending = [
        message_id
        for message_id, row in last.items()
        if not bool(row["processed"])
    ]
    raise RunnerError(
        "timeout waiting for processed messages; "
        f"missing={missing}, pending={pending}"
    )


async def fetch_snapshot(
    *,
    database_path: Path,
    app_session_id: str,
    id_map: dict[str, int],
    batch_durations_seconds: list[float],
    dashboard_events: int,
    errors: list[str],
    latency_samples: list[dict] | None = None,
) -> dict:
    """Freeze the persisted session state into an evaluator snapshot."""
    dataset_by_db_id = {
        int(db_id): dataset_id for dataset_id, db_id in id_map.items()
    }
    async with aiosqlite.connect(database_path) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA busy_timeout=5000")
        message_rows = await (
            await db.execute(
                "SELECT id, session_id, text, type, is_spam, processed, "
                "retry_count, cluster_id FROM messages WHERE session_id = ? "
                "ORDER BY id",
                (app_session_id,),
            )
        ).fetchall()
        cluster_rows = await (
            await db.execute(
                "SELECT c.id, c.session_id, c.message_count, c.type, c.created_at, "
                "s.text AS summary FROM clusters c "
                "LEFT JOIN summaries s ON s.cluster_id = c.id "
                "WHERE c.session_id = ? ORDER BY c.id, s.id",
                (app_session_id,),
            )
        ).fetchall()
        visible_rows = await (
            await db.execute(
                "SELECT id FROM messages WHERE session_id = ? AND processed = 1 "
                "AND is_spam = 0 AND type != 'Unklassifiziert' ORDER BY id",
                (app_session_id,),
            )
        ).fetchall()
        vote_rows = await (
            await db.execute(
                "SELECT v.message_id, v.client_token, v.created_at FROM votes v "
                "JOIN messages m ON m.id = v.message_id WHERE m.session_id = ? "
                "ORDER BY v.message_id, v.client_token",
                (app_session_id,),
            )
        ).fetchall()

    all_messages = []
    for row in message_rows:
        message = dict(row)
        message["db_id"] = int(message["id"])
        message["is_spam"] = bool(message["is_spam"])
        message["processed"] = bool(message["processed"])
        message["dataset_id"] = dataset_by_db_id.get(int(message["id"]))
        all_messages.append(message)

    clusters_by_id: dict[int, dict] = {}
    for row in cluster_rows:
        cluster = dict(row)
        clusters_by_id[int(cluster["id"])] = cluster

    return {
        "session_id": app_session_id,
        "all_messages": all_messages,
        "clusters": list(clusters_by_id.values()),
        "dashboard_message_ids": [int(row["id"]) for row in visible_rows],
        "votes": [dict(row) for row in vote_rows],
        "dashboard_events": dashboard_events,
        "batch_durations_seconds": batch_durations_seconds,
        "latency_samples": list(latency_samples or []),
        "errors": errors,
    }


def _stream_summary(
    dashboard: SSECapture | None, student: SSECapture | None
) -> dict:
    student_messages = (
        [event for event in student.events if event.get("event") == "message"]
        if student
        else []
    )
    student_spam = [
        event
        for event in student_messages
        if isinstance(event.get("data"), dict)
        and event["data"].get("is_spam")
    ]
    return {
        "dashboard_updates": dashboard.count("dashboard_update") if dashboard else 0,
        "dashboard_messages": dashboard.count("message") if dashboard else 0,
        "student_messages": len(student_messages),
        "student_spam_leaks": len(student_spam),
        "student_vote_sync": student.count("vote_sync") if student else 0,
        "dashboard_vote_sync": dashboard.count("vote_sync") if dashboard else 0,
    }


def _apply_stream_checks(report: dict, streams: dict) -> None:
    if streams["student_spam_leaks"]:
        report["status"] = "fail"
        report["issues"].append(
            f"{streams['student_spam_leaks']} spam message(s) emitted on student stream"
        )
    if streams["dashboard_vote_sync"]:
        report["status"] = "fail"
        report["issues"].append("vote_sync event emitted on dashboard stream")


async def _login(
    client: httpx.AsyncClient, base_url: str, username: str, password: str
) -> str:
    response = await client.post(
        f"{base_url}/api/auth/login",
        data={"username": username, "password": password},
    )
    if response.status_code != 200:
        raise RunnerError(
            f"login failed ({response.status_code}): {response.text[:200]}"
        )
    return str(response.json()["access_token"])


async def _create_session(client: httpx.AsyncClient, base_url: str, token: str) -> str:
    response = await client.post(
        f"{base_url}/api/sessions",
        headers={"Authorization": f"Bearer {token}"},
    )
    if response.status_code != 201:
        raise RunnerError(
            f"session creation failed ({response.status_code}): {response.text[:200]}"
        )
    return str(response.json()["session_id"])


async def _post_message(
    client: httpx.AsyncClient, base_url: str, session_id: str, text: str
) -> int:
    response = await client.post(
        f"{base_url}/api/sessions/{session_id}/messages",
        json={"text": text},
    )
    if response.status_code != 201:
        raise RunnerError(
            f"message post failed ({response.status_code}): {response.text[:200]}"
        )
    return int(response.json()["id"])


async def _cast_vote(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    session_id: str,
    message_id: int,
    client_token: str,
    events_path: Path,
) -> dict:
    response = await client.post(
        f"{base_url}/api/sessions/{session_id}/messages/{message_id}/vote",
        headers={"X-Client-Token": client_token},
    )
    event = {
        "event": "vote",
        "at": utc_now(),
        "message_id": message_id,
        "client_token": client_token,
        "status_code": response.status_code,
        "body": response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text[:200],
    }
    _append_jsonl(events_path, event)
    if response.status_code not in (200, 201):
        raise RunnerError(
            f"vote failed ({response.status_code}): {response.text[:200]}"
        )
    return event


def _choose_vote_target(dashboard: SSECapture) -> int:
    data = dashboard.latest_dashboard()
    messages = data.get("messages", []) if isinstance(data, dict) else []
    if not messages:
        raise RunnerError("no visible message available for voting")
    return int(messages[0]["id"])


async def run_golden(
    dataset_path: Path,
    output_dir: Path,
    *,
    prompt_path: Path | None = None,
    votes: bool = True,
    batch_timeout: float = BATCH_TIMEOUT_SECONDS,
    ready_timeout: float = READY_TIMEOUT_SECONDS,
    vote_timeout: float = VOTE_TIMEOUT_SECONDS,
) -> dict:
    """Run one dataset end-to-end and return the evaluation report."""
    dataset = load_dataset(dataset_path)
    errors = validate_dataset(dataset)
    if errors:
        raise RunnerError(
            "dataset validation failed:\n"
            + "\n".join(f"- {error}" for error in errors)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = output_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    events_path = output_dir / "events.jsonl"
    events_path.write_text("", encoding="utf-8")
    database_path = runtime_dir / "golden.db"
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(database_path) + suffix)
        if candidate.exists():
            candidate.unlink()

    started_at = utc_now()
    started_monotonic = time.monotonic()
    meta_path = output_dir / "run_meta.json"
    report_path = output_dir / "report.json"
    report_markdown_path = output_dir / "REPORT_DEV.md"
    snapshot_path = output_dir / "final_state.json"

    base_env = dict(os.environ)
    stats = dataset_stats(dataset)
    meta: dict[str, Any] = {
        "session_id": dataset["session_id"],
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": sha256_file(dataset_path),
        "dataset_stats": stats,
        "prompt_path": str(prompt_path.resolve()) if prompt_path else None,
        "prompt_sha256": sha256_file(prompt_path) if prompt_path else None,
        "started_at": started_at,
        "git": git_metadata(),
        "production": production_metadata(base_env),
        "app": {
            "base_url": None,
            "session_id": None,
            "database_path": str(database_path.resolve()),
            "server_log": str((runtime_dir / "server.log").resolve()),
        },
        "runner": {
            "batch_sizes": stats["batch_sizes"],
            "votes": votes,
            "batch_timeout_seconds": batch_timeout,
            "latency_db_poll_seconds": LATENCY_DB_POLL_SECONDS,
        },
        "errors": [],
    }
    _write_json(meta_path, meta)

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    admin_username = "golden_admin"
    admin_password = secrets.token_urlsafe(18)
    password_hash = bcrypt.hashpw(
        admin_password.encode("utf-8"), bcrypt.gensalt()
    ).decode("utf-8")
    jwt_secret = secrets.token_urlsafe(32)
    app_env = build_app_env(
        base_env,
        database_path=database_path,
        username=admin_username,
        password_hash=password_hash,
        jwt_secret=jwt_secret,
        port=port,
    )
    meta["app"]["base_url"] = base_url

    process: subprocess.Popen | None = None
    log_file: TextIO | None = None
    log_path = runtime_dir / "server.log"
    control: httpx.AsyncClient | None = None
    dashboard: SSECapture | None = None
    student: SSECapture | None = None
    app_session_id: str | None = None
    id_map: dict[str, int] = {}
    batch_durations: list[float] = []
    latency_samples: list[dict] = []
    post_times: dict[int, dict] = {}
    run_errors: list[str] = []
    report: dict | None = None

    try:
        process, log_file, log_path = start_app_process(
            runtime_dir=runtime_dir, env=app_env, port=port
        )
        await wait_for_server(base_url, process, log_path, ready_timeout)

        control = httpx.AsyncClient(timeout=30.0)
        token = await _login(control, base_url, admin_username, admin_password)
        app_session_id = await _create_session(control, base_url, token)
        meta["app"]["session_id"] = app_session_id
        _write_json(meta_path, meta)

        dashboard = SSECapture(
            url=f"{base_url}/api/sessions/{app_session_id}/dashboard/stream",
            params={"token": token},
            name="dashboard",
            events_path=events_path,
        )
        student = SSECapture(
            url=f"{base_url}/api/sessions/{app_session_id}/stream",
            params=None,
            name="student",
            events_path=events_path,
        )
        await dashboard.wait_for_event_count(
            "dashboard_update", 1, ready_timeout
        )

        voted = False
        duplicate_voted = False
        vote_target: int | None = None
        batches = batches_for_dataset(dataset)
        for batch_index, batch in enumerate(batches):
            batch_started = time.monotonic()
            _append_jsonl(
                events_path,
                {
                    "event": "batch_start",
                    "at": utc_now(),
                    "batch": batch_index + 1,
                    "dataset_ids": [message["id"] for message in batch],
                },
            )
            batch_ids: set[int] = set()
            for position, message in enumerate(batch, start=1):
                posted_ns = time.monotonic_ns()
                db_id = await _post_message(
                    control, base_url, app_session_id, message["text"]
                )
                post_response_ns = time.monotonic_ns()
                id_map[message["id"]] = db_id
                batch_ids.add(db_id)
                post_times[db_id] = {
                    "posted_ns": posted_ns,
                    "post_response_ns": post_response_ns,
                }
                _append_jsonl(
                    events_path,
                    {
                        "event": "message_posted",
                        "at": utc_now(),
                        "batch": batch_index + 1,
                        "batch_position": position,
                        "dataset_id": message["id"],
                        "db_id": db_id,
                        "posted_monotonic_ns": posted_ns,
                        "post_response_ms": round(
                            (post_response_ns - posted_ns) / 1_000_000, 3
                        ),
                    },
                )

            rows, first_seen = await wait_for_processed(
                database_path,
                batch_ids,
                batch_timeout,
                poll_interval=LATENCY_DB_POLL_SECONDS,
            )
            visible_batch_ids = {
                message_id
                for message_id, row in rows.items()
                if bool(row["processed"])
                and not bool(row["is_spam"])
                and row["type"] != "Unklassifiziert"
            }
            if visible_batch_ids:
                await dashboard.wait_for_dashboard_containing(
                    visible_batch_ids, batch_timeout
                )
                await student.wait_for_message_ids(
                    visible_batch_ids, batch_timeout
                )
            for position, message in enumerate(batch, start=1):
                db_id = id_map[message["id"]]
                row = rows.get(db_id, {})
                timing = post_times.get(db_id, {})
                posted_ns = timing.get("posted_ns")
                response_ns = timing.get("post_response_ns")
                processed_ns = first_seen.get(db_id)
                student_ns = first_message_event_ns(student.events, db_id)
                processed_ns = effective_processing_ns(processed_ns, student_ns)
                dashboard_ns = first_dashboard_snapshot_ns(
                    dashboard.events, db_id
                )
                latency_samples.append(
                    {
                        "batch": batch_index + 1,
                        "batch_position": position,
                        "dataset_id": message["id"],
                        "db_id": db_id,
                        "expected_is_spam": bool(message.get("is_spam")),
                        "predicted_is_spam": bool(row.get("is_spam")),
                        "predicted_type": row.get("type"),
                        "visible": db_id in visible_batch_ids,
                        "post_response_ms": (
                            round((response_ns - posted_ns) / 1_000_000, 3)
                            if posted_ns is not None and response_ns is not None
                            else None
                        ),
                        "processing_ms": (
                            round((processed_ns - posted_ns) / 1_000_000, 3)
                            if posted_ns is not None and processed_ns is not None
                            else None
                        ),
                        "student_visible_ms": (
                            round((student_ns - posted_ns) / 1_000_000, 3)
                            if posted_ns is not None and student_ns is not None
                            else None
                        ),
                        "dashboard_visible_ms": (
                            round((dashboard_ns - posted_ns) / 1_000_000, 3)
                            if posted_ns is not None and dashboard_ns is not None
                            else None
                        ),
                    }
                )
            duration = round(time.monotonic() - batch_started, 3)
            batch_durations.append(duration)
            _append_jsonl(
                events_path,
                {
                    "event": "batch_complete",
                    "at": utc_now(),
                    "batch": batch_index + 1,
                    "duration_seconds": duration,
                    "visible_ids": sorted(visible_batch_ids),
                    "latency_sample_count": len(
                        [
                            sample
                            for sample in latency_samples
                            if sample["batch"] == batch_index + 1
                        ]
                    ),
                },
            )

            if votes and not voted and visible_batch_ids:
                vote_target = _choose_vote_target(dashboard)
                vote_sync_before = student.count("vote_sync")
                for client_token in ("golden-a", "golden-b", "golden-c"):
                    await _cast_vote(
                        control,
                        base_url=base_url,
                        session_id=app_session_id,
                        message_id=vote_target,
                        client_token=client_token,
                        events_path=events_path,
                    )
                await student.wait_for_event_count(
                    "vote_sync", vote_sync_before + 1, vote_timeout
                )
                voted = True
            elif votes and voted and not duplicate_voted and batch_index == 1:
                if vote_target is None:
                    raise RunnerError("duplicate vote target is missing")
                duplicate = await _cast_vote(
                    control,
                    base_url=base_url,
                    session_id=app_session_id,
                    message_id=vote_target,
                    client_token="golden-a",
                    events_path=events_path,
                )
                body = duplicate.get("body")
                if not isinstance(body, dict) or body.get("status") != "already_voted":
                    raise RunnerError(
                        "duplicate vote was not reported as already_voted: "
                        f"{body!r}"
                    )
                duplicate_voted = True

        snapshot = await fetch_snapshot(
            database_path=database_path,
            app_session_id=app_session_id,
            id_map=id_map,
            batch_durations_seconds=batch_durations,
            dashboard_events=dashboard.count("dashboard_update"),
            errors=run_errors,
            latency_samples=latency_samples,
        )
        _write_json(snapshot_path, snapshot)

        report = evaluate_run(dataset, snapshot)
        streams = _stream_summary(dashboard, student)
        report["streams"] = streams
        _apply_stream_checks(report, streams)
        report["meta_path"] = str(meta_path)
        _write_json(report_path, report)
        report_markdown_path.write_text(
            render_markdown_report(report, meta), encoding="utf-8"
        )
        meta["status"] = report["status"]
        meta["report_path"] = str(report_path)
        meta["report_markdown_path"] = str(report_markdown_path)
        meta["snapshot_path"] = str(snapshot_path)
        meta["vote_target"] = vote_target
        return report

    except Exception as exc:
        run_errors.append(f"{type(exc).__name__}: {exc}")
        meta["errors"] = run_errors
        meta["status"] = "error"
        if app_session_id is not None and database_path.exists():
            try:
                snapshot = await fetch_snapshot(
                    database_path=database_path,
                    app_session_id=app_session_id,
                    id_map=id_map,
                    batch_durations_seconds=batch_durations,
                    dashboard_events=dashboard.count("dashboard_update")
                    if dashboard
                    else 0,
                    errors=run_errors,
                    latency_samples=latency_samples,
                )
                _write_json(snapshot_path, snapshot)
                partial = evaluate_run(dataset, snapshot)
                partial["status"] = "fail"
                partial["issues"].append(f"runner aborted: {exc}")
                partial["streams"] = _stream_summary(dashboard, student)
                _write_json(report_path, partial)
                report_markdown_path.write_text(
                    render_markdown_report(partial, meta), encoding="utf-8"
                )
                meta["report_path"] = str(report_path)
                meta["report_markdown_path"] = str(report_markdown_path)
                meta["snapshot_path"] = str(snapshot_path)
                report = partial
            except Exception as artifact_exc:  # noqa: BLE001 — keep original error
                run_errors.append(
                    f"partial artifact generation failed: "
                    f"{type(artifact_exc).__name__}: {artifact_exc}"
                )
        raise RunnerError(
            f"golden run failed: {exc}\n\nserver log tail:\n"
            + _log_tail(log_path)
        ) from exc

    finally:
        if dashboard is not None:
            await dashboard.stop()
        if student is not None:
            await student.stop()
        if control is not None:
            await control.aclose()
        if process is not None and log_file is not None:
            await stop_app_process(process, log_file)
        meta["finished_at"] = utc_now()
        meta["duration_seconds"] = round(
            time.monotonic() - started_monotonic, 3
        )
        if report is not None:
            meta["status"] = report["status"]
        meta["errors"] = run_errors
        _write_json(meta_path, meta)
        if report is not None:
            report_markdown_path.write_text(
                render_markdown_report(report, meta), encoding="utf-8"
            )


def default_output_dir(session_id: str) -> Path:
    """Return a timestamped output directory below results/dev."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return REPO_ROOT / "evaluation" / "golden_run" / "results" / "dev" / (
        f"{session_id}_{stamp}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one golden-run dataset against the live feedback app."
    )
    parser.add_argument("dataset", type=Path, help="Path to the labelled dataset JSON")
    parser.add_argument(
        "--prompt",
        type=Path,
        default=None,
        help="Optional generator prompt file to hash and archive",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Artifact directory (default: timestamped results/dev folder)",
    )
    parser.add_argument(
        "--no-votes",
        action="store_true",
        help="Skip the vote/vote_sync checks",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the dataset and print its stats without starting the app",
    )
    parser.add_argument(
        "--batch-timeout",
        type=float,
        default=BATCH_TIMEOUT_SECONDS,
        help="Seconds to wait for one batch to be processed",
    )
    parser.add_argument(
        "--ready-timeout",
        type=float,
        default=READY_TIMEOUT_SECONDS,
        help="Seconds to wait for app startup and the initial dashboard snapshot",
    )
    parser.add_argument(
        "--vote-timeout",
        type=float,
        default=VOTE_TIMEOUT_SECONDS,
        help="Seconds to wait for a vote_sync event",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    dataset = load_dataset(args.dataset)
    if args.validate_only:
        errors = validate_dataset(dataset)
        if errors:
            print("Dataset validation failed:", file=sys.stderr)
            for error in errors:
                print(f"- {error}", file=sys.stderr)
            return 1
        print("Dataset valid.")
        print(json.dumps(dataset_stats(dataset), ensure_ascii=False, indent=2))
        return 0

    output_dir = args.output_dir or default_output_dir(str(dataset["session_id"]))
    try:
        report = asyncio.run(
            run_golden(
                args.dataset,
                output_dir,
                prompt_path=args.prompt,
                votes=not args.no_votes,
                batch_timeout=args.batch_timeout,
                ready_timeout=args.ready_timeout,
                vote_timeout=args.vote_timeout,
            )
        )
    except RunnerError as exc:
        print(f"\n{exc}", file=sys.stderr)
        print(f"\nArtifacts: {output_dir}", file=sys.stderr)
        return 1

    print(f"\nGolden run finished: {output_dir}")
    print(f"Status: {report['status']}")
    for issue in report.get("issues", []):
        print(f"- {issue}")
    print(f"Report: {output_dir / 'REPORT_DEV.md'}")
    return 0 if report["status"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
