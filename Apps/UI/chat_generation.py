# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterator
from queue import Queue
from typing import Any
from uuid import UUID

from django.db import close_old_connections, connections, transaction
from django.utils import timezone

from API.generation_cancellation import cancellation_scope
from API.generation_metrics import GenerationMetrics
from Apps.Data.models import Chat, ChatGeneration, Message

logger = logging.getLogger(__name__)
Status = ChatGeneration.Status
ACTIVE_STATUSES = (Status.QUEUED, Status.RUNNING)

# Serialize submission transactions and their publication to the SQLite-backed queue.
submission_lock = threading.Lock()
_jobs_lock = threading.Lock()
_jobs: dict[UUID, ChatJob] = {}
_queue: Queue[tuple[ChatJob, Callable[[ChatJob], Iterator[str]]]] = Queue()
_worker: threading.Thread | None = None


# A queued turn and its live stream, which exists independently of HTTP subscribers.
class ChatJob:
    # Keep launch controls and live output in memory for the lifetime of the task.
    def __init__(self, record: ChatGeneration, engine: str):
        self.record = record
        self.engine = engine
        self.cancelled = threading.Event()
        self.error = ""
        self.result: tuple[str, list[dict[str, Any]]] | None = None
        self.metrics = GenerationMetrics()
        self.compression: dict[str, Any] | None = None
        self.research_session_id = ""
        self._changed = threading.Condition()
        self._status = Status.QUEUED
        self._chunks: list[str] = []
        self._offset = 0

    # Publish a fragment to all subscribers without waiting for any of them to read it.
    def append(self, text: str) -> None:
        with self._changed:
            self._chunks.append(text)
            self._changed.notify_all()

    # Replace the streamed draft when a compressed context starts a new attempt on the same row.
    def replace_draft(self) -> None:
        with self._changed:
            self._offset += len(self._chunks) + 1
            self._chunks.clear()
            self._changed.notify_all()

    # Wake subscribers after a state change, including the final database commit.
    def set_status(self, status: str) -> None:
        with self._changed:
            self._status = status
            self._changed.notify_all()

    # Commit a checkpoint while the generation and its assistant message still exist.
    def save_checkpoint(self, content: str, transcript: list[dict[str, Any]]) -> None:
        with submission_lock:
            Message.objects.filter(pk=self.record.assistant_message_id).update(
                content=content, llm_transcript=transcript, generation_metrics=self.metrics.snapshot(),
            )

    # Bind the research checkpoint to the job so startup recovery can close its old controls.
    def save_research_checkpoint(self, session_id: str, transcript: list[dict[str, Any]]) -> None:
        self.research_session_id = session_id
        with submission_lock, transaction.atomic():
            ChatGeneration.objects.filter(pk=self.record.pk).update(research_session_id=session_id)
            Message.objects.filter(pk=self.record.assistant_message_id).update(llm_transcript=transcript)

    # Read a contiguous sequence of fragments and emit keepalives while the engine is quiet.
    def events(self, cursor: int) -> Iterator[dict[str, Any]]:
        status = None
        while True:
            with self._changed:
                self._changed.wait_for(
                    lambda: self._status != status or cursor != self._offset + len(self._chunks),
                    timeout=10,
                )
                end = self._offset + len(self._chunks)
                reset = cursor < self._offset or cursor > end
                start = 0 if reset else cursor - self._offset
                event = {
                    "status": self._status,
                    "cursor": end,
                    "reset": reset,
                    "text": "".join(self._chunks[start:]),
                }
                cursor, status = end, self._status
            yield event
            if status not in ACTIVE_STATUSES:
                return


# Expose the job to its subscribers and start the single worker when the first turn is accepted.
def enqueue(record: ChatGeneration, engine: str, run: Callable[[ChatJob], Iterator[str]]) -> None:
    global _worker

    with _jobs_lock:
        job = ChatJob(record, engine)
        _jobs[record.pk] = job
        _queue.put((job, run))
        if _worker is None:
            _worker = threading.Thread(target=_work, name="aslm-chat-generation", daemon=True)
            _worker.start()


# Consume the engine stream on a thread that is independent of page requests.
def _work() -> None:
    while True:
        job, run = _queue.get()
        try:
            close_old_connections()
            _execute(job, run)
        except Exception:
            logger.exception("Could not finalize chat generation %s", job.record.pk)
            try:
                ChatGeneration.objects.filter(pk=job.record.pk, status__in=ACTIVE_STATUSES).update(
                    status=Status.INTERRUPTED,
                )
            except Exception:
                # The last committed checkpoint remains available even if storage is unavailable.
                logger.exception("Could not mark generation %s as interrupted", job.record.pk)
            job.set_status(Status.INTERRUPTED)
        finally:
            with _jobs_lock:
                _jobs.pop(job.record.pk, None)
            connections.close_all()
            _queue.task_done()


# Run one accepted turn and commit the final content and outcome before notifying its subscribers.
def _execute(job: ChatJob, run: Callable[[ChatJob], Iterator[str]]) -> None:
    record = job.record
    with submission_lock:
        started = not job.cancelled.is_set() and ChatGeneration.objects.filter(
            pk=record.pk, status=Status.QUEUED,
        ).update(status=Status.RUNNING)
    if started:
        job.set_status(Status.RUNNING)
        try:
            with cancellation_scope(job.cancelled):
                for text in run(job):
                    job.append(text)
        except Exception as exc:
            from Apps.API.views import _format_runtime_error

            if not job.cancelled.is_set():
                logger.exception("Chat generation %s failed", record.pk)
                job.error = _format_runtime_error(job.engine, exc) or type(exc).__name__

    status = Status.COMPLETED
    if job.cancelled.is_set():
        status = Status.CANCELLED
    elif job.error:
        status = Status.FAILED

    with submission_lock, transaction.atomic():
        # A cancelled queued turn or a deleted chat may have been finalized by the request thread.
        changed = ChatGeneration.objects.filter(pk=record.pk, status__in=ACTIVE_STATUSES).update(
            status=status, error=job.error if status == Status.FAILED else "",
        )
        if changed and job.result is not None:
            content, transcript = job.result
            Message.objects.filter(pk=record.assistant_message_id).update(
                content=content, llm_transcript=transcript, generation_metrics=job.metrics.snapshot(),
            )
        if changed:
            Chat.objects.filter(pk=record.user_message.chat_id).update(updated_at=timezone.now())
    job.set_status(status if changed else Status.CANCELLED)


# Stop an accepted turn, using its own tool and research session IDs.
def cancel(record: ChatGeneration) -> None:
    from API import mcp as tools
    from Tools.deep_research import control as research

    with _jobs_lock:
        job = _jobs.get(record.pk)
        if job is not None:
            job.cancelled.set()

    with submission_lock:
        cancelled_before_start = ChatGeneration.objects.filter(pk=record.pk, status=Status.QUEUED).update(
            status=Status.CANCELLED,
        )
    if cancelled_before_start:
        if job is not None:
            job.set_status(Status.CANCELLED)
        return
    if job is not None:
        if job.research_session_id:
            try:
                research.submit_command(job.research_session_id, "cancel")
            except (FileNotFoundError, RuntimeError):
                # The research may have already finished by the time the cancellation arrives.
                logger.debug("Research session %s no longer accepts cancellation", job.research_session_id)
            tools.abort_active_research(job.research_session_id)
        tools.abort_active_tools(record.pk.hex)


# Return the live producer, if the accepted turn is still owned by this process.
def find_job(generation_id: UUID) -> ChatJob | None:
    with _jobs_lock:
        return _jobs.get(generation_id)


# Mark work left by the previous process while retaining its last committed transcript.
def recover_interrupted() -> None:
    from Tools.deep_research import control as research

    pending = ChatGeneration.objects.filter(status__in=ACTIVE_STATUSES)
    session_ids = list(pending.exclude(research_session_id="").values_list("research_session_id", flat=True))
    for session_id in session_ids:
        try:
            snapshot = research.read_state(session_id)
            if snapshot and not research.is_terminal_status(snapshot.get("status")):
                status = "partial" if snapshot.get("report") else "failed"
                research.update_state(
                    session_id, status=status, phase="done", can_edit=False, can_approve=False, can_stop=False,
                )
        except (OSError, ValueError):
            # Keep the chat recoverable even if a separate research checkpoint is unavailable.
            logger.exception("Could not recover research session %s", session_id)
    pending.update(status=Status.INTERRUPTED)


# Encode an event as one line so network chunk boundaries cannot split JSON records logically.
def encode_event(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"
