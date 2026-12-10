"""Process one delivery of a pending per-persona reply job."""

import logging
import time

import httpx

logger = logging.getLogger("dead_community.replies")
MAX_ATTEMPTS = 5
TEMPORARY_STATUS = {429, 502, 503, 504}


class TemporaryModelError(RuntimeError):
    def __init__(self, message="Model temporarily unavailable"):
        super().__init__(message)


def retry_delay(attempt) -> float:
    return min(2.0 ** attempt, 30.0)


def process_reply(board, target, role, load_model, attempt=1):
    job = board.next_job(target, role)
    if job is None:
        return

    # Count first-use model loading in both local and queue reply latency.
    started = time.monotonic()
    try:
        model = load_model()
        answer, sources = model(role, dict(job[2], _target_id=target))
    except Exception as exc:
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        temporary = isinstance(exc, httpx.TransportError) or status in TEMPORARY_STATUS
        should_retry = temporary and attempt < MAX_ATTEMPTS
        # No endpoint payloads, user text, or credentials in error logs.
        message = "target=%s persona=%s attempt=%s exception=%s"
        fields = (target, role, attempt, type(exc).__name__)
        if status is not None:
            message += " status=%s"
            fields += (status,)
        logger.warning(message, *fields)
        # 실패 사유를 먼저 남긴 뒤 닫는다 (finish가 예외를 내도 로그는 남는다).
        if not should_retry:
            board.finish(target, role)
        if should_retry:
            raise TemporaryModelError() from None
        return

    # An at-least-once redelivery can only commit one reply per pending job.
    board.finish(target, role, answer, sources, getattr(model, "model", None),
                 round((time.monotonic() - started) * 1000))
