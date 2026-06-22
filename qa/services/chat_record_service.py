import time
from typing import Any, Dict, Optional

from qa.models import ChatRecord


MAX_QUERY_LENGTH = 255


def now_ms() -> int:
    return int(time.perf_counter() * 1000)


def elapsed_ms(start_ms: int) -> int:
    return max(now_ms() - start_ms, 0)


def _short_text(value: Any, max_length: int = MAX_QUERY_LENGTH) -> str:
    if value is None:
        return ""

    text = str(value).strip()
    return text[:max_length]


def create_success_record(
    *,
    question: str,
    result: Dict[str, Any],
    duration_ms: int,
) -> ChatRecord:
    fallback_result = result.get("fallback_result") or {}
    debug = result.get("debug") or {}

    return ChatRecord.objects.create(
        question=question,
        answer=result.get("answer", ""),
        route=_short_text(result.get("route"), 50),
        vector_query=_short_text(
            result.get("vector_query") or debug.get("vector_query")
        ),
        graph_query=_short_text(
            result.get("graph_query") or debug.get("graph_query")
        ),
        vector_result_count=int(debug.get("vector_result_count") or 0),
        graph_result_count=int(debug.get("graph_result_count") or 0),
        reference_count=int(debug.get("reference_count") or 0),
        fallback_risk_level=_short_text(
            fallback_result.get("risk_level"),
            50,
        ),
        fallback_reason=fallback_result.get("reason", ""),
        duration_ms=duration_ms,
    )


def create_error_record(
    *,
    question: Optional[str],
    error: Exception,
    duration_ms: int,
) -> Optional[ChatRecord]:
    if not question:
        return None

    return ChatRecord.objects.create(
        question=question,
        route="error",
        duration_ms=duration_ms,
        error=str(error),
    )
