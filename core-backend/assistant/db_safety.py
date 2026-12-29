"""Transaction-local PostgreSQL timeout and TestCase-savepoint-safe DB helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import time

from django.db import DatabaseError, OperationalError, connection, transaction

from assistant.config import DB_STATEMENT_TIMEOUT_MS

from .runtime_types import QueryTimeoutError

_PG_QUERY_CANCELED_SQLSTATE = "57014"


def _is_query_timeout_error(exc: BaseException) -> bool:
    """Detect PostgreSQL statement_timeout (SQLSTATE 57014 / QueryCanceled)."""
    cause = getattr(exc, "__cause__", None) or exc
    pgcode = getattr(cause, "pgcode", None) or getattr(cause, "sqlstate", None)
    if pgcode == _PG_QUERY_CANCELED_SQLSTATE:
        return True
    name = type(cause).__name__.lower()
    if "querycanceled" in name or "querycancelled" in name:
        return True
    msg = str(exc).lower()
    return "statement timeout" in msg or "canceling statement due to statement timeout" in msg


def _is_connection_usable() -> bool:
    return not connection.needs_rollback


@contextmanager
def read_only_timeout_block(timeout_ms: int = DB_STATEMENT_TIMEOUT_MS) -> Iterator[None]:
    """Execute read-only ORM queries under a savepoint-scoped PostgreSQL statement_timeout.

    Design invariants:
      - Never call embedding HTTP requests inside this block.
      - Uses `transaction.atomic()` so it works safely inside Django TestCase savepoints.
      - Preserves and restores the prior `statement_timeout` via `set_config(..., true)` so
        `RELEASE SAVEPOINT` never leaks `3000ms` into subsequent outer-transaction queries.
      - Translates SQLSTATE 57014 into `QueryTimeoutError` after the savepoint rolls back,
        keeping the outer TestCase transaction unpoisoned.
    """
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
        timeout_ms = DB_STATEMENT_TIMEOUT_MS

    is_pg = connection.vendor == "postgresql"
    prev_timeout: str | None = None

    try:
        with transaction.atomic():
            if is_pg:
                with connection.cursor() as cursor:
                    cursor.execute("SHOW statement_timeout")
                    row = cursor.fetchone()
                    prev_timeout = row[0] if row else "0"
                    cursor.execute("SELECT set_config('statement_timeout', %s, true)", [f"{timeout_ms}ms"])
            try:
                yield
            finally:
                if is_pg and prev_timeout is not None and _is_connection_usable():
                    try:
                        with connection.cursor() as cursor:
                            cursor.execute(
                                "SELECT set_config('statement_timeout', %s, true)",
                                [prev_timeout],
                            )
                    except DatabaseError:
                        # Savepoint is about to roll back anyway.
                        pass
    except OperationalError as exc:
        if _is_query_timeout_error(exc):
            raise QueryTimeoutError(
                f"Database query exceeded statement_timeout ({timeout_ms}ms)."
            ) from exc
        raise
    except DatabaseError as exc:
        if _is_query_timeout_error(exc):
            raise QueryTimeoutError(
                f"Database query exceeded statement_timeout ({timeout_ms}ms)."
            ) from exc
        raise


def elapsed_ms(started_monotonic: float) -> float:
    return round((time.monotonic() - started_monotonic) * 1000.0, 2)
