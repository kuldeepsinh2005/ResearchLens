"""Centralized QA-2 structural limits, policy defaults, and planned runtime budgets.

All runtime budgets below are declarative configuration constants only.
Runtime enforcement belongs to QA-3 (execution) and QA-4 (orchestration).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Structural complexity limits (enforced by QA-2 validators)
# ---------------------------------------------------------------------------

MAX_DAG_NODES: int = 8
MAX_TRAVERSAL_DEPTH: int = 2
MAX_IN_LIST_ITEMS: int = 50
MAX_GROUP_BY_FIELDS: int = 3
MAX_PROJECT_FIELDS: int = 20

# ---------------------------------------------------------------------------
# Planned runtime budgets (declarative only — enforced in QA-3 / QA-4)
# ---------------------------------------------------------------------------

MAX_REPAIR_ATTEMPTS: int = 1
MAX_INTERMEDIATE_RECORDS: int = 500
MAX_OUTPUT_PUBLICATIONS: int = 20
MAX_OUTPUT_FACULTY: int = 10
MAX_OUTPUT_TABLE_ROWS: int = 25
MAX_AGENT_ITERATIONS: int = 3
DB_STATEMENT_TIMEOUT_MS: int = 3000
OVERALL_REQUEST_TIMEOUT_S: float = 90.0
MAX_EVIDENCE_CHARS: int = 10000

# ---------------------------------------------------------------------------
# Uncalibrated retrieval threshold slots (do NOT calibrate in QA-2)
# ---------------------------------------------------------------------------

PUBLICATION_VECTOR_MIN_SIMILARITY: float | None = None
FACULTY_VECTOR_MIN_SIMILARITY: float | None = None

# ---------------------------------------------------------------------------
# Default author & ranking policy constants
# ---------------------------------------------------------------------------

DEFAULT_AUTHOR_SCOPE: str = "ALL"  # Include DDU faculty and external listed authors, tagged distinctly.
DEFAULT_RANK_BY: str = "RAW_WITH_APPROVED"  # Rank by raw listed authorship while reporting approved DDU count separately.
DEFAULT_TIME_ZONE: str = "Asia/Kolkata"  # Relative dates resolve later via django.utils.timezone.localdate().
