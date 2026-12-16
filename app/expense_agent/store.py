"""Durable ambient intake, workflow checkpoints, and review outcomes."""

import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


class ExpenseStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS expenses (
                    expense_id TEXT PRIMARY KEY,
                    subscription TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    input TEXT NOT NULL,
                    status TEXT NOT NULL,
                    claim TEXT,
                    lease_until REAL NOT NULL DEFAULT 0,
                    result TEXT,
                    checkpoint TEXT,
                    reviewer TEXT,
                    decided_at TEXT,
                    UNIQUE(subscription, message_id)
                )
            """)
            db.execute(
                "CREATE INDEX IF NOT EXISTS pending_expenses ON expenses(status, expense_id)"
            )

    @classmethod
    def from_environment(cls) -> "ExpenseStore":
        return cls(Path(os.getenv("EXPENSE_DB_PATH", "expense-data/expenses.sqlite3")))

    def record_interactive(
        self, expense_id: str, outcome: dict, checkpoint: dict | None
    ) -> None:
        with closing(self.connect()) as db, db:
            db.execute(
                """INSERT INTO expenses (
                    expense_id, subscription, message_id, input, status, result, checkpoint, decided_at
                ) VALUES (?, 'playground', ?, '{}', ?, ?, ?, ?)
                ON CONFLICT(expense_id) DO NOTHING""",
                (
                    expense_id,
                    expense_id,
                    outcome["decision"],
                    json.dumps(outcome),
                    json.dumps(checkpoint) if checkpoint is not None else None,
                    datetime.now(UTC).isoformat() if checkpoint is None else None,
                ),
            )

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        return db

    def claim_delivery(
        self, subscription: str, message_id: str, submission: dict
    ) -> tuple[sqlite3.Row, str | None]:
        payload = json.dumps(submission, sort_keys=True)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO expenses (expense_id, subscription, message_id, input, status)
                   VALUES (?, ?, ?, ?, 'processing')
                   ON CONFLICT(subscription, message_id) DO NOTHING""",
                (uuid4().hex, subscription, message_id, payload),
            )
            row = db.execute(
                "SELECT * FROM expenses WHERE subscription = ? AND message_id = ?",
                (subscription, message_id),
            ).fetchone()
            now = time.time()
            if (
                row["status"] != "processing"
                or row["lease_until"] > now
                or row["input"] != payload
            ):
                return row, None

            claim = uuid4().hex
            db.execute(
                "UPDATE expenses SET claim = ?, lease_until = ? WHERE expense_id = ?",
                (claim, now + 120, row["expense_id"]),
            )
            return row, claim

    def discard_delivery(self, expense_id: str, claim: str) -> None:
        """Remove a claimed draft that could not be turned into a valid expense."""
        with closing(self.connect()) as db, db:
            db.execute(
                "DELETE FROM expenses WHERE expense_id = ? AND claim = ?",
                (expense_id, claim),
            )

    def release_delivery(self, expense_id: str, claim: str) -> None:
        with closing(self.connect()) as db, db:
            db.execute(
                "UPDATE expenses SET lease_until = 0, claim = NULL WHERE expense_id = ? AND claim = ?",
                (expense_id, claim),
            )

    def finish_delivery(
        self, expense_id: str, claim: str, result: dict, checkpoint: dict | None
    ) -> sqlite3.Row | None:
        with closing(self.connect()) as db, db:
            return db.execute(
                """UPDATE expenses
                   SET status = ?, result = ?, checkpoint = ?, decided_at = ?, lease_until = 0, claim = NULL
                   WHERE expense_id = ? AND claim = ?
                   RETURNING *""",
                (
                    result["decision"],
                    json.dumps(result),
                    json.dumps(checkpoint) if checkpoint is not None else None,
                    datetime.now(UTC).isoformat() if checkpoint is None else None,
                    expense_id,
                    claim,
                ),
            ).fetchone()

    def get(self, expense_id: str) -> sqlite3.Row | None:
        with closing(self.connect()) as db:
            return db.execute(
                "SELECT * FROM expenses WHERE expense_id = ?", (expense_id,)
            ).fetchone()

    def pending(self, after: str, limit: int) -> list[sqlite3.Row]:
        with closing(self.connect()) as db:
            return db.execute(
                """SELECT expense_id, subscription, status, result, reviewer, decided_at
                   FROM expenses
                   WHERE status = 'pending'
                     AND rowid > COALESCE((SELECT rowid FROM expenses WHERE expense_id = ?), 0)
                   ORDER BY rowid LIMIT ?""",
                (after, limit),
            ).fetchall()

    def recent(self, before: str, limit: int) -> list[sqlite3.Row]:
        with closing(self.connect()) as db:
            return db.execute(
                """SELECT expense_id, subscription, status, result, reviewer, decided_at
                   FROM expenses
                   WHERE ? = '' OR rowid < (SELECT rowid FROM expenses WHERE expense_id = ?)
                   ORDER BY rowid DESC LIMIT ?""",
                (before, before, limit),
            ).fetchall()

    def decide(
        self, expense_id: str, reviewer: str, decided_at: str, outcome: dict
    ) -> sqlite3.Row | None:
        with closing(self.connect()) as db, db:
            return db.execute(
                """UPDATE expenses
                   SET status = ?, result = ?, checkpoint = NULL, reviewer = ?, decided_at = ?
                   WHERE expense_id = ? AND status = 'pending'
                   RETURNING *""",
                (
                    outcome["decision"],
                    json.dumps(outcome),
                    reviewer,
                    decided_at,
                    expense_id,
                ),
            ).fetchone()
