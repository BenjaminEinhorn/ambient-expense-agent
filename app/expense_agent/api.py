"""HTTP entry points for Pub/Sub deliveries and authorized human review."""

import asyncio
import hmac
import json
import logging
import os
import sqlite3
from datetime import UTC, date, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from app.expense_agent.ambient import evaluate_expense, resume_expense
from app.expense_agent.extraction import ExpenseNote, ExtractionUnavailable
from app.expense_agent.workflow import (
    PreparedExpense,
    ReviewDecision,
    extract_expense,
    parse_submission,
    prepare_expense,
    prepare_expense_note,
    validate_expense,
)

router = APIRouter()
logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)
MAX_PUSH_BYTES = 64 * 1024
WORKFLOW_TIMEOUT = 45
BearerCredentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]


class ExpenseEntry(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    amount: str = Field(min_length=1, max_length=16)
    submitter: str = Field(min_length=1, max_length=256)
    category: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=1200)
    date: date


def load_reviewers() -> dict[str, str]:
    try:
        reviewers = json.loads(os.getenv("EXPENSE_REVIEWER_TOKENS", "{}"))
    except ValueError:
        raise ValueError("EXPENSE_REVIEWER_TOKENS must be a JSON object") from None

    if not isinstance(reviewers, dict) or any(
        not name.strip()
        or not isinstance(token, str)
        or len(token) < 32
        or not token.isascii()
        or any(not 33 <= ord(character) <= 126 for character in token)
        for name, token in reviewers.items()
    ):
        raise ValueError(
            "Configure nonempty reviewer names and printable tokens of at least 32 characters"
        )
    if len(set(reviewers.values())) != len(reviewers):
        raise ValueError("Each reviewer must have a distinct token")
    if os.getenv("EXPENSE_PUSH_TOKEN") in reviewers.values():
        raise ValueError("The push token must differ from every reviewer token")
    return reviewers


def require_reviewer(request: Request, credentials: BearerCredentials) -> str:
    if (
        request.app.state.local_demo
        and request.client is not None
        and request.client.host in {"127.0.0.1", "::1"}
        and request.url.hostname in {"127.0.0.1", "::1", "localhost"}
    ):
        return "Local demo"
    reviewers = request.app.state.reviewers
    if not reviewers:
        raise HTTPException(503, "Reviewer authentication is not configured")

    if credentials:
        supplied = credentials.credentials.encode("utf-8")
        for reviewer, token in reviewers.items():
            if hmac.compare_digest(supplied, token.encode("utf-8")):
                return reviewer
    raise HTTPException(
        401, "Reviewer credential required", headers={"WWW-Authenticate": "Bearer"}
    )


def require_submission_access(request: Request, credentials: BearerCredentials) -> None:
    push_token = request.app.state.push_token
    if push_token and (
        credentials is None
        or not hmac.compare_digest(
            credentials.credentials.encode("utf-8"), push_token.encode("utf-8")
        )
    ):
        raise HTTPException(
            401, "Push credential required", headers={"WWW-Authenticate": "Bearer"}
        )


async def read_intake(request: Request) -> dict | str:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_PUSH_BYTES:
            raise HTTPException(413, "Delivery exceeds the maximum request size")
        body.extend(chunk)
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        == "text/plain"
    ):
        try:
            return body.decode("utf-8")
        except UnicodeError:
            raise HTTPException(400, "Expense notes must use UTF-8") from None
    try:
        envelope = json.loads(body, parse_float=Decimal)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid JSON") from None
    if not isinstance(envelope, dict):
        raise HTTPException(400, "Delivery must be a JSON object")
    return envelope


def session_id(row: sqlite3.Row) -> str:
    return f"{row['subscription'].rsplit('/', 1)[-1]}-{row['expense_id']}"


def delivery_receipt(row: sqlite3.Row) -> dict:
    return {
        "status": "success",
        "expense_id": row["expense_id"],
        "session_id": session_id(row),
        "subscription": row["subscription"].rsplit("/", 1)[-1],
        "workflow_status": row["status"],
    }


def expense_detail(row: sqlite3.Row) -> dict:
    return {
        **delivery_receipt(row),
        "outcome": json.loads(row["result"]) if row["result"] else None,
        "reviewer": row["reviewer"],
        "decided_at": row["decided_at"],
    }


def delivery_info(body: dict) -> tuple[str, str, dict]:
    subscription = body.get("subscription", "default-subscription")
    if (
        not isinstance(subscription, str)
        or not 1 <= len(subscription) <= 512
        or not subscription.rsplit("/", 1)[-1]
        or any(character.isspace() for character in subscription)
    ):
        raise HTTPException(400, "Invalid subscription")
    message = body.get("message")
    if not isinstance(message, dict) or "data" not in message:
        raise HTTPException(400, "Delivery requires message.data")
    message_id = message.get("messageId", message.get("message_id", uuid4().hex))
    return subscription, message_id, message


@router.post(
    "/",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "text/plain": {"schema": {"type": "string"}},
                "application/json": {"schema": {"type": "object"}},
            },
        },
    },
)
async def submit_expense(request: Request, credentials: BearerCredentials) -> dict:
    require_submission_access(request, credentials)

    body = await read_intake(request)
    if isinstance(body, str):
        subscription = "direct-text"
        message_id = request.headers.get("Idempotency-Key", uuid4().hex)
        message = body
    else:
        subscription, message_id, message = delivery_info(body)
    try:
        submission = (
            prepare_expense_note(message)
            if isinstance(message, str)
            else parse_submission(message)
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    except RecursionError:
        raise HTTPException(422, "Invalid expense data") from None

    return await process_submission(request, subscription, message_id, submission)


async def process_submission(
    request: Request,
    subscription: str,
    message_id: str,
    submission: ExpenseNote | PreparedExpense,
) -> dict:
    if (
        not isinstance(message_id, str)
        or not message_id.strip()
        or len(message_id) > 256
    ):
        raise HTTPException(400, "Invalid message ID")

    if isinstance(submission, ExpenseNote):
        # Reserve before calling Gemini so successful retries do not use more tokens.
        payload = {
            "note_digest": sha256(submission.text.encode()).hexdigest(),
            "redacted_categories": list(submission.redacted_categories),
        }
    else:
        payload = submission.model_dump(mode="json")

    store = request.app.state.expense_store
    row, claim = await run_in_threadpool(
        store.claim_delivery, subscription, message_id, payload
    )
    if claim is None:
        if json.loads(row["input"]) != payload:
            raise HTTPException(
                409, "Message ID was already used for a different expense"
            )
        if row["status"] == "processing":
            raise HTTPException(
                503, "Delivery is being processed", headers={"Retry-After": "5"}
            )
        return delivery_receipt(row)

    expense_id = row["expense_id"]
    try:
        async with asyncio.timeout(WORKFLOW_TIMEOUT):
            try:
                prepared = (
                    await extract_expense(submission)
                    if isinstance(submission, ExpenseNote)
                    else submission
                )
            except ValueError as error:
                raise HTTPException(422, str(error)) from None
            outcome, checkpoint = await evaluate_expense(
                request.app.state.expense_app, session_id(row), prepared
            )
        committed = await run_in_threadpool(
            store.finish_delivery,
            expense_id,
            claim,
            outcome.model_dump(mode="json"),
            checkpoint,
        )
    except HTTPException:
        await run_in_threadpool(store.discard_delivery, expense_id, claim)
        raise
    except ExtractionUnavailable as error:
        await run_in_threadpool(store.release_delivery, expense_id, claim)
        raise HTTPException(503, str(error)) from None
    except Exception as error:
        logger.warning(
            "Expense %s processing failed (%s)", expense_id, type(error).__name__
        )
        await run_in_threadpool(store.release_delivery, expense_id, claim)
        raise HTTPException(
            503, "Expense processing failed. Retry this delivery."
        ) from None

    if committed is None:
        raise HTTPException(503, "Delivery claim expired. Retry this delivery.")
    return delivery_receipt(committed)


@router.get("/submit", include_in_schema=False)
def submit_expense_page() -> FileResponse:
    return FileResponse(
        Path(__file__).with_name("submit.html"),
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/submit")
async def submit_expense_entry(
    request: Request, credentials: BearerCredentials
) -> dict:
    require_submission_access(request, credentials)
    try:
        entry = ExpenseEntry.model_validate(await read_intake(request))
        if entry.submitter.casefold() == "unknown":
            raise ValueError("Enter the name of the person submitting this expense.")
        expense = prepare_expense(validate_expense(entry.model_dump(mode="json")))
    except ValidationError:
        raise HTTPException(
            422,
            "Enter a submitter, transaction date, USD amount, category, and description.",
        ) from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return await process_submission(
        request,
        "submission-form",
        request.headers.get("Idempotency-Key", uuid4().hex),
        expense,
    )


@router.post("/submit/extract")
async def extract_expense_entry(
    request: Request, credentials: BearerCredentials
) -> dict:
    require_submission_access(request, credentials)
    note = await read_intake(request)
    if not isinstance(note, str):
        raise HTTPException(415, "Send the expense note as plain text.")
    try:
        async with asyncio.timeout(WORKFLOW_TIMEOUT):
            prepared = await extract_expense(prepare_expense_note(note))
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    except ExtractionUnavailable as error:
        raise HTTPException(503, str(error)) from None
    except TimeoutError:
        raise HTTPException(503, "Expense extraction timed out. Try again.") from None
    return prepared.expense.model_dump(mode="json")


@router.get("/", include_in_schema=False)
@router.get("/expenses", include_in_schema=False)
def expense_queue_page() -> FileResponse:
    return FileResponse(
        Path(__file__).with_name("review.html"),
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/expense-ui.css", include_in_schema=False)
def expense_styles() -> FileResponse:
    return FileResponse(
        Path(__file__).with_name("expense-ui.css"), media_type="text/css"
    )


@router.get("/receipts/{expense_id}")
def expense_receipt(request: Request, expense_id: str) -> dict[str, str]:
    row = request.app.state.expense_store.get(expense_id)
    if row is None:
        raise HTTPException(404, "Expense receipt not found")
    return {"expense_id": row["expense_id"], "workflow_status": row["status"]}


@router.get("/expenses/queue", dependencies=[Depends(require_reviewer)])
def list_expenses(
    request: Request,
    before: Annotated[str, Query(max_length=32)] = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict:
    rows = request.app.state.expense_store.recent(before, limit + 1)
    return {
        "expenses": [expense_detail(row) for row in rows[:limit]],
        "next_cursor": rows[limit - 1]["expense_id"] if len(rows) > limit else None,
    }


@router.get("/expenses/pending", dependencies=[Depends(require_reviewer)])
def list_pending_expenses(
    request: Request,
    after: Annotated[str, Query(max_length=32)] = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict:
    rows = request.app.state.expense_store.pending(after, limit + 1)
    return {
        "expenses": [expense_detail(row) for row in rows[:limit]],
        "next_cursor": rows[limit - 1]["expense_id"] if len(rows) > limit else None,
    }


@router.get("/expenses/{expense_id}", dependencies=[Depends(require_reviewer)])
def get_expense(request: Request, expense_id: str) -> dict:
    row = request.app.state.expense_store.get(expense_id)
    if row is None:
        raise HTTPException(404, "Expense not found")
    return expense_detail(row)


@router.post("/expenses/{expense_id}/decision")
async def review_expense(
    request: Request,
    expense_id: str,
    review: ReviewDecision,
    reviewer: Annotated[str, Depends(require_reviewer)],
) -> dict:
    store = request.app.state.expense_store
    row = await run_in_threadpool(store.get, expense_id)
    if row is None:
        raise HTTPException(404, "Expense not found")

    expected = "approved" if review.decision == "approve" else "rejected"
    if row["status"] == "pending":
        try:
            async with asyncio.timeout(WORKFLOW_TIMEOUT):
                outcome = await resume_expense(
                    request.app.state.expense_app,
                    session_id(row),
                    json.loads(row["checkpoint"]),
                    review.decision,
                )
        except Exception as error:
            logger.warning(
                "Expense %s review failed (%s)", expense_id, type(error).__name__
            )
            raise HTTPException(
                503, "Review could not be recorded. Retry the decision."
            ) from None

        decided = await run_in_threadpool(
            store.decide,
            expense_id,
            reviewer,
            datetime.now(UTC).isoformat(),
            outcome.model_dump(mode="json"),
        )
        if decided is not None:
            return expense_detail(decided)
        row = await run_in_threadpool(store.get, expense_id)

    if row["status"] == expected and row["reviewer"] == reviewer:
        return expense_detail(row)
    raise HTTPException(409, "Expense is no longer pending review")
