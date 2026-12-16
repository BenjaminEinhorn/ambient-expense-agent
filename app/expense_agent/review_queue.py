"""Persist expenses and review checkpoints from interactive ADK runs."""

import asyncio
from contextvars import ContextVar
from hashlib import sha256

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from app.expense_agent.store import ExpenseStore

REVIEW_INTERRUPT = "expense_decision"
AMBIENT_RUN: ContextVar[bool] = ContextVar("ambient_expense_run", default=False)


def review_checkpoint(events: list[Event], invocation_id: str) -> dict:
    return {
        "invocation_id": invocation_id,
        "events": [
            event.model_dump(mode="json")
            for event in events
            if event.invocation_id == invocation_id
        ],
    }


class RecordInteractiveExpenses(BasePlugin):
    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Event
    ) -> Event | None:
        if AMBIENT_RUN.get() or event.partial:
            return None

        expense_id = sha256(event.invocation_id.encode()).hexdigest()[:32]
        if REVIEW_INTERRUPT in (event.long_running_tool_ids or ()):
            events = [
                previous
                for previous in invocation_context.session.events
                if previous.invocation_id == event.invocation_id
            ]
            outcome = next(
                previous.actions.state_delta["review_summary"]
                for previous in reversed(events)
                if "review_summary" in previous.actions.state_delta
            )
            checkpoint = review_checkpoint([*events, event], event.invocation_id)
        elif (outcome := event.actions.state_delta.get("final_outcome")) and outcome[
            "decision"
        ] != "pending":
            checkpoint = None
        else:
            return None

        await asyncio.to_thread(
            save_interactive_expense, expense_id, outcome, checkpoint
        )
        event.actions.state_delta["expense_id"] = expense_id
        if event.content is not None:
            event.content.parts = [
                *(event.content.parts or []),
                types.Part(
                    text=f"Expense ID: {expense_id}. View the expense queue at /expenses."
                ),
            ]
        return event


def save_interactive_expense(
    expense_id: str, outcome: dict, checkpoint: dict | None
) -> None:
    ExpenseStore.from_environment().record_interactive(expense_id, outcome, checkpoint)
