"""Run each ambient expense in an isolated, restartable ADK invocation."""

from contextlib import aclosing, asynccontextmanager

from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

from app.expense_agent.review_queue import (
    AMBIENT_RUN,
    REVIEW_INTERRUPT,
    review_checkpoint,
)
from app.expense_agent.workflow import (
    Decision,
    Outcome,
    PreparedExpense,
    decision_message,
    expense_message,
)

USER_ID = "pubsub-user"


@asynccontextmanager
async def run_ambient(runner: Runner, **options):
    token = AMBIENT_RUN.set(True)
    try:
        async with aclosing(runner.run_async(user_id=USER_ID, **options)) as events:
            yield events
    finally:
        AMBIENT_RUN.reset(token)


async def evaluate_expense(
    app: App, session_id: str, prepared: PreparedExpense
) -> tuple[Outcome, dict | None]:
    service = InMemorySessionService()
    await service.create_session(
        app_name=app.name,
        user_id=USER_ID,
        session_id=session_id,
        state={
            "ingress_redactions": prepared.redacted_categories,
            "ingress_security_event": prepared.security_event,
        },
    )
    runner = Runner(app=app, session_service=service)
    invocation_id = None
    outcome = None
    async with run_ambient(
        runner, session_id=session_id, new_message=expense_message(prepared.expense)
    ) as events:
        async for event in events:
            if REVIEW_INTERRUPT in (event.long_running_tool_ids or ()):
                invocation_id = event.invocation_id
            if final := event.actions.state_delta.get("final_outcome"):
                outcome = Outcome.model_validate(final)

    if invocation_id is not None:
        session = await service.get_session(
            app_name=app.name, user_id=USER_ID, session_id=session_id
        )
        summary = Outcome.model_validate(session.state["review_summary"])
        return summary, review_checkpoint(session.events, invocation_id)
    if outcome is None or outcome.decision != "approved":
        raise RuntimeError("Workflow did not produce an approval or request a review")
    return outcome, None


async def resume_expense(
    app: App, session_id: str, checkpoint: dict, decision: Decision
) -> Outcome:
    service = InMemorySessionService()
    session = await service.create_session(
        app_name=app.name,
        user_id=USER_ID,
        session_id=session_id,
    )
    for event in checkpoint["events"]:
        await service.append_event(session, Event.model_validate(event))

    runner = Runner(app=app, session_service=service)
    outcome = None
    async with run_ambient(
        runner,
        session_id=session_id,
        invocation_id=checkpoint["invocation_id"],
        new_message=decision_message(decision),
    ) as events:
        async for event in events:
            if final := event.actions.state_delta.get("final_outcome"):
                outcome = Outcome.model_validate(final)

    expected = "approved" if decision == "approve" else "rejected"
    if outcome is None or outcome.decision != expected:
        raise RuntimeError("Workflow did not record the requested decision")
    return outcome
