# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import logging
import os
from collections.abc import AsyncIterator

from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.routing import APIRoute
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner

from app.app_utils import services
from app.app_utils.a2a import attach_a2a_routes
from app.app_utils.telemetry import setup_telemetry
from app.app_utils.typing import Feedback
from app.expense_agent.api import load_reviewers, router
from app.expense_agent.store import ExpenseStore

# Configure standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("ambient_agent")

load_dotenv()
os.environ.setdefault("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "false")
if os.getenv("EXPENSE_CLOUD_TELEMETRY") == "true":
    setup_telemetry()
allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.agent import app as adk_app
    from app.agent import root_agent

    app.state.expense_app = adk_app
    app.state.expense_store = ExpenseStore.from_environment()
    app.state.reviewers = load_reviewers()
    app.state.local_demo = os.getenv("EXPENSE_LOCAL_DEMO") == "true"
    app.state.push_token = os.getenv("EXPENSE_PUSH_TOKEN")

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=InMemoryTaskStore(),
        rpc_path=f"/a2a/{adk_app.name}",
    )
    yield


def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback.

    Args:
        feedback: The feedback data to log

    Returns:
        Success message
    """
    logger.info("Feedback received with score %s", feedback.score)
    return {"status": "success"}


def create_app() -> FastAPI:
    app = get_fast_api_app(
        agents_dir=AGENT_DIR,
        web=True,
        artifact_service_uri=services.ARTIFACT_SERVICE_URI,
        allow_origins=allow_origins,
        session_service_uri=services.SESSION_SERVICE_URI,
        otel_to_cloud=False,
        lifespan=lifespan,
    )
    app.title = "ambient-expense-agent"
    app.description = "API for interacting with the Agent ambient-expense-agent"
    # The expense queue owns the home page. The ADK console stays at /dev-ui/.
    app.router.routes[:] = [
        route
        for route in app.router.routes
        if not (
            isinstance(route, APIRoute)
            and route.path == "/"
            and route.methods == {"GET"}
        )
    ]
    app.include_router(router)
    app.add_api_route("/feedback", collect_feedback, methods=["POST"])
    return app


app = create_app()


# Main execution
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
