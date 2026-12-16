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

import base64
import json
import logging
import uuid
from collections.abc import Iterator

import pytest
from a2a.types import (
    Message,
    MessageSendParams,
    Part,
    Role,
    SendStreamingMessageRequest,
    SendStreamingMessageResponse,
    TextPart,
)
from fastapi.testclient import TestClient

from app.fast_api_app import create_app

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RUN_SSE_URL = "/run_sse"
A2A_RPC_URL = "/a2a/app/"
AGENT_CARD_URL = A2A_RPC_URL + ".well-known/agent-card.json"
FEEDBACK_URL = "/feedback"

HEADERS = {"Content-Type": "application/json"}


@pytest.fixture
def server_fixture(tmp_path, monkeypatch) -> Iterator[TestClient]:
    """Drive the real ASGI application without cloud credentials or a listening port."""
    monkeypatch.setenv("EXPENSE_DB_PATH", str(tmp_path / "expenses.sqlite3"))
    monkeypatch.setenv("EXPENSE_OUTCOMES_PATH", str(tmp_path / "outcomes.jsonl"))
    monkeypatch.setenv("EXPENSE_PUSH_TOKEN", "")
    monkeypatch.setenv("EXPENSE_REVIEWER_TOKENS", "{}")
    with TestClient(create_app()) as client:
        yield client


def test_adk_run_sse(server_fixture: TestClient) -> None:
    """Test the native ADK route (/run_sse) end to end."""
    logger.info("Starting ADK /run_sse test")
    user_id = f"user_{uuid.uuid4()}"
    session_data = {"state": {"preferred_language": "English", "visit_count": 1}}

    session_response = server_fixture.post(
        f"/apps/app/users/{user_id}/sessions",
        headers=HEADERS,
        json=session_data,
    )
    assert session_response.status_code == 200
    session_id = session_response.json()["id"]

    data = {
        "app_name": "app",
        "user_id": user_id,
        "session_id": session_id,
        "new_message": {
            "role": "user",
            "parts": [
                {
                    "text": '{"amount": 45.50, "submitter": "Bob", "category": "Meals", "description": "Lunch 000-00-0000", "date": "2026-07-08"}'
                }
            ],
        },
        "streaming": True,
    }
    response = server_fixture.post(RUN_SSE_URL, headers=HEADERS, json=data)
    assert response.status_code == 200

    events = []
    for line in response.iter_lines():
        if line:
            line_str = line
            if line_str.startswith("data: "):
                events.append(json.loads(line_str[6:]))

    assert events, "No events received from stream"
    has_text_content = any(
        (content := event.get("content"))
        and content.get("parts")
        and any(part.get("text") for part in content["parts"])
        for event in events
    )
    assert has_text_content, "Expected at least one event with text content"

    history = server_fixture.get(f"/apps/app/users/{user_id}/sessions/{session_id}")
    assert history.status_code == 200
    assert "000-00-0000" not in history.text
    assert "[REDACTED SSN]" in history.text


def test_a2a_chat_stream(server_fixture: TestClient) -> None:
    """Test the A2A route using the JSON-RPC streaming protocol."""
    logger.info("Starting A2A chat stream test")

    message = Message(
        message_id=f"msg-user-{uuid.uuid4()}",
        role=Role.user,
        parts=[
            Part(
                root=TextPart(
                    text='{"amount": 45.50, "submitter": "Bob", "category": "Meals", "description": "Lunch", "date": "2026-07-08"}'
                )
            )
        ],
    )
    request = SendStreamingMessageRequest(
        id="test-req-001",
        params=MessageSendParams(message=message),
    )
    response = server_fixture.post(
        A2A_RPC_URL,
        headers=HEADERS,
        json=request.model_dump(mode="json", exclude_none=True),
    )
    assert response.status_code == 200

    responses: list[SendStreamingMessageResponse] = []
    for line in response.iter_lines():
        if line:
            line_str = line
            if line_str.startswith("data: "):
                responses.append(
                    SendStreamingMessageResponse.model_validate(
                        json.loads(line_str[6:])
                    )
                )

    assert responses, "No responses received from stream"

    final_responses = [
        r.root
        for r in responses
        if hasattr(r.root, "result")
        and hasattr(r.root.result, "final")
        and r.root.result.final is True
    ]
    assert final_responses, "No final response received"
    assert final_responses[-1].result.status.state == "completed"


def test_agent_card(server_fixture: TestClient) -> None:
    """Test that the A2A agent card is served at the well-known URI."""
    response = server_fixture.get(AGENT_CARD_URL)
    assert response.status_code == 200, f"A2A endpoint returned {response.status_code}"

    served_agent_card = response.json()
    for field in ("name", "description", "skills", "capabilities", "url", "version"):
        assert field in served_agent_card, f"Missing field in agent card: {field}"


def test_collect_feedback(server_fixture: TestClient) -> None:
    """Test the feedback collection endpoint (/feedback)."""
    feedback_data = {
        "score": 4,
        "user_id": "test-user-456",
        "session_id": "test-session-456",
        "text": "Great response!",
    }
    response = server_fixture.post(
        FEEDBACK_URL, json=feedback_data, headers=HEADERS, timeout=10
    )
    assert response.status_code == 200


def test_pubsub_endpoint(server_fixture: TestClient) -> None:
    """Test the Pub/Sub trigger endpoint (/) end to end."""
    logger.info("Starting Pub/Sub trigger test")

    expense_data = {
        "amount": 45.50,
        "submitter": "Bob",
        "category": "Meals",
        "description": "Lunch with client",
        "date": "2026-07-08",
    }
    # Base64 encode the expense_data string
    encoded_data = base64.b64encode(json.dumps(expense_data).encode("utf-8")).decode(
        "utf-8"
    )

    payload = {
        "message": {
            "data": encoded_data,
            "messageId": f"msg-{uuid.uuid4()}",
            "publishTime": "2026-07-08T22:00:00Z",
        },
        "subscription": "projects/my-project/subscriptions/test-expense-sub",
    }

    response = server_fixture.post(
        "/",
        headers=HEADERS,
        json=payload,
    )

    assert response.status_code == 200
    res_json = response.json()
    assert res_json.get("status") == "success"
    assert res_json["subscription"] == "test-expense-sub"
    assert res_json["session_id"] == f"test-expense-sub-{res_json['expense_id']}"
    assert res_json["workflow_status"] == "approved"


def test_playground_lists_only_app(server_fixture: TestClient) -> None:
    response = server_fixture.get("/list-apps")
    assert response.status_code == 200
    assert response.json() == ["app"]
