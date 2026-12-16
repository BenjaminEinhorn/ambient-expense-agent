# Ambient Expense Agent

A FastAPI service that processes USD expense reports from Pub/Sub-style deliveries. An ADK graph routes ordinary expenses below $100 to automatic approval. Expenses of $100 or more get a Gemini risk assessment and pause for human review. Reports flagged for instruction-like content go directly to human review at any amount.

## Run locally

Use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
make run
```

Share [the submission form](http://127.0.0.1:8080/submit) with submitters. It asks
for a name, transaction date, amount in USD, category, and a description with
the business purpose. People can fill the form directly or use **Fill fields
from a note** to let Gemini suggest values, then check them before submitting.
The submitter name is self-reported.

The reviewer opens [the expense queue](http://127.0.0.1:8080/expenses) using the
reviewer token and sees pending expenses from all submitters. Each accepted
expense gets its own ID and can be submitted while other requests are processing
or waiting for review. Open **Details** to inspect the expense fields, risk score,
alert, risk factors, and explanation before making a decision.

For multiple devices, run one shared instance behind your internal HTTPS proxy
and give people its `/submit` URL. Keep the same persistent SQLite database
for the submitter and reviewer pages. `make run` listens only on loopback by
default. Set `EXPENSE_HOST` and `EXPENSE_PORT` if your hosting setup needs a
different bind address or port. `make playground` serves the same pages and
enables code reload for the ADK UI. API documentation is at `/docs`.

### Configure Gemini for text input

Add an [AI Studio API key](https://aistudio.google.com/apikey) to the project root
`.env` file and restart the playground. Both extraction and risk assessment call
the Gemini Developer API directly.

```dotenv
GEMINI_API_KEY=your-key
```

## Submit an expense

For integrations, you can also post a natural-language note directly to the service.

```sh
curl -sS http://127.0.0.1:8080/ \
  -H 'Content-Type: text/plain' \
  -H 'Idempotency-Key: report-001' \
  --data-binary 'Alex paid $24.50 for team lunch on December 16.'
```

Include one explicit USD total in digits. Gemini Flash-Lite extracts the amount, submitter, category, description, and date in one call with a 256-token output cap. The workflow checks the amount against the note and applies its approval rules in Python. Expenses at or above $100 still get a separate risk assessment and human review. Notes missing a clear USD amount or containing approval instructions return HTTP 422. Use a positive amount for each expense. Set an `Idempotency-Key` to reuse the receipt if you retry a plain-text submission.

### Pub/Sub delivery

A Pub/Sub envelope can carry a plain-text note in `message.data`, including base64-encoded UTF-8 text. It also supports structured submissions.

```sh
curl -sS http://127.0.0.1:8080/ \
  -H 'Content-Type: application/json' \
  -d '{
    "subscription": "projects/demo/subscriptions/expenses",
    "message": {
      "messageId": "report-001",
      "data": {
        "amount": "120.00",
        "submitter": "Alex",
        "category": "Meals",
        "description": "Team dinner",
        "date": "2026-12-16"
      }
    }
  }'
```

The amount must be positive and have at most two decimal places. Structured data can be an object, a JSON string, or base64-encoded JSON under `message.data`. A receipt includes the expense ID, a readable per-expense session ID, and its current workflow status. Retries with the same full subscription and message ID return the existing receipt. Supply a stable message ID for retryable local submissions. Deliveries without an ID are assigned a fresh ID.

The service returns a success response after committing the outcome or review checkpoint. An in-progress duplicate returns HTTP 503 and can be retried. Reusing an ID with changed expense data returns HTTP 409. If `EXPENSE_PUSH_TOKEN` is configured, include it as an Authorization bearer token for local or custom senders. For managed Pub/Sub, configure authenticated ingress at the hosting layer and restrict access to the Pub/Sub service identity.

## Review a pending expense

Set `EXPENSE_REVIEWER_TOKENS` to a JSON object that maps reviewer names to unique secret tokens of at least 32 characters. Generate a token with `openssl rand -hex 32`, store it in your local `.env` or secret manager, and restart the service. Use the token to open the browser queue and approve or reject expenses. The reviewer API accepts the same token.

```sh
curl -sS http://127.0.0.1:8080/expenses/pending \
  -H "Authorization: Bearer ${REVIEWER_TOKEN}"

curl -sS "http://127.0.0.1:8080/expenses/${EXPENSE_ID}/decision" \
  -H "Authorization: Bearer ${REVIEWER_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"decision":"approve"}'
```

Use `GET /expenses/queue` for all recorded expenses or `GET /expenses/{expense_id}` for one outcome. The decision endpoint accepts exactly `approve` or `reject`. The service restores the paused ADK invocation, records the authenticated reviewer and decision time, and commits only one final decision. Repeating the same decision with the same credential returns the committed result.

## Storage and testing

- `EXPENSE_DB_PATH` defaults to `expense-data/expenses.sqlite3`. SQLite stores sanitized expenses, pending checkpoints, and final decisions on the local filesystem. Use a persistent local volume for restarts. The database is intended for a single host.
- Expenses submitted through the ADK playground, A2A, or the HTTP intake share the SQLite queue. Make queued decisions in the browser queue or reviewer API. Historical repository outcomes and eval traces are outside the live workflow.
- `EXPENSE_CLOUD_TELEMETRY=true` enables the cloud exporters and requires Google Application Default Credentials. The local service uses console logging by default.
- Run `uv run pytest tests/unit tests/integration`. Lifecycle tests use a stubbed Gemini client and cover retries, redaction, restart recovery, and conflicting review decisions. Set `EXPENSE_EVAL_MODE=true` for one-turn ADK evaluations that need the pending review as a final response.
