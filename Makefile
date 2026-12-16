.PHONY: install playground run

EXPENSE_HOST ?= 127.0.0.1
EXPENSE_PORT ?= 8080

install:
	agents-cli install

playground:
	@printf 'Submit expense http://127.0.0.1:%s/submit\nReviewer queue http://127.0.0.1:%s/expenses\nADK playground http://127.0.0.1:%s/dev-ui/?app=app\n' "$(EXPENSE_PORT)" "$(EXPENSE_PORT)" "$(EXPENSE_PORT)"
	uv run uvicorn app.fast_api_app:app --host "$(EXPENSE_HOST)" --port "$(EXPENSE_PORT)" --reload --reload-dir app

run:
	uv run uvicorn app.fast_api_app:app --host "$(EXPENSE_HOST)" --port "$(EXPENSE_PORT)"
