.PHONY: install playground run

EXPENSE_HOST ?= 127.0.0.1
EXPENSE_PORT ?= 8080
LOCAL_DEMO = $(if $(filter 127.0.0.1 ::1 localhost,$(EXPENSE_HOST)),true,false)

install:
	agents-cli install

playground:
	@printf 'Submit expense http://127.0.0.1:%s/submit\nReviewer queue http://127.0.0.1:%s/\nADK playground http://127.0.0.1:%s/dev-ui/?app=app\n' "$(EXPENSE_PORT)" "$(EXPENSE_PORT)" "$(EXPENSE_PORT)"
	EXPENSE_LOCAL_DEMO=$(LOCAL_DEMO) uv run uvicorn app.fast_api_app:app --host "$(EXPENSE_HOST)" --port "$(EXPENSE_PORT)" --reload --reload-dir app

run:
	@printf 'Review queue  http://127.0.0.1:%s/\nSubmit form   http://127.0.0.1:%s/submit\n' "$(EXPENSE_PORT)" "$(EXPENSE_PORT)"
	EXPENSE_LOCAL_DEMO=$(LOCAL_DEMO) uv run uvicorn app.fast_api_app:app --host "$(EXPENSE_HOST)" --port "$(EXPENSE_PORT)"
