.PHONY: fetch reports gate test test-live build lint

fetch:
	uv run python experiments/fetch_lcbench.py

reports:
	uv run python experiments/build_reports.py --download --workers 4
	uv run python experiments/check_gate.py
	uv run python experiments/render_findings.py

gate:
	uv run python experiments/check_gate.py

test:
	uv run pytest -m "not live"

test-live:
	uv run pytest -m live

lint:
	uv run ruff check .

build:
	uv build
