.PHONY: setup download build eda data test lint fmt

setup:
	uv sync

download:
	uv run python scripts/download_data.py

build:
	uv run python scripts/build_dataset.py

eda:
	uv run python scripts/eda.py

data: download build eda

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff check --fix . && uv run ruff format .
