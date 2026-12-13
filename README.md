# bankml

![CI](https://github.com/<your-username>/bank-marketing-ml/actions/workflows/ci.yml/badge.svg)

Predicts whether a bank customer will subscribe to a term deposit, so a
call center can prioritize who to call. Work in progress.

## Development

    uv sync
    uv run pytest
    uv run ruff check . && uv run ruff format --check . && uv run mypy
