#!/usr/bin/env bash
# Run by the Stop hook. Uses the project's own Python: the system one has no mlx_lm, which smoke_test.py needs.
exec .venv/bin/python -m pytest tests -q
