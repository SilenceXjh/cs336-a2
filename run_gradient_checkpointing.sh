#!/usr/bin/env bash
set -euo pipefail

uv run python -m cs336_systems.gradient_checkpointing "$@"
