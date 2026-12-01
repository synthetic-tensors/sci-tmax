#!/bin/bash
set -euo pipefail
export PYTHONPATH=/solution/package
exec python -m scitmax.reference_runner
