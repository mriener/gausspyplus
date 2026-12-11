#!/usr/bin/env bash
# Local stand-in for the CI matrix. Runs every CI gate whose result does
# not depend on the runner's architecture, in throwaway environments
# that never touch the project venv:
#
#   - black --check and ruff check (once; both are interpreter-independent)
#   - the full test suite (uv run pytest, including the slow cells)
#   - the permissive-only dependency license check
#   - the dependency vulnerability audit (needs network access to PyPI)
#
# One caveat by construction: the golden baselines were recorded on
# macOS arm64 and can settle differently on the x86_64 CI runners, so a
# green local run guarantees every gate except the pytest cells' exact
# golden values there.
#
# Usage: scripts/local-ci.sh [interpreter ...]
# Interpreters are specs or paths passed to uv's --python option. The
# default, 3.11 and 3.14, exercises both resolution pairs of the lock
# (all per-Python version pins split at 3.12, so one representative per
# side covers every installed dependency set of the CI matrix).

set -euo pipefail

cd "$(dirname "$0")/.."

pythons=("$@")
if [ ${#pythons[@]} -eq 0 ]; then
    pythons=(3.11 3.14)
fi

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

black_checked=false

for python in "${pythons[@]}"; do
    echo "=== local CI gates for interpreter: $python ==="
    tag="$(printf '%s' "$python" | tr -c '[:alnum:]._-' '-')"
    export UV_PROJECT_ENVIRONMENT="$workdir/venv-$tag"

    uv sync --locked --python "$python" > /dev/null

    if [ "$black_checked" = false ]; then
        uv run --no-sync --python "$python" black --check .
        uv run --no-sync --python "$python" ruff check .
        black_checked=true
    fi

    uv run --no-sync --python "$python" pytest -q

    uv pip freeze -p "$UV_PROJECT_ENVIRONMENT" | grep -v gausspyplus > "$workdir/reqs-$tag.txt"
    uv run --no-sync --python "$python" --with pip-licenses pip-licenses --allow-only="$(cat scripts/license-allowlist.txt)"
    uv run --no-sync --python "$python" --with pip-audit pip-audit --no-deps -r "$workdir/reqs-$tag.txt"

    echo "=== all gates green for $python ==="
done

echo "local CI: all gates green"
