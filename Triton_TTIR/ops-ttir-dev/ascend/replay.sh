#!/usr/bin/env bash
# Run experiment commands with the archived paths and Python imports they expect.
set -eu
if (( $# == 0 )); then
    echo "Usage: $0 COMMAND [ARG ...]" >&2
    exit 2
fi
cd -- "$(dirname -- "$0")/experiments"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
