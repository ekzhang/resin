#!/bin/bash
# Serve a registered TPU preset, optionally under a host queue wrapper.
#
# Uses RESIN_TPU_PYTHON if set, then $VIRTUAL_ENV/bin/python, then python from
# PATH. Set RESIN_TPU_QUEUE to an executable queue wrapper to serialize access
# on shared TPU hosts.
#
#   scripts/tpu_serve.sh --model qwen3-32b --checkpoint PATH --workload 1k/8k
#   RESIN_TPU_QUEUE=/path/to/queue.sh scripts/tpu_serve.sh \
#       --model qwen3-32b --checkpoint PATH --workload 1k/8k

if [ "${BASH_SOURCE[0]}" != "$0" ]; then
  echo "tpu_serve.sh: run it; do not source it" >&2
  return 1
fi

set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
if [ -n "${RESIN_TPU_PYTHON:-}" ]; then
  python=$RESIN_TPU_PYTHON
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  python="$VIRTUAL_ENV/bin/python"
else
  python=python
fi

queue=${RESIN_TPU_QUEUE:-}
if [ -n "$queue" ]; then
  if [ ! -x "$queue" ]; then
    echo "tpu_serve.sh: RESIN_TPU_QUEUE is not executable: $queue" >&2
    exit 1
  fi
  exec "$queue" "$python" "$here/tpu_serve.py" "$@"
fi

exec "$python" "$here/tpu_serve.py" "$@"
