#!/bin/bash
# Container entrypoint.
#   server : rank 0 (head). Starts the OpenAI-compatible HTTP front, which runs `exacta serve`.
#   worker : rank 1 (second node). Runs `exacta serve`, connects to rank 0, exits when it goes away.
#   health : container health check.
#   any other command is executed as is (exacta score|bench|spec ..., bash).
set -e
. /opt/exacta/env.sh
: "${QE_MODEL_DIR:=/model}"
export QE_MODEL_DIR
# Sequences decoded together: 4 is the measured configuration. Both ranks must use the same value
# (they compare it at start-up and refuse to run otherwise).
: "${QE_SLOTS:=4}"
export QE_SLOTS
# Files of the draft head named in the environment must be there: the same wrong path on both nodes would pass the comparison of the ranks.
# What the file holds is compared by the ranks when they start. BINARY: the engine looks for data/mtp_hot64.txt beside it.
draft_files() { # BINARY
  local v f
  [ -n "${QE_MTP_WEIGHTS-x}" ] || unset QE_MTP_WEIGHTS   # an empty line of an env file: the draft head of the checkpoint
  for v in QE_MTP_WEIGHTS QE_MTP_HOT; do
    f=${!v:-}
    [ -z "$f" ] || [ "$v=$f" = QE_MTP_HOT=0 ] || { [ -f "$f" ] && [ -r "$f" ] && [ -s "$f" ]; } ||
      { echo "error: rank $QE_RANK: $v=$f: no such file in this container; the same file must be there on both nodes" >&2; exit 2; }
  done
  [ -n "${QE_MTP_HOT+x}" ] || [ -r "$(dirname "$(readlink -f "$1")")/data/mtp_hot64.txt" ] ||
    echo "note: rank $QE_RANK: no data/mtp_hot64.txt beside $1: drafts without the hot vocabulary (slower), unless QE_MTP_HOT names it on both nodes" >&2
}
case "${1:-server}" in
  server)
    export QE_RANK=0
    draft_files "${QE_ENGINE:-/opt/exacta/exacta}"
    exec python3 /opt/exacta/exacta_server.py ;;
  worker)
    export QE_RANK=1
    draft_files "$(command -v exacta)"
    exec exacta serve "$QE_MODEL_DIR" ;;
  health)
    if [ "${QE_RANK:-0}" = 1 ] || [ "${QE_ROLE:-}" = worker ]; then pgrep -x "(exacta|qengine)" >/dev/null; exit; fi
    exec curl -fsS "http://${QE_HOST:-127.0.0.1}:${QE_PORT:-8000}/health" >/dev/null ;;
  *)
    exec "$@" ;;
esac
