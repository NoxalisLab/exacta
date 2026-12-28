#!/usr/bin/env bash
# Stop the two-node Exacta service. Run on the head.
# Stops only what start.sh started, by the numbers that start.sh wrote down: the container of QE_DIR/log/head.cid on the head, and on the
# worker the process of WORKER_QE_DIR/log/worker.pid (its number and its start time). Anything else is left alone and named, also an
# engine of the same binary that somebody started by hand, and a container of the same name. The head's log is saved to QE_DIR/log first.
# It says "stopped" (exit 0) once both engines have ended and given their memory back, so that start.sh can follow at once. An engine that
# still ends after STOP_WAIT seconds (45, for both nodes together) is named, and the exit code is 1: also when docker or the worker does
# not answer. Whatever hangs, it ends within STOP_LIMIT seconds (110; systemd allows 120).
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
qe_load_config
STOP_WAIT=${STOP_WAIT:-45} STOP_LIMIT=${STOP_LIMIT:-110}
rc=0
bound() { local l=$((STOP_LIMIT - 4 - SECONDS)) n=$1; shift; [ "$l" -ge 1 ] || return 124; [ "$l" -lt "$n" ] || l=$n; timeout -k 2 "$l" "$@"; }  # bound SECONDS COMMAND : not even begun when the time is over
cap() { local l=$((STOP_LIMIT - $2 - SECONDS)); [ "$l" -ge 1 ] || l=1; [ "$l" -lt "$1" ] || l=$1; echo "$l"; }  # cap SECONDS KEPT : a wait that leaves KEPT seconds for what follows
W() { bound "${WS:-15}" ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_SSH" "$@"; }
bad() { echo "$*" >&2; rc=1; }
# ended NODE WHAT ANSWER : says what QE_ENDED answered
ended() {
  case "$3" in
    ended\ *) echo "$1 $2 stopped, ${3#ended } GB of memory available" ;;
    left\ *) bad "$1 $2 is still ending (pid ${3#left }) and holds memory: the wait of $STOP_WAIT s is over. Run stop.sh again before start.sh" ;;
    rising\ *) bad "$1 $2 has ended, but its memory is still coming back (${3#rising } GB available): the wait of $STOP_WAIT s is over. Run stop.sh again before start.sh" ;;
    *) bad "$1 $2: cannot tell whether it has ended" ;;
  esac
}

# faststart.sh writes its rank 1 down in the same place. While it is at work it ends it itself; when it was killed, stop.sh does.
fast=0; [ ! -e "$IMAGE_DIR/lock" ] || flock -n "$IMAGE_DIR/lock" true || fast=1
# rank 1 as start.sh started it, before anything is stopped: it ends by itself as soon as rank 0 does
worker=$(W "D='$WORKER_QE_DIR' bash -s" <<<"$QE_RECORDED") && reached=1 || { reached=0; worker=; }
[ "$fast" = 0 ] || worker=

left=$STOP_WAIT
if ! names=$(bound 15 docker ps -a --format '{{.Names}}' 2>/dev/null); then
  bad "head:   docker does not answer: rank 0 not checked"
elif ! grep -qx "$HEAD_CONTAINER" <<<"$names"; then
  # gone for docker is not gone for the machine: a stop.sh before this one may have given up on the engine, and --rm (systemd) leaves no container
  a=$(P= SCAN=1 WAIT=$(cap "$STOP_WAIT" 35) bash -c "$QE_ENDED" | tail -n 1); left=$(cap "$((STOP_WAIT - SECONDS > 5 ? STOP_WAIT - SECONDS : 5))" 22)
  case "$a" in ended\ *) echo "head:   no container $HEAD_CONTAINER" ;; *) ended "head:  " "no container $HEAD_CONTAINER, but the last engine" "$a" ;; esac
else
  id=$(bound 15 docker inspect --format '{{.Id}}' "$HEAD_CONTAINER" 2>/dev/null)
  if [ -z "$id" ]; then bad "head:   docker does not answer: rank 0 not checked"
  elif [ "$id" != "$(cat "$QE_DIR/log/head.cid" 2>/dev/null)" ]; then
    bad "head:   a container named $HEAD_CONTAINER exists, but this start.sh did not start it: left alone (docker stop $HEAD_CONTAINER if it is yours, or if a version before 0.2.0 started it)"
  else
    if bound 20 docker logs "$id" > "$QE_DIR/log/head.log.part" 2>&1; then mv -f "$QE_DIR/log/head.log.part" "$QE_DIR/log/head.log"
    else rm -f "$QE_DIR/log/head.log"; echo "head:   its log could not be saved whole: see head.log.part" >&2; fi
    known=1; pids=$(bound 10 docker top "$id" -eo pid,comm 2>/dev/null) || [ "$(bound 10 docker inspect --format '{{.State.Running}}' "$id" 2>/dev/null)" = false ] || known=0
    pids=$(awk '$2 == "exacta" || $2 == "qengine" { print $1 }' <<<"$pids")
    head=$(PIDS=$pids bash -c "$QE_STARTS")
    t=$SECONDS
    bound 35 docker stop -t 20 "$id" >/dev/null 2>&1
    # what docker answers now counts, not what it was asked
    if ! names=$(bound 15 docker ps --no-trunc --format '{{.ID}}' 2>/dev/null); then bad "head:   docker does not answer: cannot tell whether container $HEAD_CONTAINER has ended"
    elif grep -qx "$id" <<<"$names"; then bad "head:   container $HEAD_CONTAINER is still running: docker did not stop it"
    elif [ "$known" = 0 ]; then bad "head:   container $HEAD_CONTAINER has gone, but docker did not say which engine ran in it: cannot tell whether that has ended"
    else
      ended "head:  " "container $HEAD_CONTAINER" "$(P=$head WAIT=$(cap "$STOP_WAIT" 35) bash -c "$QE_ENDED" | tail -n 1)"
      bound 15 docker rm "$id" >/dev/null 2>&1; rm -f "$QE_DIR/log/head.cid"
    fi
    left=$((STOP_WAIT - (SECONDS - t))); [ "$left" -ge 5 ] || left=5
    left=$(cap "$left" 22)
    echo "head:   log in $QE_DIR/log/head.log"
  fi
fi

# Rank 1: a moment to end by itself, then TERM, then KILL, only the recorded process. All in one session, which gives its answer in the end.
# Without a record nothing is signalled, but an engine of this user that is still ending is waited for: a stop.sh before this one gave up on it.
if [ "$reached" = 0 ]; then
  bad "worker: cannot reach $WORKER_SSH: rank 1 not checked"
else
  what="rank 1"; [ -n "$worker" ] || what="no engine of this package is running, the last one"
  answer=$(WS=$((left + 25)) W "P='$worker' WAIT=$left SCAN=1 D='$WORKER_QE_DIR' bash -s" <<<"$QE_END_IT$QE_ENDED") || answer=
  others=$(sed -n 's/^other //p' <<<"$answer")
  ended "worker:" "$what" "$(tail -n 1 <<<"$answer")"
  if [ -n "$others" ]; then
    if [ "$fast" = 1 ]; then echo "worker: faststart.sh is at work: its engine is left alone"
    else bad "worker: an engine of $WORKER_QE_DIR/exacta runs that start.sh did not start (pid $(xargs <<<"$others")): left alone. Memory is not free for start.sh"; fi
  fi
fi
exit "$rc"
