#!/usr/bin/env bash
# Start the two-node Exacta service. Run on the head.
#
#   start.sh               start rank 1 on the worker (SSH), rank 0 and the HTTP front in a container on
#                          the head, wait for GET /health, return.
#   start.sh --foreground  same, but the head container runs in the foreground and this script becomes
#                          it (for systemd: see exacta-head.service.in). No wait for /health.
#
# Refuses to start (exit 3) when a process named exacta or qengine or a container matching BUSY_NAME_RE /
# BUSY_IMAGE_RE runs on either node: the model in BF16 needs both machines entirely, and two engines
# at once end in an out-of-memory kill of one of them. It stops nothing by itself.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
qe_load_config
FOREGROUND=0
case "${1:-}" in
  --foreground) FOREGROUND=1 ;;
  "") ;;
  *) echo "usage: start.sh [--foreground]" >&2; exit 2 ;;
esac

# ---- nothing else may be running ------------------------------------------------------------------
mkdir -p "$QE_DIR/log" && exec 8>> "$QE_DIR/log/start.lock" || die "cannot write in $QE_DIR/log"
flock -n 8 || { echo "refusing to start: another start.sh of this install is at work" >&2; exit 3; }   # two at once would write over each other's numbers
if [ -e "$IMAGE_DIR/lock" ] && ! flock -n "$IMAGE_DIR/lock" true; then
  echo "refusing to start: faststart.sh is at work ($IMAGE_DIR/lock is held)" >&2
  exit 3
fi
if ! busy=$(qe_busy); then
  echo "refusing to start: the machines are not free" >&2
  echo "$busy" >&2
  echo "Free them first (package/stop.sh stops only what this package started)." >&2
  exit 3
fi

# ---- same binary, same draft head on both nodes ---------------------------------------------------
qe_same_files
docker image inspect "$QE_IMAGE" >/dev/null 2>&1 || die "image $QE_IMAGE missing: run package/install.sh"
[ -z "$API_KEY_FILE" ] || [ -r "$API_KEY_FILE" ] || die "cannot read API_KEY_FILE $API_KEY_FILE"
# A stopped container of ours with the same name (kept for its logs) is removed below; a running one
# was refused above; one that is not ours is not touched.
if docker ps -a --format '{{.Names}}' | grep -qx "$HEAD_CONTAINER"; then
  old=$(docker inspect --format '{{.Config.Image}}' "$HEAD_CONTAINER" 2>/dev/null)
  [ "$old" = "$QE_IMAGE" ] || die "a stopped container named $HEAD_CONTAINER (image $old) is not ours: remove it or change HEAD_CONTAINER"
fi

# ---- rank 1 on the worker ---------------------------------------------------------------------------
ENVS=$(qe_engine_env)
IMAGE=
case " $ENVS" in *[[:space:]]QE_WEIGHTS_*|*[[:space:]]EXA_WEIGHTS_*) ;;   # EXTRA_ENV names an image itself: it wins
  *) if IMAGE=$(qe_fast_image "$hb" "$hd"); then
       ENVS="$ENVS QE_WEIGHTS_IMAGE=/weights/$IMAGE"   # both ranks get the same value; rank 0 alone opens the file
       echo "fast start: from $IMAGE_DIR/$IMAGE (if the engine refuses it: package/faststart.sh off)"
     fi ;;
esac
WENV="LD_LIBRARY_PATH=$WORKER_QE_DIR/nccl $ENVS"
[ -z "$WORKER_DRAFT_HEAD" ] || WENV="$WENV QE_MTP_WEIGHTS=$WORKER_DRAFT_HEAD"
# Only the last command is put in the background (separators ";", not "&&"): a backgrounded "&&" list
# would keep the SSH session's output open and this script would wait for ever.
# Rank 1 writes itself down before it becomes the engine (QE_RECORD).
Wn "cd '$WORKER_QE_DIR' || exit 1; mkdir -p log; [ ! -f log/worker.log ] || mv -f log/worker.log log/worker.log.1; \
    setsid nohup bash -c '$QE_RECORD && exec \"\$@\"' - \
      env $WENV QE_RANK=1 taskset -c $CPUS bash ./env.sh ./exacta serve '$WORKER_MODEL_DIR' > log/worker.log 2>&1 < /dev/null &" \
  >/dev/null 2>&1 || die "could not start rank 1 on the worker"
sleep 3
[ -n "$(qe_worker_pids)" ] || die "rank 1 exited at once: see $WORKER_QE_DIR/log/worker.log on the worker"
echo "worker: rank 1 started (it waits for rank 0 at $HEAD_IP:$CTRL_PORT)"

# ---- rank 0 and the HTTP front on the head ------------------------------------------------------------
docker rm "$HEAD_CONTAINER" >/dev/null 2>&1 || true
rm -f "$QE_DIR/log/head.cid"   # docker writes the number of the container there: stop.sh stops that one
args=(--name "$HEAD_CONTAINER" --cidfile "$QE_DIR/log/head.cid" --network host --ipc host --cpuset-cpus "$CPUS"
      --device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864
      --gpus all
      -v "$MODEL_DIR:/model:ro" -v "$QE_DIR:/se:ro"
      -v "$ENGINE_DIR/server/exacta_server.py:/opt/exacta/exacta_server.py:ro"
      -e QE_MODEL_DIR=/model -e QE_ENGINE=/se/exacta -e LD_LIBRARY_PATH=/se/nccl -e QE_RANK=0
      -e "QE_HOST=$API_HOST" -e "QE_PORT=$API_PORT" -e "QE_SERVED_NAME=$SERVED_NAME" -e "QE_DRAFTS=$DRAFTS")
for kv in $ENVS; do args+=(-e "$kv"); done
[ -z "$IMAGE" ] || args+=(-v "$IMAGE_DIR:/weights:ro")
if [ -n "$DRAFT_HEAD" ]; then
  args+=(-v "$(dirname "$DRAFT_HEAD"):/drafts:ro" -e "QE_MTP_WEIGHTS=/drafts/$(basename "$DRAFT_HEAD")")
fi
if [ -n "$API_KEY_FILE" ]; then
  QE_API_KEY=$(head -n 1 "$API_KEY_FILE")
  export QE_API_KEY   # passed by name: the key does not appear on the docker command line
  args+=(-e QE_API_KEY)
fi

if [ "$FOREGROUND" = 1 ]; then
  exec docker run --rm "${args[@]}" "$QE_IMAGE" server
fi

docker run -d "${args[@]}" "$QE_IMAGE" server >/dev/null 8>&- || { "$PKG_DIR/stop.sh" >/dev/null 2>&1; die "docker run failed"; }
echo "head:   container $HEAD_CONTAINER started, loading the model and warming up (about three minutes)"
deadline=$((SECONDS + LOAD_TIMEOUT))
while [ "$SECONDS" -lt "$deadline" ]; do
  if curl -fsS -m 5 "$HEALTH_URL" >/dev/null 2>&1; then
    echo "ready: $HEALTH_URL answers after $SECONDS s"
    exit 0
  fi
  if ! qe_head_running; then
    echo "error: the head container exited while loading. Last lines of its log:" >&2
    docker logs --tail 40 "$HEAD_CONTAINER" >&2 2>&1 || true
    "$PKG_DIR/stop.sh" >/dev/null 2>&1
    exit 1
  fi
  sleep 5
done
echo "error: no answer from $HEALTH_URL after $LOAD_TIMEOUT s; stopping" >&2
docker logs --tail 40 "$HEAD_CONTAINER" >&2 2>&1 || true
"$PKG_DIR/stop.sh" >/dev/null 2>&1
exit 1
