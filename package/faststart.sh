#!/usr/bin/env bash
# Fast start: the service starts from one ready file of weights instead of the checkpoint. Run on the head, with the service stopped.
#
#   faststart.sh on [--yes]   check both machines and the free space, ask, write the image of the weights (about 96 GB on the head, nothing
#                             on the worker), check every byte of it, start the engine once from it with the settings of the service, and only
#                             then turn it on for start.sh. --yes: do not ask.
#   faststart.sh off          turn it off and delete the image. The service, running or not, is not touched. Needs no worker.
#   faststart.sh status       say what is there. Changes nothing.
#
# The checkpoint stays necessary. If anything fails or is interrupted, what was written is deleted and fast start stays off. Only files that
# this script wrote are deleted: they are named in IMAGE_DIR/record, and a finished image must still be the very file it recorded.
# Exit codes: 0 done, 1 error, 2 configuration or usage, 3 the machines are busy, 130 interrupted.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
usage() { echo "usage: faststart.sh on [--yes] | off | status" >&2; exit 2; }
YES=0
case "$#:${1:-}:${2:-}" in 1:on:|1:off:|1:status:) ;; 2:on:--yes) YES=1 ;; *) usage ;; esac
qe_load_config

NEED=96200000000            # bytes: 96.05 GB for Qwen4-35B-A3B on two ranks, and a margin. The engine checks again with the exact size
WORKER_NEED=1000000000      # nothing but a log is written on the worker
LIMIT=${FASTSTART_LIMIT:-1800}   # seconds that one run of the two ranks may take
GRACE=${FASTSTART_GRACE:-60}     # seconds that one rank may outlive the other
BOX=$HEAD_CONTAINER-faststart
RECORD=$IMAGE_DIR/record
gb() { awk -v b="$1" 'BEGIN { printf "%.1f GB", b / 1e9 }'; }

if [ "$1" = status ]; then
  case " $EXTRA_ENV" in *[[:space:]]QE_WEIGHTS_IMAGE=*|*[[:space:]]EXA_WEIGHTS_IMAGE=*) echo "from the image named in EXTRA_ENV (not managed by faststart.sh)"; exit 0 ;; esac
  if ! qe_fast_read; then echo "from the checkpoint (fast start is off)"
  elif [ "$fs_state" = writing ]; then echo "from the checkpoint; an image is being written, or was cut while it was (faststart.sh off deletes what is left): $IMAGE_DIR/$fs_dir"
  elif img=$(qe_fast_image "$(sha_of "$QE_DIR/exacta")" "$([ -z "$DRAFT_HEAD" ] || sha_of "$DRAFT_HEAD")"); then echo "fast, from the image $IMAGE_DIR/$img ($(gb "$(stat -c %s "$IMAGE_DIR/$img")"))"
  else echo "from the checkpoint: the image is there but is not used"; fi 2>&1
  exit 0
fi

# One faststart.sh at a time. `docker run` below keeps the lock too: killed with -9, this script leaves it held as long as rank 0 runs.
[ "$1" = off ] && [ ! -d "$IMAGE_DIR" ] && { echo "fast start is off, no image"; exit 0; }
mkdir -p "$IMAGE_DIR" || die "cannot create $IMAGE_DIR"
exec 9>> "$IMAGE_DIR/lock" || die "cannot write in $IMAGE_DIR"
flock -n 9 || { echo "refusing: another faststart.sh is at work" >&2; exit 3; }

made= new=   # what is on the disk before the record names it
write_record() { local n; n=$(mktemp "$IMAGE_DIR/record.XXXXXX") && new=$n && printf '%s\n' "$@" > "$n" && sync "$n" && mv -f "$n" "$RECORD" && new= && sync "$IMAGE_DIR"; }
# Deletes what the record names, and nothing else. A finished image that is not the recorded file any more is left alone (1).
# fs_dir is image.XXXXXX (qe_fast_read refuses anything else); an empty name stops the script instead of widening the path.
discard() {
  local f="${IMAGE_DIR:?}/${fs_dir:?}/weights.img"
  if [ "$fs_state" = on ] && [ -e "$f" ] && [ "$(qe_fast_id "$f")" != "$fs_file" ]; then
    rm -f "${IMAGE_DIR:?}/record"
    echo "$f is not the file that faststart.sh wrote (replaced or changed since): left there. Delete it yourself if you do not need it" >&2
    return 1
  fi
  # a partial file is ours only while the construction has not ended
  if [ "$fs_state" = writing ] && [ -e "$f.partial" ]; then rm -f "${IMAGE_DIR:?}/${fs_dir:?}/weights.img.partial" && echo "deleted: $f.partial"; fi
  if [ -e "$f" ]; then rm -f "${IMAGE_DIR:?}/${fs_dir:?}/weights.img" && echo "deleted: $f"; fi
  [ ! -d "${IMAGE_DIR:?}/${fs_dir:?}" ] || rmdir "${IMAGE_DIR:?}/${fs_dir:?}" 2>/dev/null ||
    echo "note: $IMAGE_DIR/$fs_dir is left, it cannot be deleted or holds something else" >&2
  if [ -e "$f" ] || { [ "$fs_state" = writing ] && [ -e "$f.partial" ]; }; then echo "cannot delete $f: still recorded, try again" >&2; return 1; fi
  rm -f "${IMAGE_DIR:?}/record"
}

if [ "$1" = off ]; then
  if ! qe_fast_read; then echo "fast start is off, no image"; exit 0; fi
  if [ "$fs_state" = writing ]; then  # a script killed with -9 leaves its container at work
    names=$(timeout 30 docker ps --format '{{.Names}}') || die "docker does not answer: cannot tell whether $BOX still writes. Nothing was deleted"
    if grep -qx "$BOX" <<<"$names"; then echo "refusing: the container $BOX is still writing the image: docker stop $BOX first" >&2; exit 3; fi
  fi
  discard; rc=$?
  echo "fast start is off: the next start reads the checkpoint (about 160 s instead of 20)"
  exit "$rc"
fi

# ---- on: everything is checked before the question ---------------------------------------------------
case " $EXTRA_ENV" in *[[:space:]]QE_WEIGHTS_*|*[[:space:]]EXA_WEIGHTS_*)
  echo "error: $QE_CONF: EXTRA_ENV already sets QE_WEIGHTS_...: remove it first" >&2; exit 2 ;;
esac
if ! names=$(timeout 30 docker ps --format '{{.Names}}'); then die "docker does not answer"; fi
! grep -qx "$BOX" <<<"$names" || die "a container named $BOX runs already and is not of this script: docker stop $BOX if it is yours"
W true 2>/dev/null || die "cannot reach $WORKER_SSH: both machines are needed to write the image"
for look in 1 2 3 4; do  # right after stop.sh, an engine can still be giving its memory back for a few seconds
  busy=$(qe_busy) && break; [ "$look" = 4 ] || sleep 3 9>&-
done
if [ -n "$busy" ]; then
  { echo "refusing: the machines are not free"; echo "$busy"; echo "Stop the service first (package/stop.sh): both machines are needed entirely."; } >&2
  exit 3
fi
qe_same_files
docker image inspect "$QE_IMAGE" >/dev/null 2>&1 || die "image $QE_IMAGE missing: run package/install.sh"
OLD=0
if qe_fast_read; then
  if [ "$fs_state" = on ] && qe_fast_image "$hb" "$hd" >/dev/null; then
    echo "fast start is already on, from $IMAGE_DIR/$fs_dir/weights.img. To write it again: faststart.sh off, then on"; exit 0
  fi
  # what will be given back by the deletion of our old image or of our cut construction
  OLD=$(stat -c '%b %B' "$IMAGE_DIR/$fs_dir/weights.img" "$IMAGE_DIR/$fs_dir/weights.img.partial" 2>/dev/null | awk '{ s += $1 * $2 } END { printf "%.0f", s }')
fi
space() { df -B1 --output=used,avail "$1" 2>/dev/null | tail -n 1; }
read -r used avail <<<"$(space "$IMAGE_DIR")"
[[ ${used:-} =~ ^[0-9]+$ && ${avail:-} =~ ^[0-9]+$ ]] || die "cannot read the free space of $IMAGE_DIR"
read -r now after fits <<<"$(awk -v u="$used" -v a="$avail" -v n="$NEED" -v o="$OLD" -v m="$IMAGE_MAX_USE" \
  'BEGIN { t = u + a; p = 100 * (u - o + n) / t; printf "%.1f %.1f %d", 100 * u / t, p, p <= m }')"
echo "head:   $IMAGE_DIR: $(gb "$avail") free, $now % full; $after % with the image (limit $IMAGE_MAX_USE %)"
read -r wused wavail <<<"$(W "df -B1 --output=used,avail '$WORKER_QE_DIR' 2>/dev/null | tail -n 1")"
[[ ${wused:-} =~ ^[0-9]+$ && ${wavail:-} =~ ^[0-9]+$ ]] || die "cannot read the free space of $WORKER_QE_DIR on the worker"
echo "worker: $WORKER_QE_DIR: $(gb "$wavail") free (nothing but a log is written there)"
[ "$fits" = 1 ] || die "not enough room on the head: the image takes $(gb $NEED). Nothing was written. IMAGE_DIR can name a folder of another disk"
[ "$wavail" -ge "$WORKER_NEED" ] || die "not enough room on the worker: less than $(gb $WORKER_NEED) free. Nothing was written"

cat <<X
This writes one file of about 96 GB in $IMAGE_DIR, which stays there until faststart.sh off.
The checkpoint is loaded twice for it (once to write, once to compare), then the engine starts once from the image: count about 10 minutes,
during which the service cannot run.
X
[ "$OLD" = 0 ] || echo "The image or the unfinished one that faststart.sh wrote before ($(gb "$OLD")) is deleted first."
if [ "$YES" = 0 ]; then
  read -r -p "Write it? [y/N] " answer || answer=
  case "$answer" in y|Y|yes|YES) ;; *) echo; echo "nothing was written"; exit 1 ;; esac
fi

# ---- the two ranks, started here and ended here ------------------------------------------------------
LOG=$QE_DIR/log; mkdir -p "$LOG" || die "cannot create $LOG"
HEAD_ON=0 WORKER_ON=0 DONE=0 HEAD_PID= WORKER_PID=   # ..._PID: our own docker run and ssh
Wrun() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$WORKER_SSH" "$@"; }
stop_head() {
  [ "$HEAD_ON" = 1 ] || return 0
  local names
  for _ in 1 2 3 4 5; do  # gone once docker does not list it and docker run has ended: one that is still being created is not listed
    if names=$(timeout 30 docker ps --format '{{.Names}}') && ! grep -qx "$BOX" <<<"$names"; then
      kill -0 "$HEAD_PID" 2>/dev/null || { timeout 30 docker rm "$BOX" >/dev/null 2>&1; HEAD_ON=0; return 0; }
      kill "$HEAD_PID" 2>/dev/null
    else timeout 60 docker stop -t 20 "$BOX" >/dev/null 2>&1; fi
    sleep 1 9>&-
  done
  echo "the container $BOX may still run on the head: docker stop $BOX" >&2; return 1
}
stop_worker() { # the process whose number our own launch wrote down, if it still is the engine of this package
  [ "$WORKER_ON" = 1 ] || return 0
  local try
  for try in 1 2 3; do
    Wrun "cd '$WORKER_QE_DIR' || exit 1; p=\$(cat log/faststart.pid 2>/dev/null); ours() { [ -n \"\$p\" ] && [ \"\$(readlink -f /proc/\$p/exe)\" = \"\$(readlink -f exacta)\" ]; }
      for s in TERM KILL; do ours || break; kill -\$s \$p; for i in 1 2 3 4 5 6 7 8 9 10; do ours || break; sleep 1; done; done; ours && exit 1; rm -f log/faststart.pid" \
      >/dev/null 2>&1 || break
    kill -0 "$WORKER_PID" 2>/dev/null || { WORKER_ON=0; return 0; }   # our ssh has ended too: nothing is about to start
    sleep 1 9>&-; [ "$try" != 2 ] || kill "$WORKER_PID" 2>/dev/null
  done
  echo "the engine may still run on the worker (not reachable, or it does not end): package/stop.sh when it answers" >&2; return 1
}
finish() { # every way out from here
  trap '' INT TERM HUP; trap - EXIT
  stop_head; stop_worker
  [ "$DONE" = 1 ] && exit 0
  if [ "$HEAD_ON" = 1 ]; then echo "the image is not deleted while its writer may run: faststart.sh off later" >&2
  elif qe_fast_read; then discard
  elif [ -n "$made" ]; then rmdir "$made" 2>/dev/null; fi
  [ -z "$new" ] || rm -f "$new"
  echo "fast start is off; start.sh works as before" >&2
  exit "$1"
}
trap 'finish 130' INT TERM HUP
trap 'finish 1' EXIT
fail() { echo "error: $*" >&2; finish 1; }

pair() { # TAG "K=V ..." : both ranks run once and end by themselves. 0 if both ended with 0
  local tag=$1 envs=$2 i r0 r1 one t0=$SECONDS w args
  for i in 1 2 3 4 5 6; do qe_busy >/dev/null && break; [ "$i" = 6 ] && { echo "the machines are not free any more:"; qe_busy; return 1; } >&2; sleep 5 9>&-; done
  w="LD_LIBRARY_PATH=$WORKER_QE_DIR/nccl $envs"; [ -z "$WORKER_DRAFT_HEAD" ] || w="$w QE_MTP_WEIGHTS=$WORKER_DRAFT_HEAD"
  WORKER_ON=1
  Wrun "cd '$WORKER_QE_DIR' && mkdir -p log && echo \$\$ > log/faststart.pid && { $QE_RECORD; } && exec env $w QE_RANK=1 taskset -c $CPUS bash ./env.sh ./exacta serve '$WORKER_MODEL_DIR'" \
    > "$LOG/faststart.$tag.worker.log" 2>&1 & r1=$! WORKER_PID=$!
  args=(--rm --init --name "$BOX" --network host --ipc host --cpuset-cpus "$CPUS"
        --device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864
        --gpus all
        -v "$MODEL_DIR:/model:ro" -v "$QE_DIR:/se:ro" -v "$IMAGE_DIR:/weights"
        -e LD_LIBRARY_PATH=/se/nccl -e QE_RANK=0)
  for i in $envs; do args+=(-e "$i"); done
  [ -z "$DRAFT_HEAD" ] || args+=(-v "$(dirname "$DRAFT_HEAD"):/drafts:ro" -e "QE_MTP_WEIGHTS=/drafts/$(basename "$DRAFT_HEAD")")
  timeout 30 docker rm "$BOX" >/dev/null 2>&1   # a stopped one of an earlier run
  HEAD_ON=1
  # no input: an engine that serves ends as soon as it is ready
  docker run "${args[@]}" "$QE_IMAGE" /se/exacta serve /model > "$LOG/faststart.$tag.head.log" 2>&1 < /dev/null & r0=$! HEAD_PID=$!
  one=$SECONDS   # the last moment when both were running
  while :; do
    i=0; kill -0 "$r0" 2>/dev/null && i=1; kill -0 "$r1" 2>/dev/null && i=$((i + 1))
    [ "$i" = 0 ] && break
    if [ "$i" = 2 ]; then one=$SECONDS; fi
    if [ $((SECONDS - t0)) -ge "$LIMIT" ]; then echo "not finished after $LIMIT s: stopped" >&2; break; fi
    # rank 0 waits without limit for a rank 1 that never came
    if [ "$i" = 1 ] && [ $((SECONDS - one)) -ge "$GRACE" ]; then echo "one rank ended, the other did not follow within $GRACE s: stopped" >&2; break; fi
    sleep 1 9>&-
  done
  if [ "$i" != 0 ]; then stop_head; stop_worker; [ "$HEAD_ON$WORKER_ON" = 00 ] || return 1; fi
  wait "$r0"; r0=$?; wait "$r1"; r1=$?; HEAD_PID= WORKER_PID=   # ended: these numbers may be given to others
  stop_head && stop_worker || return 1
  [ "$i$r0$r1" = 000 ] && { echo "  done in $((SECONDS - t0)) s"; return 0; }
  echo "rank 0 (head) ended with $r0, rank 1 (worker) with $r1. What they said:" >&2
  for i in head worker; do
    { grep -aE 'FATAL|mismatch|QE_[A-Z_]+.*(must|need|refus|goes with|not )|refused|differ|damaged|closed|rror' "$LOG/faststart.$tag.$i.log" || tail -n 5 "$LOG/faststart.$tag.$i.log"; } | head -n 6 | cut -c1-400 | sed "s/^/  $i: /" >&2
  done
  echo "  whole logs: $LOG/faststart.$tag.*.log" >&2; return 1
}
said() { grep -aq "$2" "$LOG/faststart.$1.head.log" && grep -aq "$2" "$LOG/faststart.$1.worker.log"; }  # both ranks

if qe_fast_read; then discard || fail "the old image is in the way"; fi
fs_dir=; made=$(mktemp -d "$IMAGE_DIR/image.XXXXXX") || fail "cannot create a folder in $IMAGE_DIR"
fs_dir=$(basename "$made")
write_record state=writing "dir=$fs_dir" || fail "cannot write $RECORD ($made is left, empty)"
IMG=$IMAGE_DIR/$fs_dir/weights.img

# The image holds every optional copy of the weights, so that it serves whatever the settings of the service are. It is written with the settings
# it was measured with, not with those of the service: QE_PF_HEAVY, for one, cannot be on. Of EXTRA_ENV only what this needs is kept.
keep=
for kv in $EXTRA_ENV; do
  case "$kv" in QE_MTP_HOT=0|EXA_MTP_HOT=0) ;; NCCL_*|QE_NCCL_ID=*|EXA_NCCL_ID=*|QE_RDMA*|EXA_RDMA*|QE_LOAD_*|EXA_LOAD_*|QE_MTP_WEIGHTS=*|EXA_MTP_WEIGHTS=*|QE_MTP_HOT=*|EXA_MTP_HOT=*) keep="$keep $kv" ;; esac
done
MAKE=$(SLOTS=4 MAX_CONTEXT=32768 BATCH_ROWS=8 NGRAM=0 WARMUP=0 EXTRA_ENV=$keep; qe_engine_env)
MAKE="$MAKE QE_DEFAULTS=0 QE_LAZY_WIDE=1 QE_HEAD_COUNT=1 QE_MTP_LAST=1 QE_PF_SHARED_OWN=1"

echo "1/3  writing the image"
pair write "$MAKE QE_WEIGHTS_BUILD=/weights/$fs_dir/weights.img QE_WEIGHTS_MAX_USE=$IMAGE_MAX_USE" || fail "the image was not written"
[ -s "$IMG" ] && [ ! -e "$IMG.partial" ] || fail "both ranks ended well, but there is no finished image at $IMG"
id=$(qe_fast_id "$IMG")
read -r used avail <<<"$(space "$IMAGE_DIR")"
awk -v u="${used:-0}" -v a="${avail:-0}" -v m="$IMAGE_MAX_USE" 'BEGIN { exit !(u + a > 0 && 100 * u / (u + a) <= m) }' || fail "something else filled the disk meanwhile: more than $IMAGE_MAX_USE % with the image"

echo "2/3  loading the checkpoint again, and comparing every byte on both GPUs with the image"
pair compare "$MAKE QE_WEIGHTS_IMAGE=/weights/$fs_dir/weights.img QE_WEIGHTS_CHECK=2" || fail "the image is not right, or could not be compared"
said compare 'QE_WEIGHTS_CHECK=2 ok' || fail "the two ranks did not both say that the image is right"

echo "3/3  starting from the image with the settings of the service, reading the weights back"
pair start "$(qe_engine_env) QE_WEIGHTS_IMAGE=/weights/$fs_dir/weights.img QE_WEIGHTS_CHECK=1" || fail "the engine does not start from the image with the settings of $QE_CONF"
said start 'QE_WEIGHTS_CHECK ok' && grep -aq '^READY' "$LOG/faststart.start.head.log" || fail "the engine did not say that it is ready from the image"

[ "$(qe_fast_id "$IMG")" = "$id" ] || fail "the image changed while it was checked"
[ "$(sha_of "$QE_DIR/exacta")" = "$hb" ] || fail "the engine was installed again meanwhile"
write_record state=on "dir=$fs_dir" "file=$id" "binary=$hb" "draft=$hd" "hot=$(qe_fast_hot)" "model=$MODEL_DIR" || fail "cannot write $RECORD"
DONE=1
echo "fast start is on: $IMG, $(gb "$(stat -c %s "$IMG")"). package/start.sh uses it from now on; package/faststart.sh off turns it off and deletes it"
