#!/usr/bin/env bash
# Shared by install.sh, start.sh, stop.sh, status.sh and faststart.sh (sourced, not executed).
# Everything runs on the head node; the worker is reached over SSH (WORKER_SSH).

PKG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENGINE_DIR=$(dirname "$PKG_DIR")
REPO_DIR=$(dirname "$ENGINE_DIR")
. "$ENGINE_DIR/deploy/env.sh"
if [[ -z ${QE_CONF:-} && ! -f $PKG_DIR/exacta.conf && -f $PKG_DIR/qengine.conf ]]; then
  QE_CONF=$PKG_DIR/qengine.conf
fi
QE_CONF=${QE_CONF:-$PKG_DIR/exacta.conf}

# Exit codes: 1 = error, 2 = configuration, 3 = the machines are busy (another engine is running).
die() { echo "error: $*" >&2; exit 1; }

qe_load_config() {
  if [ ! -f "$QE_CONF" ]; then
    echo "error: missing $QE_CONF: copy exacta.conf.example to exacta.conf and edit it" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  . "$QE_CONF"
  exacta_aliases
  : "${RDMA_DEV:=${IB_HCA%%,*}}"
  : "${WORKER_MODEL_DIR:=$MODEL_DIR}" "${WORKER_QE_DIR:=$QE_DIR}"
  : "${NVCC:=/usr/local/cuda/bin/nvcc}" "${NCCL_WHEEL:=nvidia-nccl-cu13==2.31.2}" "${QE_IMAGE:=exacta:runtime}"
  : "${CPUS:=5-9,15-19}" "${API_HOST:=127.0.0.1}" "${API_PORT:=8010}" "${SERVED_NAME:=qengine}"
  : "${CTRL_PORT:=18600}" "${HEAD_CONTAINER:=exacta}" "${LOAD_TIMEOUT:=900}"
  : "${SLOTS:=32}" "${MAX_CONTEXT:=32768}" "${DRAFTS:=4}" "${BATCH_ROWS:=8}"
  : "${PREFIX_GATE:=2}" "${RDMA:=1}" "${MOE_WHOLE:=1}"
  : "${NCCL_QPS:=4}" "${NCCL_NET_CHANNELS:=4}" "${NGRAM:=0}" "${WARMUP:=1}"
  : "${BUSY_NAME_RE:=^(exacta|qengine|qe-|qwen4-)}" "${BUSY_IMAGE_RE:=vllm}"
  : "${DRAFT_HEAD=auto}" "${NCCL_IMAGE:=}" "${API_KEY_FILE:=}" "${EXTRA_ENV:=}"
  : "${HF_MODEL_REPO=Qwen/Qwen4-35B-A3B}" "${HF_MODEL_REVISION:=main}" "${MODEL_MIN_FREE_GB:=120}"
  : "${DRAFT_HF_REPO=noxalis/qengine-mtp2}" "${DRAFT_FILE:=mtp2.safetensors}"
  : "${DRAFT_SHA256=71a1065b019f47a0741557b68a26c988e5f1ecb05fac6757275dc457d0c03985}"
  : "${SYNC_MODEL:=1}" "${X12_CHECK:=quick}"
  : "${IMAGE_DIR:=$QE_DIR/weights}" "${IMAGE_MAX_USE:=85}"
  local k v
  for k in HEAD_IP WORKER_IP WORKER_SSH IFNAME IB_HCA RDMA_DEV MODEL_DIR WORKER_MODEL_DIR QE_DIR WORKER_QE_DIR; do
    v=${!k:-}
    case "$v" in
      "")              echo "error: $QE_CONF: $k is empty" >&2; exit 2 ;;
      *CHANGE_ME*)     echo "error: $QE_CONF: $k still holds CHANGE_ME" >&2; exit 2 ;;
      *[[:space:]\']*) echo "error: $QE_CONF: $k must not contain spaces or quotes" >&2; exit 2 ;;
    esac
  done
  if [ "$DRAFT_HEAD" = auto ]; then
    DRAFT_HEAD=$QE_DIR/drafts/$DRAFT_FILE; : "${WORKER_DRAFT_HEAD:=$WORKER_QE_DIR/drafts/$DRAFT_FILE}"
  fi
  : "${WORKER_DRAFT_HEAD:=$DRAFT_HEAD}"
  [ -n "$DRAFT_HEAD" ] || WORKER_DRAFT_HEAD=
  for k in DRAFT_HEAD WORKER_DRAFT_HEAD NCCL_IMAGE API_KEY_FILE NVCC QE_IMAGE CPUS IMAGE_DIR; do
    case "${!k:-}" in
      *CHANGE_ME*)     echo "error: $QE_CONF: $k still holds CHANGE_ME (leave it empty if unused)" >&2; exit 2 ;;
      *[[:space:]\']*) echo "error: $QE_CONF: $k must not contain spaces or quotes" >&2; exit 2 ;;
    esac
  done
  case " $EXTRA_ENV" in *[[:space:]]QE_STANDBY=1*|*[[:space:]]EXA_STANDBY=1*)
    echo "error: $QE_CONF: QE_STANDBY=1 needs something that starts rank 1 again each time it ends, which this package does not do: use deploy/compose.yml (spec/switch.md)" >&2; exit 2 ;;
  esac
  case "$NGRAM" in 0|1) ;; *) echo "error: $QE_CONF: NGRAM must be 0 or 1" >&2; exit 2 ;; esac
  case "$WARMUP" in 0|1|2) ;; *) echo "error: $QE_CONF: WARMUP must be 0, 1 or 2" >&2; exit 2 ;; esac
  case "$IMAGE_DIR" in /*) ;; *) echo "error: $QE_CONF: IMAGE_DIR must be an absolute path" >&2; exit 2 ;; esac
  case "$IMAGE_MAX_USE" in [1-9]|[1-9][0-9]) ;; *) echo "error: $QE_CONF: IMAGE_MAX_USE must be 1 to 99 (percent)" >&2; exit 2 ;; esac
  case "$BUSY_NAME_RE$BUSY_IMAGE_RE" in *\'*) echo "error: $QE_CONF: no quote in BUSY_*_RE" >&2; exit 2 ;; esac
  if [ "$API_HOST" = 0.0.0.0 ]; then HEALTH_URL="http://127.0.0.1:$API_PORT/health"; else HEALTH_URL="http://$API_HOST:$API_PORT/health"; fi
}

# Run a command line on the worker. Wn: same, with stdin detached (for commands that start a daemon).
W()  { ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_SSH" "$@" 8>&-; }   # 8: the lock of start.sh, which a shared ssh connection would keep
Wn() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_SSH" "$@" 8>&-; }

# Engine variables that both ranks must share, as space-separated K=V.
qe_engine_env() {
  echo "NCCL_SOCKET_IFNAME=$IFNAME NCCL_IB_HCA=$IB_HCA NCCL_DEBUG=${NCCL_DEBUG:-WARN}" \
       "NCCL_IB_QPS_PER_CONNECTION=$NCCL_QPS NCCL_NCHANNELS_PER_NET_PEER=$NCCL_NET_CHANNELS" \
       "QE_WORLD=2 QE_SLOTS=$SLOTS QE_MAX_CONTEXT=$MAX_CONTEXT QE_CTRL_HOST=$HEAD_IP QE_CTRL_PORT=$CTRL_PORT" \
       "QE_BATCH_ROWS=$BATCH_ROWS QE_PREFIX_GATE=$PREFIX_GATE QE_RDMA=$RDMA QE_MOE_WHOLE=$MOE_WHOLE QE_NGRAM=$NGRAM QE_WARMUP=$WARMUP" \
       "QE_RDMA_DEV=$RDMA_DEV $EXTRA_ENV"
}

# What occupies a node: every process named exacta or qengine, every running container whose name or image
# matches the BUSY_* expressions. One line per finding, nothing when the node is free.
QE_PROBE='
for p in $(pgrep -x "(exacta|qengine)" 2>/dev/null); do
  echo "process $(cat /proc/$p/comm 2>/dev/null), pid $p, binary $(readlink -f /proc/$p/exe 2>/dev/null || echo unknown)"
done
if command -v docker >/dev/null 2>&1; then
  docker ps --format "{{.Names}} {{.Image}}" 2>/dev/null | while read -r n i; do
    if echo "$n" | grep -Eq "$NAME_RE" || echo "$i" | grep -Eiq "$IMAGE_RE"; then echo "container $n (image $i)"; fi
  done
fi
true'
qe_busy_head()   { NAME_RE=$BUSY_NAME_RE IMAGE_RE=$BUSY_IMAGE_RE bash -c "$QE_PROBE"; }
qe_busy_worker() { W "NAME_RE='$BUSY_NAME_RE' IMAGE_RE='$BUSY_IMAGE_RE' bash -s" <<<"$QE_PROBE" 2>/dev/null; }

# Prints the findings of both nodes ("head: ..." / "worker: ...") and returns 1 when there is one.
qe_busy() {
  local h w
  h=$(qe_busy_head) || true
  if ! w=$(qe_busy_worker); then w="cannot reach $WORKER_SSH over ssh (state unknown)"; fi
  [ -z "$h" ] || echo "$h" | sed 's/^/head:   /'
  [ -z "$w" ] || echo "$w" | sed 's/^/worker: /'
  [ -z "$h$w" ]
}

# Pids on the worker of the engine this package started: processes of the SSH user whose binary is
# WORKER_QE_DIR/exacta. Looked at only: stop.sh ends the one that start.sh wrote down.
QE_OURS='
want=$(readlink -f "$BIN")
for p in $(pgrep -x "(exacta|qengine)" -u "$(id -u)" 2>/dev/null); do
  [ "$(readlink -f /proc/$p/exe 2>/dev/null)" = "$want" ] && echo "$p"
done
true'
qe_worker_pids() { W "BIN='$WORKER_QE_DIR/exacta' bash -s" <<<"$QE_OURS"; }

# In the shell that becomes rank 1, in WORKER_QE_DIR, right before exec: writes itself down in log/worker.pid. No engine without that record, which is
# what stop.sh goes by. For start.sh and faststart.sh. It holds no single quote and expands nothing here.
QE_RECORD='s=$(sed "s/^.*) //" /proc/$$/stat | cut -d" " -f20); read -r b < /proc/sys/kernel/random/boot_id; echo $$ $s $b > log/worker.pid.new && mv -f log/worker.pid.new log/worker.pid'
# What was written down of rank 1 in D/log/worker.pid: "PID START BOOT" (START: field 22 of /proc/PID/stat; with the boot, a number given to another
# process is not taken for ours). Prints PID:START while that very process is there.
QE_RECORDED='
{ read -r p s b < "$D/log/worker.pid"; } 2>/dev/null || exit 0
[ "$b" = "$(cat /proc/sys/kernel/random/boot_id)" ] || exit 0
[[ "$p" =~ ^[0-9]+$ && "$s" =~ ^[0-9]+$ ]] || exit 0
[ "$(sed "s/^.*) //" "/proc/$p/stat" 2>/dev/null | cut -d" " -f20)" != "$s" ] || echo "$p:$s"; true'
# Before QE_ENDED, on the worker: ends the process P, and names the other engines of the same binary ("other PID"). It signals nothing but P,
# and P no more once it is ending (no name of its binary left). Five seconds first: rank 1 ends by itself when rank 0 does.
QE_END_IT='
same() { [ -n "$P" ] && readlink "/proc/${P%%:*}/exe" >/dev/null 2>&1 && [ "$(sed "s/^.*) //" "/proc/${P%%:*}/stat" 2>/dev/null | cut -d" " -f20)" = "${P#*:}" ]; }
others() { for x in $(pgrep -x "(exacta|qengine)" -u "$(id -u)" 2>/dev/null); do
  [ "$x" = "${P%%:*}" ] || [ "$(readlink -f /proc/$x/exe 2>/dev/null)" != "$(readlink -f "$D/exacta")" ] || echo "other $x"
done; }
for i in 1 2 3 4 5; do same || [ -n "$(others)" ] || break; sleep 1; done
others
if same; then kill "${P%%:*}"; for i in 1 2 3 4 5 6 7 8 9 10; do same || break; sleep 1; done; fi
if same; then kill -9 "${P%%:*}"; fi
'
# Waits until engines have really ended on a node. P: "PID:START ...", WAIT: seconds at most. An engine that ends has lost the name of its binary
# already while it still gives back tens of GB: it counts until /proc no longer has its number, a zombie included, since start.sh refuses to start then.
# With SCAN=1, engines that are ending without being in P are waited for too (no command line left: a stop.sh before this one gave
# up on them, or docker already forgot their container). Then the memory must have stopped coming
# back, two seconds in a row. It signals nothing. Last line: "ended GB" (available memory), "left PID ...", "rising GB" or "unread".
QE_ENDED='
start_of() { sed "s/^.*) //" "/proc/$1/stat" 2>/dev/null | cut -d" " -f20; }
left() {
  for x in $P; do [ "$(start_of "${x%%:*}")" = "${x#*:}" ] && echo "${x%%:*}"; done
  [ "${SCAN:-}" = 1 ] || return 0
  for x in $(pgrep -x "(exacta|qengine)" 2>/dev/null); do [ -n "$(tr -d "\\0" 2>/dev/null < "/proc/$x/cmdline")" ] || { [ -n "$(start_of "$x")" ] && echo "$x"; }; done
}
avail() { awk "/^MemAvailable/ {print \$2}" /proc/meminfo; }
[ -n "$(start_of 1)" ] || { echo unread; exit 0; }   # /proc hides the processes of others: nothing can be said
end=$(($(date +%s) + WAIT)) still=0
while l=$(left | sort -un | xargs); [ -n "$l" ]; do [ "$(date +%s)" -lt "$end" ] || { echo "left $l"; exit 0; }; sleep 1; done
a=$(avail)
while [ $still -lt 2 ]; do
  sleep 1; b=$(avail); [[ "$a" =~ ^[0-9]+$ && "$b" =~ ^[0-9]+$ ]] || { echo unread; exit 0; }
  if [ $((b - a)) -gt 524288 ]; then still=0; [ "$(date +%s)" -lt "$end" ] || { echo "rising $((b / 976563))"; exit 0; }; else still=$((still + 1)); fi; a=$b
done
echo "ended $((b / 976563))"'
QE_STARTS='for p in $PIDS; do s=$(sed "s/^.*) //" "/proc/$p/stat" 2>/dev/null | cut -d" " -f20); [ -z "$s" ] || echo "$p:$s"; done; true'

qe_head_running() { docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$HEAD_CONTAINER"; }

sha_of() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }

# qe_same_hot "K=V ..." : the hot vocabulary that each rank reads beside its own binary is the same on both nodes, or on neither. When these
# variables name another one or none, the ranks compare it when they start.
qe_same_hot() {
  local h w f=data/mtp_hot64.txt
  case " $1 " in *" QE_MTP_HOT="*|*" EXA_MTP_HOT="*) return 0 ;; esac
  h=$(sha_of "$QE_DIR/$f"); w=$(W "sha256sum '$WORKER_QE_DIR/$f' 2>/dev/null | cut -d' ' -f1") || { echo "cannot reach $WORKER_SSH" >&2; return 1; }
  [ "$h" = "$w" ] && { [ -n "$h" ] || echo "note: no $f on either node: drafts without the hot vocabulary (slower)" >&2; return 0; }
  echo "the hot vocabulary $f differs or is missing on one node (head ${h:-none}, worker ${w:-none})" >&2; return 1
}

# The files that both ranks read are there and the same on both nodes. Sets hb (sha256 of the binary) and hd (of the draft head, empty without one).
qe_same_files() {
  local wb hn wn wd
  hd=
  [ -x "$QE_DIR/exacta" ] || die "no binary at $QE_DIR/exacta: run package/install.sh"
  [ -f "$MODEL_DIR/config.json" ] || die "no config.json in $MODEL_DIR"
  hb=$(sha_of "$QE_DIR/exacta")
  wb=$(W "sha256sum '$WORKER_QE_DIR/exacta' 2>/dev/null | cut -d' ' -f1") || die "cannot reach $WORKER_SSH"
  [ -n "$wb" ] || die "no binary at $WORKER_QE_DIR/exacta on the worker: run package/install.sh"
  [ "$hb" = "$wb" ] || die "the binaries differ (head $hb, worker $wb): run package/install.sh"
  hn=$(sha_of "$QE_DIR/nccl/libnccl.so.2")
  wn=$(W "sha256sum '$WORKER_QE_DIR/nccl/libnccl.so.2' 2>/dev/null | cut -d' ' -f1")
  [ -n "$hn" ] && [ "$hn" = "$wn" ] || die "NCCL library missing or different on the two nodes: run package/install.sh"
  qe_same_hot "$EXTRA_ENV" || die "run package/install.sh"
  if [ -n "$DRAFT_HEAD" ]; then
    [ -f "$DRAFT_HEAD" ] || die "draft head $DRAFT_HEAD not found"
    hd=$(sha_of "$DRAFT_HEAD")
    wd=$(W "sha256sum '$WORKER_DRAFT_HEAD' 2>/dev/null | cut -d' ' -f1")
    [ "$hd" = "$wd" ] || die "the draft head differs or is missing on the worker ($WORKER_DRAFT_HEAD)"
  fi
}

# ---- fast start: the image of the weights that faststart.sh wrote ------------------------------------
# IMAGE_DIR/record, one key=value per line, is written by faststart.sh only:
#   state=writing dir=image.XXXXXX                         a construction that has not ended (or was cut)
#   state=on dir=... file=INODE:SIZE:MTIME binary= draft= hot= model=   checked, used by start.sh
# The image is IMAGE_DIR/<dir>/weights.img. Nothing that is not in this record is ever used or deleted.
qe_fast_read() {
  local k v
  fs_state='' fs_dir='' fs_file='' fs_binary='' fs_draft='' fs_hot='' fs_model=''
  [ -f "$IMAGE_DIR/record" ] || return 1
  while IFS='=' read -r k v; do
    case "$k" in state|dir|file|binary|draft|hot|model) printf -v "fs_$k" %s "$v" ;; esac
  done < "$IMAGE_DIR/record"
  [[ $fs_dir =~ ^image\.[A-Za-z0-9]{6}$ ]] && [[ $fs_state = on || $fs_state = writing ]] && return 0
  echo "note: $IMAGE_DIR/record cannot be read: no fast start" >&2; fs_state=''; return 1
}
qe_fast_id() { stat -c '%i:%s:%Y' "$1" 2>/dev/null; }
qe_fast_hot() { sha_of "$QE_DIR/data/mtp_hot64.txt"; }
# qe_fast_image BINARY_SHA DRAFT_SHA : the image to start from (path under IMAGE_DIR), or nothing. An image that is gone, touched, or made
# for something else is not used: the service starts from the checkpoint, more slowly, and says why.
qe_fast_image() {
  local why=
  qe_fast_read && [ "$fs_state" = on ] || return 1
  if [ "$fs_file" != "$(qe_fast_id "$IMAGE_DIR/$fs_dir/weights.img")" ]; then why="its file is gone or was changed"
  elif [ "$fs_binary" != "$1" ]; then why="the engine was installed again since"
  elif [ "$fs_draft" != "$2" ]; then why="the draft head is another one"
  elif [ "$fs_hot" != "$(qe_fast_hot)" ]; then why="the hot vocabulary is another one"
  elif [ "$fs_model" != "$MODEL_DIR" ]; then why="MODEL_DIR is another one"; fi
  [ -z "$why" ] && { echo "$fs_dir/weights.img"; return 0; }
  echo "note: the image of the weights is not used, $why: starting from the checkpoint (faststart.sh on writes it again)" >&2; return 1
}
