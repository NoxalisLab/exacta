#!/usr/bin/env python3
"""package/install.sh must never delete the checkout it runs from. No GPU, no worker, no network: Linux, bash, git not needed.

  install_dirs_test.py            (INSTALL=FILE: another install.sh, to see what it does)

The whole install.sh runs on a copy of this checkout, with false ssh, scp, docker, nvcc, nvidia-smi, ping and pip: the "worker" is
another folder of this machine. QE_DIR is given in every way that leads back to the checkout, and as one folder for both machines; each must
be refused with the sources untouched, and an ordinary installation must still go to its end."""
import hashlib, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKES = {
    "ssh": 'while :; do case "$1" in -o) shift 2;; -n) shift;; *) break;; esac; done; shift; [ $# = 0 ] && exec bash; exec bash -c "$*"',
    "scp": 'a=(); for x in "$@"; do case "$x" in -o|BatchMode=yes) ;; -*) case "$x" in *r*) a+=(-r);; esac;; *:*) a+=("${x#*:}");; *) a+=("$x");; esac; done; exec cp "${a[@]}"',
    "docker": 'case "$1 $2" in "info --format") echo \'{"nvidia":{}}\';; "ps "*|"ps") ;; "image inspect") exit 1;; build*) echo built;; esac',
    "nvidia-smi": 'case "$*" in *compute_cap*) echo 12.1;; *) echo "NVIDIA GB10";; esac',
    "ping": "exit 0", "pgrep": "exit 1", "nice": 'shift 2; exec "$@"',
    "nvcc": 'case "$1" in --version) echo "Cuda compilation tools, release 13.0";; *) [ -f engine.cu ] && [ -f v15/ref/dots.hpp ] || { echo "no sources"; exit 1; }; while [ "$1" != -o ]; do shift; done; echo program > "$2";; esac',
    "python3": 'if [ "$2" = pip ]; then while [ "$1" != --target ]; do shift; done; mkdir -p "$2/nvidia/nccl/include" "$2/nvidia/nccl/lib"; '
               'printf "#define NCCL_MAJOR 2\\n#define NCCL_MINOR 31\\n#define NCCL_PATCH 2\\n" > "$2/nvidia/nccl/include/nccl.h"; echo lib > "$2/nvidia/nccl/lib/libnccl.so.2"; else exec REAL "$@"; fi',
}
bad = 0


def say(ok, what, more=""):
    global bad
    bad += not ok
    print(("OK    " if ok else "WRONG ") + what + ("" if ok else "\n" + more))


def tree(d):
    return {str(p.relative_to(d)): (os.readlink(p) if p.is_symlink() else hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(d.rglob("*")) if p.is_symlink() or p.is_file()}


def main():
    top = Path(tempfile.mkdtemp(prefix="exacta-install-"))
    fake = top / "bin"
    fake.mkdir()
    for name, body in FAKES.items():
        (fake / name).write_text("#!/bin/bash\n" + body.replace("REAL", sys.executable) + "\n")
        (fake / name).chmod(0o755)
    hw = top / "hw"
    (hw / "ib/rocetest/ports/1").mkdir(parents=True)
    (hw / "dev").mkdir()
    (hw / "ib/rocetest/ports/1/state").write_text("4: ACTIVE\n")
    (hw / "ib/rocetest/ports/1/link_layer").write_text("Ethernet\n")
    (hw / "verbs.h").write_text("")
    (hw / "meminfo").write_text("MemTotal: 127000000 kB\n")
    model = top / "model"
    model.mkdir()
    for f in ("config.json", "model.safetensors.index.json", "a.safetensors"):
        (model / f).write_text("{}")
    n = 0

    def play(what, qe, wqe, want, args=("--no-fetch",), before=None, said=""):
        """qe, wqe: functions of (checkout, folder of this case). want: 0 or the exit code of a refusal."""
        nonlocal n
        n += 1
        here = top / f"case{n}"
        co = here / "exacta"
        for d in ("package", "src", "data", "deploy", "server"):
            shutil.copytree(ROOT / d, co / d, ignore=shutil.ignore_patterns("exacta.conf", "__pycache__"))
        sh = co / "package/install.sh"
        if os.environ.get("INSTALL"):
            shutil.copyfile(os.environ["INSTALL"], sh)
        s = sh.read_text()
        for a, b in (("/sys/class/infiniband", hw / "ib"), ("/dev/infiniband", hw / "dev"), ("/proc/meminfo", hw / "meminfo"), ("/usr/include/infiniband/verbs.h", hw / "verbs.h")):
            assert a in s, a
            s = s.replace(a, str(b))
        sh.write_text(s)
        if before:
            before(co, here)
        q, w = qe(co, here), wqe(co, here)
        (co / "package/exacta.conf").write_text(f"HEAD_IP=127.0.0.1\nWORKER_IP=127.0.0.1\nWORKER_SSH=user@worker\nIFNAME=lo\nIB_HCA=rocetest\nMODEL_DIR={model}\nQE_DIR={q}\nWORKER_QE_DIR={w}\nDRAFT_HEAD=\nNVCC={fake}/nvcc\nQE_IMAGE=t:t\n")
        was = tree(co)
        r = subprocess.run(["bash", str(sh), *args], env={"PATH": f"{fake}:{os.environ['PATH']}", "HOME": str(top)}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        now = tree(co)
        # only an installation inside the checkout may add files, and only there
        lost = [f for f in was if now.get(f) != was[f]]
        extra = [f for f in now if f not in was and not any((co / f).is_relative_to(x) for x in ((q, w) if want == 0 else ()))]
        ok = r.returncode == want and not lost and (not extra) and (said in r.stdout)
        if want == 0 and "--check" not in args:
            for d in (q, w):
                d = Path(d)
                ok &= (d / "exacta").is_file() and (d / "src/v15/ref/dots.hpp").is_file() and (d / "data/mtp_hot64.txt").is_file() and not list(d.rglob(".exacta-shared*"))
        say(ok, what, f"      exit {r.returncode} (wanted {want}), {len(lost)} files of the checkout lost or changed, {len(extra)} added {extra[:3]}\n      " + "\n      ".join(r.stdout.splitlines()[-6:]))

    own, wown = (lambda c, h: h / "run"), (lambda c, h: h / "worker")
    link = lambda c, h: (h / "link").symlink_to(c)
    head, worker = "leads into this checkout", "is the same storage as"
    play("an ordinary installation", own, wown, 0)
    play("the checks alone", own, wown, 0, args=("--check",))
    play("each machine builds", own, wown, 0, args=("--no-fetch", "--build-both"))
    play("a folder inside the checkout", lambda c, h: c / "run", wown, 0)
    play("QE_DIR is the checkout", lambda c, h: c, wown, 2, said=head)
    play("the same, checks alone", lambda c, h: c, wown, 2, args=("--check",), said=head)
    play("the same, with fetch.sh first", lambda c, h: c, wown, 2, args=(), said=head)
    play("the same, by a link", lambda c, h: h / "link", wown, 2, before=link, said=head)
    play("the same, by a path with ..", lambda c, h: f"{c}/package/../", wown, 2, said=head)
    play("QE_DIR/src is a link to the sources", own, wown, 2, before=lambda c, h: ((h / "run").mkdir(), (h / "run/src").symlink_to(c / "src")), said=head)
    play("QE_DIR/src is the checkout", own, wown, 2, before=lambda c, h: ((h / "run").mkdir(), (h / "run/src").symlink_to(c)), said=head)
    play("the worker's folder is the checkout (it works: the sources come back from QE_DIR)", own, lambda c, h: c, 0)
    play("the two machines share QE_DIR", own, own, 2, said=worker)
    play("the same, by a link", own, wown, 2, before=lambda c, h: ((h / "run").mkdir(), (h / "worker").symlink_to(h / "run")), said=worker)
    shutil.rmtree(top)
    print(f"{n - bad} of {n}")
    sys.exit(bad != 0)


main()
