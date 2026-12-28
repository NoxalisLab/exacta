// QE_STANDBY=1: an engine that is ready but holds neither weights nor caches, and waits for its turn. Contract: spec/switch.md.
// Nothing here knows the model or CUDA: every engine of ours includes this file as it is.
//   arm()      before the control connection: from now on rank 0 ends when its front is gone
//   connected() once it is up: a rank that hangs or loses the other one ends by itself
//   wait()     once everything that can be refused without the memory has been checked: returns when this rank owns its machine
//   serving()  right before READY
// To give the machine back, the engine ends. The next period is served by a new process.
#pragma once
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
namespace standby {
// Another value is refused: an engine that takes "true" for "off" would load at once, over the model that serves.
inline const bool on = [] {
    const char* e = getenv("QE_STANDBY"); if (!e || !strcmp(e, "0")) return false;
    if (strcmp(e, "1")) { fprintf(stderr, "QE_STANDBY must be 0 or 1\n"); fflush(stderr); _exit(2); }
    return true;
}();
inline double now() { timespec t; clock_gettime(CLOCK_BOOTTIME, &t); return double(t.tv_sec) + t.tv_nsec * 1e-9; }
inline double number(const char* name, double dflt) {
    const char* e = getenv(name); if (!e || !*e) return dflt;
    char* end; const double v = strtod(e, &end);
    if (*end || !(v > 0 && v < 1e9)) { fprintf(stderr, "%s must be a number above 0\n", name); exit(2); }
    return v;
}
struct State { int rank = 0; std::atomic<int> ctrl{-1}; std::atomic<const char*> phase{""}; std::atomic<double> until{0}; std::atomic<bool> quiet{false}, done{false}; };
inline State& state() { static State s; return s; }
[[noreturn]] inline void die(const char* fmt, ...) {
    char b[400]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap);
    fprintf(stderr, "rank %d: FATAL: standby: %s\n", state().rank, b); fflush(stderr);
    _exit(1);  // other threads may be inside the driver or NCCL
}
inline bool gone(int fd, short ask) { pollfd p{fd, ask, 0}; return poll(&p, 1, 0) > 0 && (p.revents & (POLLHUP | POLLERR | POLLRDHUP)); }
// Runs from arm() to serving(). poll() ignores ctrl while it is -1. NCCL and the driver can wait for ever for a rank that died: nothing else watches the start.
inline void guard() {
    State& s = state(); double hup = 0;
    for (; !s.done; usleep(50000)) {
        const double t = now(), u = s.until;
        if (u && t > u) die("%s did not end in time", s.phase.load());
        if (s.quiet) { hup = 0; continue; }  // wait() watches both ends itself
        if (!s.rank && gone(0, 0)) die("the front is gone during: %s", s.phase.load());
        if (!gone(s.ctrl, POLLRDHUP)) hup = 0;
        else if (!hup) hup = t;
        else if (t - hup > 2) die("rank %d is gone during: %s", 1 - s.rank, s.phase.load());  // 2 s: its reason, if it sent one, is read first
    }
}
inline void enter(const char* phase, double seconds, bool quiet = false) { State& s = state(); s.until = 0; s.phase = phase; s.until = seconds ? now() + seconds : 0; s.quiet = quiet; }
inline std::string owner(int rank) { const char* e = getenv("QE_OWNER"); return std::string(e && *e ? e : "exacta-owner") + "." + std::to_string(rank); }
inline void arm(int rank) {
    state().rank = rank;
    for (const char* n : {"QE_STANDBY_PREP_S", "QE_STANDBY_WAIT_S", "QE_STANDBY_LOAD_S"}) number(n, 1);  // refused now, not once the other model has left
    if (owner(rank).size() > 100) die("QE_OWNER is too long");
    if (!number("QE_STANDBY_MEM_GB", 0)) die("QE_STANDBY_MEM_GB must say how much memory this rank needs at its peak");
    enter("wait for the other rank", 0);  // as long as it takes: its supervisor may be starting it
    std::thread(guard).detach();
}
inline void connected(int ctrl) { state().ctrl = ctrl; enter("connection and checks", number("QE_STANDBY_PREP_S", 300)); }
inline void serving() { state().done = true; }

inline void tell(int fd, const char* line) {
    const std::string l = std::string(line) + "\n"; size_t o = 0;
    while (o < l.size()) { const ssize_t n = write(fd, l.data() + o, l.size() - o); if (n < 0 && errno == EINTR) continue; if (n <= 0) die("cannot write \"%s\"", line); o += n; }
}
// One line, never a byte more: what follows belongs to the readers of the engine. False: end of the input.
inline bool line(int fd, std::string& l) {
    l.clear(); char c;
    for (;;) {
        const ssize_t n = read(fd, &c, 1);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        if (c == '\n') return true;
        if (l.size() < 200) l += c;
    }
}
// The token of a machine: an abstract socket name. The kernel frees it when the process ends, however it ends; no file is left.
inline bool take_token(int rank, double until) {
    const std::string name = owner(rank);  // its length was checked by arm()
    sockaddr_un a{}; a.sun_family = AF_UNIX;
    memcpy(a.sun_path + 1, name.data(), name.size());
    const int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0); if (fd < 0) die("no socket for the token (%s)", strerror(errno));
    while (bind(fd, (sockaddr*)&a, socklen_t(offsetof(sockaddr_un, sun_path) + 1 + name.size()))) {
        if (errno != EADDRINUSE) die("the token cannot be taken (%s)", strerror(errno));
        if (now() > until) return false;
        usleep(5000);
    }
    return true;  // fd stays open until the process ends
}
inline double available_gb() {
    char b[256]; double kb = -1; FILE* f = fopen("/proc/meminfo", "r");
    while (f && kb < 0 && fgets(b, sizeof b, f)) if (sscanf(b, "MemAvailable: %lf", &kb) != 1) kb = -1;
    if (f) fclose(f);
    if (kb < 0) die("the memory state cannot be read");
    return kb * 1024 / 1e9;
}
inline void wait() {
    State& s = state(); std::string l;
    enter("standby", 0, true);
    fprintf(stderr, "rank %d: standby, %.1f GB available\n", s.rank, available_gb()); fflush(stderr);
    if (!s.rank) tell(1, "STANDBY 1");
    for (;;) {
        pollfd p[2] = {{s.rank ? s.ctrl.load() : 0, POLLIN, 0}, {s.ctrl, POLLRDHUP, 0}};
        if (poll(p, s.rank ? 1 : 2, -1) < 0) { if (errno == EINTR) continue; die("poll: %s", strerror(errno)); }
        if (!s.rank && p[1].revents) die("rank 1 is gone during: standby");
        if (!p[0].revents) continue;
        if (!line(p[0].fd, l)) {
            if (s.rank) die("rank 0 is gone during: standby");
            l = "END";
        }
        if (l == "END") { if (!s.rank) tell(s.ctrl, "END"); fprintf(stderr, "rank %d: ended while in standby\n", s.rank); fflush(stderr); _exit(0); }
        if (l == "LOAD") break;
        if (s.rank) die("rank 0 said \"%s\" instead of LOAD", l.c_str());
        tell(1, l == "PING" ? "PONG" : "ERR - only LOAD is understood in standby");
    }
    const double t0 = now(), grace = number("QE_STANDBY_WAIT_S", 60), need = number("QE_STANDBY_MEM_GB", 0);
    enter("load", number("QE_STANDBY_LOAD_S", 300));
    // Rank 0 first, on every engine: two engines told to load at once cannot take one machine each and block one another.
    if (!take_token(s.rank, t0 + grace)) die("another engine still holds this machine after %.0f s", grace);
    const double t1 = now();
    if (!s.rank) tell(s.ctrl, "LOAD");
    double have;
    while ((have = available_gb()) < need) { if (now() > t0 + grace) die("%.1f GB available after %.0f s, %.1f needed: nothing loaded", have, grace, need); usleep(20000); }
    fprintf(stderr, "rank %d: this machine is ours: token after %.2f s, %.1f GB available after %.2f s\n", s.rank, t1 - t0, have, now() - t0); fflush(stderr);
    if (s.rank) tell(s.ctrl, "OWNED");
    if (!line(s.ctrl, l) || l != (s.rank ? "GO" : "OWNED")) die("rank %d did not take its machine", 1 - s.rank);
    if (!s.rank) tell(s.ctrl, "GO");
}
}  // namespace standby
