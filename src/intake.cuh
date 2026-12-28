// Requests entering the engine (rank 0): waiting for announced requests, and what each round really read.
// Host only, no CUDA here. Everything is off by default. None of it changes a token: only the round in which a
// request is admitted moves, and rank 0 still sends the other rank the list of every round.
//
// Why. An idle engine collects requests for QE_BURST_MS after the first one. The front needs about 1.25 ms of
// interpreter time per prompt before it can write a GEN line, so a burst of 64 is not complete after 20 ms.
// A longer window would delay every lone request. With QE_ANNOUNCE_MS=N (1..100) the front writes
//     SOON <id>   request received, its GEN line will follow
//     GONE <id>   that request was refused or dropped, no GEN line will follow
// and the window stays open only while an announced request is missing. Bounds, all strict:
//   - never more than N ms after the first GEN of the round, whatever is announced later;
//   - an announcement older than N ms is forgotten, so a request that never comes costs one bounded wait;
//   - GEN, GONE and CANCEL each remove their id, also when the GEN line is refused;
//   - only an idle engine waits; with nothing announced the window is the one of QE_BURST_MS;
//   - announcements alone start no step and leave the hot options readable (decide() returns without deciding).
// The front sends these lines only if the READY line carries the word SOON, so old and new versions mix.
//
// QE_BURST_QUIET_MS=N (1..50, 0 or unset: off): the window also ends N ms after the last request read, so a lone
// request waits N ms instead of QE_BURST_MS while a burst keeps the whole window as long as it goes on arriving.
// It only ever shortens the window: QE_BURST_MS stays the bound. A request announced and still missing is waited
// for as above. Read by rank 0 only, no token changes.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#include <unordered_map>

static int intake_env(const char* name, int none, int hi) {  // unset: none; not a number or <= 0: 0; at most hi
    const char* v = getenv(name);
    if (!v) return none;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return *end || n <= 0 ? 0 : (int)std::min(n, (long)hi);
}
static int g_burst_ms = intake_env("QE_BURST_MS", 20, 50);            // collection window of an idle engine
static int g_quiet_ms = intake_env("QE_BURST_QUIET_MS", 0, 50);       // 0: off
static int g_announce_ms = intake_env("QE_ANNOUNCE_MS", 0, 100);      // 0: off
static int g_pipe_bytes = intake_env("QE_PIPE_BYTES", 0, 1 << 20);    // applied by the front at start, see pipe_apply
static const bool g_round_trace = intake_env("QE_ROUND_TRACE", 0, 1) == 1;  // one ROUND line per admission round

struct Announced {
    using Clock = std::chrono::steady_clock;
    std::unordered_map<std::string, Clock::time_point> soon;  // id -> time after which it is no longer waited for
    unsigned long long n = 0, gone = 0, late = 0;             // announced, withdrawn, forgotten
    void add(const std::string& id, Clock::time_point t, int ms) {
        if (ms <= 0 || id.empty()) return;
        soon[id] = t + std::chrono::milliseconds(ms); n++;
    }
    void withdraw(const std::string& id) { gone += soon.erase(id); }
    void arrived(const std::string& id) { soon.erase(id); }
    // Latest time a missing request is still waited for; {} if none is.
    Clock::time_point until(Clock::time_point t) {
        Clock::time_point last{};
        for (auto i = soon.begin(); i != soon.end();) {
            if (i->second <= t) { i = soon.erase(i); late++; continue; }
            last = std::max(last, i->second); ++i;
        }
        return last;
    }
    // End of that window without announcements. last: the last GEN read.
    static Clock::time_point plain(Clock::time_point first, Clock::time_point last, int burst, int quiet) {
        const auto end = first + std::chrono::milliseconds(burst);
        return quiet > 0 ? std::min(end, last + std::chrono::milliseconds(quiet)) : end;
    }
    // End of the collection window opened by the first GEN of an idle round. end: from plain().
    Clock::time_point window(Clock::time_point first, Clock::time_point t, Clock::time_point end, int ms) {
        if (ms <= 0) return end;
        return std::max(end, std::min(until(t), first + std::chrono::milliseconds(ms)));
    }
};

// Proof on both ranks that rounds were formed, counted from the admitted lists. The line is printed as the count
// grows (long runs without a pause) and each time the engine runs out of work, so the last one is always complete.
// Both ranks decide this from what they share (admissions, running sequences) and print the same lines at the same
// steps. Rank 0 alone reads the options: it tells the other rank to print too, see serve_batched. The figures after
// '|' exist on rank 0 only, the one that reads the front. largest and longest_ms restart at every hot change.
struct Intake {
    bool log = false;
    unsigned long long rounds = 0, requests = 0, held = 0, held_us = 0, next = 1, shown = 0;
    unsigned long long quiet = 0, quiet_us = 0;  // QE_BURST_QUIET_MS: windows it ended, time left in them
    size_t largest = 0; double longest_ms = 0;
    // A round that an announcement kept open `more` ms after the end of its normal window. Under 1 ms it is only
    // the rounding of poll(), which a round without announcement has too.
    void hold(double more) {
        if (more < 1) return;
        held++; held_us += (unsigned long long)(more * 1e3); longest_ms = std::max(longest_ms, more);
    }
    void early(double left) { if (left > 0) quiet++, quiet_us += (unsigned long long)(left * 1e3); }
};
static Intake g_intake;
static void intake_line(int rank, const Announced& a) {
    auto& k = g_intake;
    if (!k.log || k.shown == k.requests) return;
    k.shown = k.requests;
    char b[256] = "", c[80] = "";
    if (!rank) snprintf(b, sizeof b, " | announced=%llu withdrawn=%llu late=%llu held_rounds=%llu held_ms=%.1f longest_ms=%.1f pipe_size=%d",
                        a.n, a.gone, a.late, k.held, k.held_us / 1e3, k.longest_ms, fcntl(0, F_GETPIPE_SZ));
    if (!rank && (g_quiet_ms || k.quiet)) snprintf(c, sizeof c, " quiet_rounds=%llu quiet_left_ms=%.1f", k.quiet, k.quiet_us / 1e3);
    fprintf(stderr, "rank %d INTAKE rounds=%llu requests=%llu largest=%zu%s%s\n", rank, k.rounds, k.requests, k.largest, b, c);
}
static void intake_admitted(int rank, size_t n, const Announced& a) {
    if (!n) return;
    auto& k = g_intake;
    k.rounds++; k.requests += n; k.largest = std::max(k.largest, n);
    if (k.requests < k.next) return;
    while (k.next <= k.requests) k.next *= 2;
    intake_line(rank, a);
}

// Bench only (hot options): change the size of the pipe the front writes to while the engine is idle. 0: the
// kernel's default of 16 pages. Called at every hot change, also when the value asked is the same: an earlier
// refusal is tried again and the PIPE line always gives the size really in use. g_pipe_bytes stays the size ASKED:
// both ranks compare a digest of the option values, and rank 1 has no pipe to measure.
static void pipe_apply(int rank, int bytes) {
    g_pipe_bytes = bytes;
    if (rank) return;
    const int want = bytes ? bytes : 16 * (int)sysconf(_SC_PAGESIZE), had = fcntl(0, F_GETPIPE_SZ);
    const bool ok = had == want || fcntl(0, F_SETPIPE_SZ, want) >= 0;
    fprintf(stderr, "rank 0 PIPE asked %d%s, stdin pipe is %d bytes\n", want, ok ? "" : " (refused)", fcntl(0, F_GETPIPE_SZ));
}
static int pipe_waiting(int fd) { int n = 0; return ioctl(fd, FIONREAD, &n) < 0 ? -1 : n; }
