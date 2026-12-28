// Start-up timeline, both loaders: boot::mark(name) closes the segment that started at the previous mark, boot::Span adds up
// the time spent in a function called many times. One line per rank once the warm-up has ended. The clock is read directly:
// the dry runs replace std::chrono's.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>
#include "standby.hpp"
namespace boot {
inline double clock_s(clockid_t c) { timespec t; clock_gettime(c, &t); return double(t.tv_sec) + t.tv_nsec * 1e-9; }
// Start of the process on CLOCK_BOOTTIME (field 22 of /proc/self/stat, 10 ms steps): what runs before main() is counted.
inline double born() {
    static const double t = [] {
        char b[2048]; FILE* f = fopen("/proc/self/stat", "r");
        if (!f) return clock_s(CLOCK_BOOTTIME);
        const size_t n = fread(b, 1, sizeof b - 1, f); fclose(f); b[n] = 0;
        const char* p = strrchr(b, ')');
        for (int k = 0; p && k < 20; ++k) { p = strchr(p + 1, ' '); }
        return p ? strtoull(p + 1, nullptr, 10) / double(sysconf(_SC_CLK_TCK)) : clock_s(CLOCK_BOOTTIME);
    }();
    return t;
}
struct Segment { std::string name; double wall, user, sys; };
struct Line { std::vector<Segment> seg; double last = born(), user = 0, sys = 0, load = 0; bool said = false; };  // load: end of the standby, 0 without it
inline Line& line() { static Line l; return l; }
inline void mark(const char* name) {
    Line& l = line();
    if (l.said) return;
    rusage u; getrusage(RUSAGE_SELF, &u);
    const double t = clock_s(CLOCK_BOOTTIME), us = u.ru_utime.tv_sec + u.ru_utime.tv_usec * 1e-6, ks = u.ru_stime.tv_sec + u.ru_stime.tv_usec * 1e-6;
    l.seg.push_back({name, t - l.last, us - l.user, ks - l.sys});
    l.last = t; l.user = us; l.sys = ks; if (!strcmp(name, "standby")) l.load = t;
}
struct Acc { double s = 0; long n = 0; };
struct Span { Acc& a; double t0 = clock_s(CLOCK_BOOTTIME); explicit Span(Acc& x) : a(x) {} Span(const Span&) = delete; ~Span() { a.s += clock_s(CLOCK_BOOTTIME) - t0; ++a.n; } };
// Whole functions of the checkpoint loader, temporaries included. The four timers of the "load:" line cover only part of them.
inline Acc pack, upload, slices, quant;
inline void report(int rank) {
    Line& l = line();
    if (l.said) return;
    l.said = true;
    const double now = clock_s(CLOCK_BOOTTIME);
    std::string s; char b[160];
    for (const auto& g : l.seg) {
        // user and system time of all threads: a segment with neither waits for the disk, the link or the other rank
        if (g.wall >= 0.5) snprintf(b, sizeof b, " | %s %.2f (user %.1f sys %.1f)", g.name.c_str(), g.wall, g.user, g.sys);
        else snprintf(b, sizeof b, " | %s %.2f", g.name.c_str(), g.wall);
        s += b;
    }
    fprintf(stderr, "rank %d BOOT %.2f s, process started at %.2f%s\n", rank, now - born(), clock_s(CLOCK_REALTIME) - (now - born()), s.c_str());
    if (l.load) fprintf(stderr, "rank %d BOOT %.2f s since LOAD\n", rank, now - l.load);
    if (pack.n) fprintf(stderr, "rank %d BOOT loader functions, temporaries included: pack %.2f s (%ld), upload %.2f s (%ld), slices %.2f s (%ld), low-precision copies %.2f s (%ld)\n",
                        rank, pack.s, pack.n, upload.s, upload.n, slices.s, slices.n, quant.s, quant.n);
}
}  // namespace boot
