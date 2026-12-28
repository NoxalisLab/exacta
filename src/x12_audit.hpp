// QE_WEIGHTS_BUILD: every packed matrix is unpacked again on the host and compared with the rows it was made from. pack() leaves out
// escapes worth zero, so a -0 outside the exponent window comes back as +0: the only difference allowed, and it is counted.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>
struct X12Audit {
    bool on = false;
    unsigned long long words = 0, zeros = 0, wrong = 0;
    void run(const uint16_t* d, int64_t rows, int64_t K, const uint8_t* sm, const uint8_t* nb, const int* rp, const uint32_t* es, int base, int threads) {
        std::atomic<unsigned long long> z{0}, w{0};
        const int P = (int)std::max<int64_t>(1, std::min<int64_t>(threads, rows));
        auto part = [&](int p) {
            unsigned long long nz = 0, nw = 0; std::vector<uint16_t> v(K);
            for (int64_t r = rows * p / P; r < rows * (p + 1) / P; ++r) {
                const size_t o = (size_t)r * K;
                for (int64_t c = 0; c < K; ++c) { const int code = nb[(o + c) / 2] >> (4 * ((o + c) & 1)) & 15, s = sm[o + c]; v[c] = code == 15 ? 0 : uint16_t((s & 0x80) << 8 | (code + base) << 7 | (s & 0x7F)); }
                for (int e = rp[r]; e < rp[r + 1]; ++e) { const uint32_t c = es[e] >> 16; if (c < (uint32_t)K && !v[c]) v[c] = (uint16_t)es[e]; else ++nw; }
                for (int64_t c = 0; c < K; ++c) if (v[c] != d[o + c]) { if (d[o + c] == 0x8000 && !v[c]) ++nz; else ++nw; }
            }
            z += nz; w += nw;
        };
        std::vector<std::thread> t; for (int p = 1; p < P; ++p) t.emplace_back(part, p);
        part(0); for (auto& x : t) x.join();
        words += (unsigned long long)rows * K; zeros += z; wrong += w;
    }
};
static X12Audit x12_audit;
