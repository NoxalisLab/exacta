// Cost of a decode step by row count, for row policies 8 and 9. Host arithmetic only (no CUDA): tests/test_rowcost.cpp
// compiles this file alone. It decides HOW MANY drafts are verified, never what a row computes.
//
// Off (QE_ROW_EXACT=0, QE_ROW_SCALE=0), nothing here is read: row_time() interpolates between multiples of 16 as before.
//
// QE_ROW_EXACT=1 (S2). The interpolation says that 62 rows cost less than 64. Measured, they cost more (132.5 ms against
// 118): the wide kernels need a complete tile. Each width that is not a multiple of 16 gets its own cost, kept as a
// RATIO to the next multiple of 32, so that it follows that width's cost. The ratios below are starting values only:
//   - ratio[r] moves from its starting value to what this server measures at r (weights 1/4, 1/5, ... 1/16),
//   - band[b] is the mean of measured / starting ratio over the 32-row band, within 0.8 .. 1.3, applied to the widths of
//     the band never visited. When a kernel change makes 62 rows cheap (shared HC, QE_ROW_PAD), 58 and 60 follow without
//     a visit.
//
// QE_ROW_SCALE=1 (S3). cost(r) = scale[stream band] * shape(r). The scale (1/16) follows the content for every width at
// once, the shape (1/64) corrects one width. A width idle for STALE steps and predicted within 3 % of the best is tried
// for 4 steps, so that a wrong value cannot exclude it for ever. A width never measured is tried from 25 %: the
// starting value of 192 rows (286 ms) was 24 % too high (METHODES 10.14), so 3 % would never have reached it. If the
// times of such a trial were not usable (admissions), the wait before the next one is multiplied by 4 each time.
//
// A single slow step must not price a width out: a time above 1.5 times the prediction is refused while the width has
// fewer than 4 measures, above 3 times afterwards. A width refused 3 times in a row is really slow: the next time counts,
// limited to that bound.
#pragma once
#include <algorithm>
#include <cmath>

struct RowCost {
    static constexpr int ROWS = 256, BANDS = 4, STALE = 200, TRIALS = 4, FEW = 4;
    double shape[ROWS + 1] = {}, ratio[ROWS + 1] = {}, band[ROWS/32] = {}, scale[BANDS] = {};
    int n_shape[ROWS + 1] = {}, n_ratio[ROWS + 1] = {}, n_band[ROWS/32] = {};
    int high[ROWS + 1] = {};      // times refused in a row
    int tried[ROWS + 1] = {};     // trials of a width that has no measure yet
    long used[ROWS + 1] = {}, step = 0, clean = 0, rejected = 0, probes = 0, probe_steps = 0;
    int pad = 0;               // QE_ROW_PAD of this table: 0, 16 or 32
    int target = 0, left = 0, tries = 0;  // current trial (rank 0)

    static int up(int r, int q) { return std::min((r + q - 1) / q * q, ROWS); }
    static int stream_band(int n) { return std::clamp((n - 1) / 16, 0, BANDS - 1); }

    void reset(const double* ms, int pad_rows) {  // ms: table of the multiples of 16
        *this = RowCost{};
        pad = pad_rows;
        for (int r = 16; r <= ROWS; r += 16) shape[r] = ms[r];
        std::fill_n(scale, BANDS, 1.);
        std::fill_n(band, ROWS/32, 1.);
    }

    // Multiple of 16. ms: the live table of the caller, used unless scaled.
    double aligned(const double* ms, int r, int n, bool scaled) const {
        return scaled ? scale[stream_band(n)] * shape[r] : ms[r];
    }
    double between(const double* ms, int r, int n, bool scaled) const {  // the previous rule
        const int hi = up(r, 16);
        const double h = aligned(ms, hi, n, scaled);
        return hi == 16 || hi == r ? h : h + (aligned(ms, hi-16, n, scaled) - h) * (hi-r) / 16.;
    }
    // Starting value of cost(r) / cost(next multiple of 32), from the dc100c SATROW9 lines.
    double start(const double* ms, int r, int n, bool scaled) const {
        const double ref = aligned(ms, up(r, 32), n, scaled);
        if (pad) return aligned(ms, up(r, pad), n, scaled) / ref;  // the dense kernels run at the padded width
        struct P { int r; double x; };
        auto line = [&](std::initializer_list<P> p) {
            const P* a = p.begin();
            while (a + 2 < p.end() && r > a[1].r) ++a;
            const double t = std::clamp(double(r - a->r) / (a[1].r - a->r), 0., 1.);
            return a->x + t * (a[1].x - a->x);
        };
        const int lo = up(r, 32) - 16;
        const double half = lo ? aligned(ms, lo, n, scaled) / ref : 1.;
        if (r > 16 && r < 32) return line({{16, half}, {24, 1.}, {26, 1.05}, {28, 1.12}, {30, 1.18}, {31, 1.18}});
        if (r > 48 && r < 64) return line({{48, half}, {54, 1.15}, {56, 1.15}, {58, 1.18}, {60, 1.20}, {62, 1.16}, {63, 1.16}});
        if ((r > 80 && r < 96) || (r > 112 && r < 128)) return 1.05;
        return between(ms, r, n, scaled) / ref;
    }
    double time(const double* ms, int r, int n, bool exact, bool scaled) const {
        if (!exact || r <= 16 || r % 16 == 0 || r > ROWS) return between(ms, r, n, scaled);
        const double x = n_ratio[r] ? ratio[r] : start(ms, r, n, scaled) * band[(r-1)/32];
        return aligned(ms, up(r, 32), n, scaled) * x;
    }

    // One step of r rows was launched. Counts idle widths even when the time is not clean.
    void visited(int r) {
        if (target) {
            if (r == target) { ++probe_steps; if (--left <= 0) target = 0; }
            else if (++tries >= 2*TRIALS) { used[target] = step; target = 0; }  // the confidences no longer fill it
        }
        ++step;
        if (r >= 1 && r <= ROWS) {
            if (step - used[r] > STALE) n_shape[r] = std::min(n_shape[r], 2);  // relearn quickly after a long absence
            used[r] = step;
        }
    }
    // Clean time of a step (graph already captured, no admission, extra passes removed). Call after visited(r).
    void learn(const double* ms, int r, int n, double t, bool exact, bool scaled) {
        if (r < 1 || r > ROWS || !(t > 0)) return;
        const double predicted = time(ms, r, n, exact, scaled);
        const bool odd = exact && r > 16 && r % 16;
        const double most = predicted * ((odd ? n_ratio[r] : n_shape[r]) < FEW ? 1.5 : 3.);
        if (!(t < most)) {  // a pause of the machine is not a cost
            if (++high[r] <= 3) { ++rejected; return; }
            t = most;
        }
        high[r] = 0;
        ++clean;
        const int b = (r-1)/32;
        if (odd) {
            const double x = t / aligned(ms, up(r, 32), n, scaled), x0 = start(ms, r, n, scaled);
            if (!n_ratio[r]) ratio[r] = x0 * band[b];
            ratio[r] += (x - ratio[r]) / std::min(++n_ratio[r] + 3, 16);
            band[b] = std::clamp(band[b] + (x/x0 - band[b]) / std::min(++n_band[b] + 3, 16), .8, 1.3);
        }
        if (!scaled) return;
        double& s = scale[stream_band(n)];
        if (r % 16) {  // moves the scale only through a ratio that is already settled
            if (exact && n_ratio[r] >= 8) s += (s*t/predicted - s) / 16;
            return;
        }
        // Relearning an idle width must not move the others.
        const bool settled = n_shape[r] == 0 || n_shape[r] > 4;
        if (settled) s += (t/shape[r] - s) / 16;
        shape[r] += (t/s - shape[r]) / std::min(++n_shape[r] + 1, 64);
    }

    // Widths proposed by the scaled table. Above 64 rows only complete 32-row tiles.
    static bool proposed(int total) { return total <= 64 || total % 32 == 0; }
    // rate[k]: predicted tokens per ms of the best plan of 16*k rows, 0 if none. best: the chosen total.
    // Returns the total to run: best, or a width to try.
    int trial(int level, int best, double best_rate, const double* rate, int limit) {
        if (target) return target <= limit && rate[target/16] > 0 ? target : best;
        if (level != 1) return best;
        const int next = best/32*32 + 32;
        if (next > limit || next > ROWS || rate[next/16] <= 0) return best;
        const bool known = n_shape[next] > 0;
        const long wait = known ? STALE : long(STALE) << 2*std::min(tried[next], 4);
        if (step - used[next] < wait || rate[next/16] < (known ? .97 : .75)*best_rate) return best;
        if (!known) ++tried[next];
        target = next; left = TRIALS; tries = 0; ++probes;
        return target;
    }
};
