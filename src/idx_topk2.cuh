// k_idx_topk2: same 512 groups in the same places as k_idx_topk (v14), one warp per row instead of 32.
// v14 gives a whole processor to one row, then makes it wait while ONE thread walks the 256 counters four times.
// Here the walk is a prefix sum inside the warp, and up to 24 rows share a processor.
//   Asc = false  order of v14 and of spec/v15 5.1: groups above the threshold, then the groups equal to it, each part ascending
//   Asc = true   order of spec/v15 6: all ascending
//   Fault        tests only. 1: equal groups of the earlier pieces forgotten (acts on ties only). 2: the groups equal to the
//                threshold come first: same groups, other places. 3: one key less: one place of every row is not written. 2 and 3 act without any tie.
// grid T, 32 threads. maxV must be a multiple of 4 (MAXLEN is a multiple of 1024, so maxV is one of 256) and score 16-byte aligned.
template <bool Asc = false, int Fault = 0>
__global__ void __launch_bounds__(32) k_idx_topk2(const float* __restrict__ score, const int* __restrict__ pos,
                                                  int* __restrict__ sel, int maxV) {
    pdl_enter();
    const int t = blockIdx.x, np = pos[t] + 1, lane = threadIdx.x;
    if (np <= IDX_DENSE_MAX) return;
    const int V = np / IDX_R;
    const uint4* key = reinterpret_cast<const uint4*>(score + size_t(t) * maxV);  // a lane reads four neighbour groups at once
    __shared__ unsigned hist[256];
    unsigned prefix = 0, mask = 0;  // same values in all lanes
    int need = IDX_KBLK - (Fault == 3);  // how many keys that begin with prefix are still to take
    for (int shift = 24; shift >= 0; shift -= 8) {
        __syncwarp();  // every lane has read the counters of the round before
        for (int i = lane; i < 256; i += 32) hist[i] = 0;
        __syncthreads();
        unsigned held = 0, run = 0;  // equal neighbours are added once: the first byte has only a few values
        for (int c = lane; 4 * c < V; c += 32) {
            const uint4 k = key[c];
            const unsigned v[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (4 * c + j >= V || (v[j] & mask) != prefix) continue;
                const unsigned d = (v[j] >> shift) & 255;
                if (d != held) { if (run) atomicAdd(&hist[held], run); held = d; run = 0; }
                run++;
            }
        }
        if (run) atomicAdd(&hist[held], run);
        __syncthreads();
        // Largest digit b with (keys above b) + (keys equal to b) >= need. Lane 0 holds the eight highest digits.
        int h[8], sum = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) { h[j] = int(hist[255 - 8 * lane - j]); sum += h[j]; }
        int end = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int x = __shfl_up_sync(0xffffffffu, end, o); if (lane >= o) end += x; }
        int above = end - sum, b = -1;
#pragma unroll
        for (int j = 0; j < 8; j++) if (b < 0) { if (above + h[j] >= need) b = 255 - 8 * lane - j; else above += h[j]; }
        const unsigned hit = __ballot_sync(0xffffffffu, b >= 0);  // never 0: at least `need` keys begin with prefix
        const int from = __popc((hit & (0u - hit)) - 1);           // the first lane that reaches need
        b = __shfl_sync(0xffffffffu, b, from); above = __shfl_sync(0xffffffffu, above, from);
        need -= above;
        prefix |= unsigned(b) << shift;
        mask |= 255u << shift;
    }
    // prefix = the 512th largest key; need = how many of the keys equal to it are taken, lowest groups first
    int* out = sel + size_t(t) * IDX_KBLK;
    const int cap = IDX_KBLK - need;
    int gt = 0, eq = 0;  // groups above / equal in the pieces of 128 already seen
    for (int c = lane; 4 * (c - lane) < V; c += 32) {
        const uint4 k = 4 * c < V ? key[c] : uint4{0, 0, 0, 0};
        const unsigned v[4] = {k.x, k.y, k.z, k.w};
        unsigned own = 0;    // low half: above, high half: equal
#pragma unroll
        for (int j = 0; j < 4; j++) if (4 * c + j < V) own += v[j] > prefix ? 1u : v[j] == prefix ? 65536u : 0u;
        unsigned to = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned x = __shfl_up_sync(0xffffffffu, to, o); if (lane >= o) to += x; }
        const unsigned all = __shfl_sync(0xffffffffu, to, 31);
        int rg = gt + int((to - own) & 0xffff), re = eq + int((to - own) >> 16);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int g = 4 * c + j;
            if (g >= V) continue;
            if (v[j] > prefix) { out[rg + (Asc ? min(re, need) : Fault == 2 ? need : 0)] = g; rg++; }
            else if (v[j] == prefix) { if (re < need) out[(Asc ? rg : Fault == 2 ? 0 : cap) + re] = g; re++; }
        }
        gt += all & 0xffff; if (Fault != 1) eq += all >> 16;
    }
}
