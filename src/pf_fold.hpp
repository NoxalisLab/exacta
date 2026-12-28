#pragma once

namespace x12 {
struct FoldPlan { int wide, small; bool moved; };
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr FoldPlan fold_plan(int c) {
    int r = c % 128;
    bool moved = c >= 128 && r && r <= 64;
    return {c/128 + int(r > 64 || moved), int(c && c <= 64), moved};
}
} // namespace x12
