R"MSL(
// ---------------------------------------------------------------------------
// simdgroup_matrix gemm (NEEDLE_METAL_MATMUL=simdgroup, default), written from the msl spec.
// same GemmParams as `gemm`. 4 simdgroups (128 threads) per 64x64 C tile; simdgroup s owns
// quadrant (s / 2, s % 2) as 4x4 simdgroup_float8x8 fp32 accumulators.
// k slices of 16, copied in memory order (contiguous reads for either transpose), zero-filled
// past the edges so the inner loop has no tail path; next slice prefetched into registers.
// transposes go through simdgroup_load's flag; one kernel per (at, bt).
// edge fragments go through an 8x8 per-simdgroup scratch + bounds-checked copy.
// threadgroup mem: 2 x 5120 B operands (64 x (16 + 4 pad) floats) + 4 x 256 B scratch = 11264 B
// ---------------------------------------------------------------------------
#include <metal_simdgroup_matrix>
constant constexpr uint SGM_FM = 4, SGM_FN = 4;   // 8x8 accumulators per simdgroup
constant constexpr uint SGM_GR = 2, SGM_GC = 2;   // simdgroup grid per threadgroup
constant constexpr uint SGM_BM = SGM_GR * SGM_FM * 8, SGM_BN = SGM_GC * SGM_FN * 8;
constant constexpr uint SGM_BK = 16, SGM_PAD = 4;
constant constexpr uint SGM_THREADS = SGM_GR * SGM_GC * 32;
// floats per staged operand: the larger of its two layouts
constant constexpr uint SGM_A_FLOATS = SGM_BM * (SGM_BK + SGM_PAD) > SGM_BK * (SGM_BM + SGM_PAD)
    ? SGM_BM * (SGM_BK + SGM_PAD) : SGM_BK * (SGM_BM + SGM_PAD);
constant constexpr uint SGM_B_FLOATS = SGM_BN * (SGM_BK + SGM_PAD) > SGM_BK * (SGM_BN + SGM_PAD)
    ? SGM_BN * (SGM_BK + SGM_PAD) : SGM_BK * (SGM_BN + SGM_PAD);
// loops over accumulators must unroll: dynamic indexing spills simdgroup matrices to the stack (~13x slower)
#define SGM_UNROLL _Pragma("clang loop unroll(full)")

// staging split in two so the next k slice loads during this slice's multiplies:
// sgm_fetch: this thread's share of a ROWS x COLS block (src[r * ld + c], 0 past edges) -> registers
// sgm_put: registers -> threadgroup memory, row stride COLS + SGM_PAD
template <uint ROWS, uint COLS>
static inline void sgm_fetch(thread float* regs, device const float* src, uint ld,
                             uint rows, uint cols, uint tid) {
  static_assert(ROWS * COLS % SGM_THREADS == 0, "staged block must split evenly over threads");
  SGM_UNROLL for (uint q = 0; q < ROWS * COLS / SGM_THREADS; ++q) {
    const uint e = tid + q * SGM_THREADS, r = e / COLS, c = e % COLS;
    regs[q] = (r < rows && c < cols) ? src[ulong(r) * ld + c] : 0.0f;
  }
}
template <uint ROWS, uint COLS>
static inline void sgm_put(threadgroup float* dst, thread const float* regs, uint tid) {
  SGM_UNROLL for (uint q = 0; q < ROWS * COLS / SGM_THREADS; ++q) {
    const uint e = tid + q * SGM_THREADS, r = e / COLS, c = e % COLS;
    dst[r * (COLS + SGM_PAD) + c] = regs[q];
  }
}

template <bool AT, bool BT>
static inline void gemm_simdgroup_body(device const float* A, device const float* B,
                                       device float* C, constant GemmParams& p, uint3 group,
                                       uint tid, uint sg, uint lane, threadgroup float* As,
                                       threadgroup float* Bs, threadgroup float* scratch) {
  // staged: A is BM x BK (row stride A_LD), BK x BM if transposed; B is BK x BN, BN x BK if transposed
  constexpr uint A_LD = AT ? SGM_BM + SGM_PAD : SGM_BK + SGM_PAD;
  constexpr uint B_LD = BT ? SGM_BK + SGM_PAD : SGM_BN + SGM_PAD;
  const uint z = group.z;
  const uint row0 = group.y * SGM_BM, col0 = group.x * SGM_BN;
  A += p.ao + ulong(z) * p.ast;
  B += p.bo + ulong(z) * p.bst;
  C += ulong(z) * p.m * p.n;
  const uint mrem = p.m - row0, nrem = p.n - col0;
  const uint sr = (sg / SGM_GC) * (SGM_FM * 8), sc = (sg % SGM_GC) * (SGM_FN * 8);

  simdgroup_float8x8 acc[SGM_FM][SGM_FN];
  SGM_UNROLL for (uint i = 0; i < SGM_FM; ++i)
    SGM_UNROLL for (uint j = 0; j < SGM_FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  constexpr uint A_REGS = SGM_BM * SGM_BK / SGM_THREADS, B_REGS = SGM_BN * SGM_BK / SGM_THREADS;
  float ra[A_REGS], rb[B_REGS];
  auto fetch = [&](uint k0) {
    const uint krem = p.k - k0;
    if (AT) sgm_fetch<SGM_BK, SGM_BM>(ra, A + ulong(k0) * p.al + row0, p.al, krem, mrem, tid);
    else    sgm_fetch<SGM_BM, SGM_BK>(ra, A + ulong(row0) * p.al + k0, p.al, mrem, krem, tid);
    if (BT) sgm_fetch<SGM_BN, SGM_BK>(rb, B + ulong(col0) * p.bl + k0, p.bl, nrem, krem, tid);
    else    sgm_fetch<SGM_BK, SGM_BN>(rb, B + ulong(k0) * p.bl + col0, p.bl, krem, nrem, tid);
  };
  fetch(0);
  for (uint k0 = 0; k0 < p.k; k0 += SGM_BK) {
    if (AT) sgm_put<SGM_BK, SGM_BM>(As, ra, tid);
    else    sgm_put<SGM_BM, SGM_BK>(As, ra, tid);
    if (BT) sgm_put<SGM_BN, SGM_BK>(Bs, rb, tid);
    else    sgm_put<SGM_BK, SGM_BN>(Bs, rb, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + SGM_BK < p.k) fetch(k0 + SGM_BK);
    SGM_UNROLL for (uint kk = 0; kk < SGM_BK; kk += 8) {
      simdgroup_float8x8 a[SGM_FM], b[SGM_FN];
      SGM_UNROLL for (uint i = 0; i < SGM_FM; ++i) {
        const uint r = sr + 8 * i;
        if (AT) simdgroup_load(a[i], As + kk * A_LD + r, A_LD, ulong2(0), true);
        else    simdgroup_load(a[i], As + r * A_LD + kk, A_LD);
      }
      SGM_UNROLL for (uint j = 0; j < SGM_FN; ++j) {
        const uint c = sc + 8 * j;
        if (BT) simdgroup_load(b[j], Bs + c * B_LD + kk, B_LD, ulong2(0), true);
        else    simdgroup_load(b[j], Bs + kk * B_LD + c, B_LD);
      }
      SGM_UNROLL for (uint i = 0; i < SGM_FM; ++i)
        SGM_UNROLL for (uint j = 0; j < SGM_FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // fragment origins depend only on the simdgroup, so these branches are uniform
  SGM_UNROLL for (uint i = 0; i < SGM_FM; ++i) {
    const uint r = row0 + sr + 8 * i;
    SGM_UNROLL for (uint j = 0; j < SGM_FN; ++j) {
      const uint c = col0 + sc + 8 * j;
      if (r + 8 <= p.m && c + 8 <= p.n) {
        simdgroup_store(acc[i][j], C + ulong(r) * p.n + c, p.n);
      } else if (r < p.m && c < p.n) {
        simdgroup_store(acc[i][j], scratch, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
          const uint rr = r + e / 8, cc = c + e % 8;
          if (rr < p.m && cc < p.n) C[ulong(rr) * p.n + cc] = scratch[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

#define GEMM_SIMDGROUP(NAME, AT, BT)                                                       \
[[max_total_threads_per_threadgroup(SGM_THREADS)]]                                         \
kernel void NAME(device const float* A [[buffer(0)]],                                      \
                 device const float* B [[buffer(1)]],                                      \
                 device float* C [[buffer(2)]],                                            \
                 constant GemmParams& p [[buffer(3)]],                                     \
                 uint3 group [[threadgroup_position_in_grid]],                             \
                 uint tid [[thread_index_in_threadgroup]],                                 \
                 uint sg [[simdgroup_index_in_threadgroup]],                               \
                 uint lane [[thread_index_in_simdgroup]]) {                                \
  threadgroup float As[SGM_A_FLOATS];                                                      \
  threadgroup float Bs[SGM_B_FLOATS];                                                      \
  threadgroup float scratch[SGM_GR * SGM_GC][64];                                          \
  gemm_simdgroup_body<AT, BT>(A, B, C, p, group, tid, sg, lane, As, Bs, scratch[sg]);      \
}
GEMM_SIMDGROUP(gemm_simdgroup_nn, false, false)
GEMM_SIMDGROUP(gemm_simdgroup_nt, false, true)
GEMM_SIMDGROUP(gemm_simdgroup_tn, true, false)
GEMM_SIMDGROUP(gemm_simdgroup_tt, true, true)
#undef GEMM_SIMDGROUP
#undef SGM_UNROLL
)MSL"
