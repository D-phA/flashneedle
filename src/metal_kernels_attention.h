R"MSL(
// ---------------------------------------------------------------------------
// fused flash attention forward (fp32), writes O and row log-sum-exp.
// 128 threads = 32 query rows of one (batch, head); 4 lanes per query row, lane `sub` holds
// dims sub, sub+4, ... of q and the output in registers (DPT = dims per thread).
// k/v tiles of KT keys in threadgroup memory, shared by all 32 rows. per tile: scores via quad
// dot + 2 xor shuffles, tile max, rescale once, accumulate exp(s - max) * V (online softmax,
// no T x T matrix). causal is bottom-right aligned (j <= Tk - Tq + i); fully masked tiles skipped
// ---------------------------------------------------------------------------
constant constexpr uint FA_QUAD = 4, FA_ROWS = 32, FA_THREADS = 128;

template <uint DPT, uint KT>
static inline void flash_forward_body(device const float* Q, device const float* K,
                                      device const float* V, device float* O,
                                      device float* LSE, constant AttnParams& p,
                                      threadgroup float* Ks, threadgroup float* Vs,
                                      uint3 group, uint tid) {
  constexpr uint DPAD = DPT * FA_QUAD;
  const uint sub = tid % FA_QUAD;
  const uint first = group.x * FA_ROWS;
  const uint query = first + tid / FA_QUAD;
  const uint head = group.y, batch = group.z;
  const uint kvhead = head / (p.hq / p.hkv);
  const bool valid = query < p.tq;

  float q[DPT], acc[DPT];
  const ulong qbase = p.qo + ulong(batch) * p.qs[0] + ulong(head) * p.qs[1] + ulong(query) * p.qs[2];
  for (uint r = 0; r < DPT; ++r) {
    const uint c = sub + FA_QUAD * r;
    q[r] = (valid && c < p.d) ? Q[qbase + ulong(c) * p.qs[3]] : 0.0f;
    acc[r] = 0.0f;
  }

  float running_max = -INFINITY, normalizer = 0.0f;
  const uint shift = p.tk - p.tq;  // bottom-right causal alignment (Tq <= Tk is enforced)
  const uint last = min(p.tq, first + FA_ROWS);
  const uint limit = p.causal ? min(p.tk, shift + last) : p.tk;
  const ulong kbase = p.ko + ulong(batch) * p.ks[0] + ulong(kvhead) * p.ks[1];
  const ulong vbase = p.vo + ulong(batch) * p.vs[0] + ulong(kvhead) * p.vs[1];

  for (uint start = 0; start < limit; start += KT) {
    const uint count = min(KT, limit - start);
    // cooperative zero-padded tile load, all threads (incl. tail rows) help
    for (uint e = tid; e < KT * DPAD; e += FA_THREADS) {
      const uint j = e / DPAD, c = e % DPAD;
      const bool inside = j < count && c < p.d;
      const ulong key = start + j;
      Ks[e] = inside ? K[kbase + key * p.ks[2] + ulong(c) * p.ks[3]] : 0.0f;
      Vs[e] = inside ? V[vbase + key * p.vs[2] + ulong(c) * p.vs[3]] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s[KT];
    float tile_max = -INFINITY;
    for (uint j = 0; j < KT; ++j) {
      float dot = 0.0f;
      for (uint r = 0; r < DPT; ++r) dot = fma(q[r], Ks[j * DPAD + sub + FA_QUAD * r], dot);
      dot += simd_shuffle_xor(dot, ushort(1));
      dot += simd_shuffle_xor(dot, ushort(2));
      const uint key = start + j;
      const bool visible = j < count && (p.causal == 0 || key <= shift + query);
      s[j] = visible ? p.scale * dot : -INFINITY;
      tile_max = max(tile_max, s[j]);
    }

    const float next_max = max(running_max, tile_max);
    if (next_max != -INFINITY) {
      const float alpha = exp(running_max - next_max);  // 0 on the first visible tile
      normalizer *= alpha;
      for (uint r = 0; r < DPT; ++r) acc[r] *= alpha;
      for (uint j = 0; j < KT; ++j) {
        const float w = exp(s[j] - next_max);  // masked keys contribute exp(-inf) = 0
        normalizer += w;
        for (uint r = 0; r < DPT; ++r) acc[r] = fma(w, Vs[j * DPAD + sub + FA_QUAD * r], acc[r]);
      }
      running_max = next_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid) {
    const ulong row = (ulong(batch) * p.hq + head) * p.tq + query;
    for (uint r = 0; r < DPT; ++r) {
      const uint c = sub + FA_QUAD * r;
      if (c < p.d) O[row * p.d + c] = normalizer > 0.0f ? acc[r] / normalizer : 0.0f;
    }
    if (sub == 0) LSE[row] = normalizer > 0.0f ? running_max + log(normalizer) : -INFINITY;
  }
}

// one entry point per head-dim bucket; k/v tiles stay <= 16 KB of the 32 KB threadgroup limit
#define FLASH_FORWARD(NAME, DPT, KT)                                                   \
[[max_total_threads_per_threadgroup(128)]]                                             \
kernel void NAME(device const float* Q [[buffer(0)]],                                  \
                 device const float* K [[buffer(1)]],                                  \
                 device const float* V [[buffer(2)]],                                  \
                 device float* O [[buffer(3)]],                                        \
                 device float* LSE [[buffer(4)]],                                      \
                 constant AttnParams& p [[buffer(5)]],                                 \
                 uint3 group [[threadgroup_position_in_grid]],                         \
                 uint tid [[thread_index_in_threadgroup]]) {                           \
  threadgroup float Ks[KT * DPT * FA_QUAD];                                            \
  threadgroup float Vs[KT * DPT * FA_QUAD];                                            \
  flash_forward_body<DPT, KT>(Q, K, V, O, LSE, p, Ks, Vs, group, tid);                 \
}
FLASH_FORWARD(flash_forward_d16, 4, 32)
FLASH_FORWARD(flash_forward_d32, 8, 32)
FLASH_FORWARD(flash_forward_d64, 16, 32)
FLASH_FORWARD(flash_forward_d128, 32, 16)
FLASH_FORWARD(flash_forward_d256, 64, 8)
#undef FLASH_FORWARD

// ---------------------------------------------------------------------------
// simdgroup_matrix attention forward on packed fp16/bf16 q/k/v (kernel="wmma"), metal's
// version of attention_wmma.cuh. inputs are the compact [B,H,T,D] copies from pack16_view_packed.
// S = Q K^T and O += P V use 8x8 half/bfloat operands with fp32 accumulators; P is rounded
// to 16-bit before PV (same as cuda wmma).
// NSG simdgroups per threadgroup, each owns RS query rows with q fragments + RS x DP output
// in registers; k/v tiles (zero padded to DP) shared in threadgroup memory.
// softmax: fp32 score tile to per-simdgroup scratch, 32/RS lanes per row do scale + causal
// mask + running max/sum, write P. output rescale is O <- diag(alpha) O as one 8x8 matmul per
// block (skipped if alpha == 1), so we never depend on the fragment-to-lane layout.
// causal: unseen tiles never loaded, last query block issued first.
// note: diag(alpha) mixes rows with zero weights, so inf/nan in one row can nan its 8-row block
// ---------------------------------------------------------------------------
#include <metal_simdgroup_matrix>

template <typename T, uint DP, uint RS, uint NSG, uint KT>
static inline void attn_mma_body(device const T* Q, device const T* K, device const T* V,
                                 device float* O, device float* LSE, constant AttnParams& p,
                                 threadgroup T* Ks, threadgroup T* Vs, threadgroup float* Ss,
                                 threadgroup float* Dg, uint3 group, uint sg, uint lane) {
  constexpr uint RB = RS / 8, CB = DP / 8, KB = KT / 8;
  constexpr uint ROWS = RS * NSG, THREADS = NSG * 32;
  constexpr uint KST = DP + 8, SST = KT + 4, PST = KT + 8;  // padded strides (banks)
  constexpr uint LPR = 32 / RS, CPL = KT / LPR;             // lanes per row, cols per lane
  static_assert(RS % 8 == 0 && KT % 8 == 0 && DP % KT == 0 && 32 % RS == 0 && PST <= 2 * SST, "tile shape");

  const uint tid = sg * 32 + lane;
  const uint blocks = (p.tq + ROWS - 1) / ROWS;
  const uint first = (blocks - 1 - group.x) * ROWS;  // heavy causal blocks first
  const uint head = group.y, batch = group.z;
  const uint kvhead = head / (p.hq / p.hkv);
  const uint d = p.d, tq = p.tq, tk = p.tk;
  const uint sg_first = first + sg * RS;
  // this lane's softmax row (r) and column chunk (part)
  const uint r = lane % RS, part = lane / RS;
  const uint query = sg_first + r;
  const bool valid = query < tq;

  // per-simdgroup scratch: fp32 score tile, aliased by the 16-bit P tile (written after all
  // scores are read), plus the 8x8 diag blocks
  Ss += sg * RS * SST;
  threadgroup T* Ps = reinterpret_cast<threadgroup T*>(Ss);
  Dg += sg * RB * 64;
  for (uint e = lane; e < RB * 64; e += 32) Dg[e] = 0.0f;

  // q fragments -> registers via this simdgroup's P scratch (zero padded)
  const ulong qbase = (ulong(batch) * p.hq + head) * tq * d;
  simdgroup_matrix<T, 8, 8> qf[RB][CB];
  for (uint c0 = 0; c0 < DP; c0 += KT) {
    for (uint e = lane; e < RS * KT; e += 32) {
      const uint row = sg_first + e / KT, c = c0 + e % KT;
      Ps[(e / KT) * PST + e % KT] = (row < tq && c < d) ? Q[qbase + ulong(row) * d + c] : T(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rb = 0; rb < RB; ++rb)
      for (uint cc = 0; cc < KB; ++cc)
        simdgroup_load(qf[rb][c0 / 8 + cc], Ps + rb * 8 * PST + cc * 8, PST);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_float8x8 o[RB][CB];
  for (uint rb = 0; rb < RB; ++rb)
    for (uint c = 0; c < CB; ++c) o[rb][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  float running_max = -INFINITY, normalizer = 0.0f;

  const uint shift = tk - tq;  // bottom-right causal alignment (Tq <= Tk is enforced)
  const uint limit = p.causal ? min(tk, shift + min(tq, first + ROWS)) : tk;
  const uint sg_limit = sg_first >= tq ? 0u : p.causal ? min(tk, shift + min(tq, sg_first + RS)) : tk;
  const ulong kvbase = (ulong(batch) * p.hkv + kvhead) * tk * d;

  for (uint start = 0; start < limit; start += KT) {
    // cooperative zero-padded k/v tile load (idle simdgroups help too)
    if (d == DP) {
      typedef vec<T, 4> T4;
      for (uint e = tid; e < KT * DP / 4; e += THREADS) {
        const uint j = (e * 4) / DP, c = (e * 4) % DP;
        const bool inside = start + j < tk;
        const ulong at = kvbase + ulong(start + j) * DP + c;
        *(threadgroup T4*)(Ks + j * KST + c) = inside ? *(device const T4*)(K + at) : T4(T(0.0f));
        *(threadgroup T4*)(Vs + j * KST + c) = inside ? *(device const T4*)(V + at) : T4(T(0.0f));
      }
    } else {
      for (uint e = tid; e < KT * DP; e += THREADS) {
        const uint j = e / DP, c = e % DP;
        const bool inside = start + j < tk && c < d;
        const ulong at = kvbase + ulong(start + j) * d + c;
        Ks[j * KST + c] = inside ? K[at] : T(0.0f);
        Vs[j * KST + c] = inside ? V[at] : T(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (start < sg_limit) {  // uniform per simdgroup
      // S = Q K^T, fp32 accumulate, K loaded transposed
      simdgroup_float8x8 s[RB][KB];
      for (uint rb = 0; rb < RB; ++rb)
        for (uint kb = 0; kb < KB; ++kb) s[rb][kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint c = 0; c < CB; ++c) {
        for (uint kb = 0; kb < KB; ++kb) {
          simdgroup_matrix<T, 8, 8> kf;
          simdgroup_load(kf, Ks + kb * 8 * KST + c * 8, KST, ulong2(0, 0), true);
          for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate(s[rb][kb], qf[rb][c], kf, s[rb][kb]);
        }
      }
      for (uint rb = 0; rb < RB; ++rb)
        for (uint kb = 0; kb < KB; ++kb) simdgroup_store(s[rb][kb], Ss + rb * 8 * SST + kb * 8, SST);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      // online softmax: LPR lanes per row, CPL cols each
      float x[CPL];
      float tile_max = -INFINITY;
      for (uint t = 0; t < CPL; ++t) {
        const uint j = part * CPL + t, key = start + j;
        const bool visible = valid && key < tk && (p.causal == 0 || key <= shift + query);
        x[t] = visible ? p.scale * Ss[r * SST + j] : -INFINITY;
        tile_max = max(tile_max, x[t]);
      }
      for (uint offset = RS; offset < 32; offset <<= 1)
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(offset)));
      simdgroup_barrier(mem_flags::mem_threadgroup);  // all scores read before P overwrites them
      const float next_max = max(running_max, tile_max);
      const bool any = next_max != -INFINITY;
      // alpha = 0 on a row's first visible tile, 1 while it has seen no key (O = 0)
      const float alpha = any ? exp(running_max - next_max) : 1.0f;
      float sum = 0.0f;
      for (uint t = 0; t < CPL; ++t) {
        const float w = any ? exp(x[t] - next_max) : 0.0f;  // masked: exp(-inf) = 0
        sum += w;
        Ps[r * PST + part * CPL + t] = T(w);
      }
      for (uint offset = RS; offset < 32; offset <<= 1) sum += simd_shuffle_xor(sum, ushort(offset));
      normalizer = normalizer * alpha + sum;
      running_max = next_max;
      if (part == 0) Dg[(r / 8) * 64 + (r % 8) * 9] = alpha;
      const bool rescale = !simd_all(alpha == 1.0f);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (rescale) {  // O <- diag(alpha) O, one FP32 8x8 product per block
        for (uint rb = 0; rb < RB; ++rb) {
          simdgroup_float8x8 a;
          simdgroup_load(a, Dg + rb * 64, 8);
          for (uint c = 0; c < CB; ++c) {
            const simdgroup_float8x8 previous = o[rb][c];
            simdgroup_multiply(o[rb][c], a, previous);
          }
        }
      }
      // O += P V (P in 16-bit, fp32 accumulate)
      simdgroup_matrix<T, 8, 8> pf[RB][KB];
      for (uint rb = 0; rb < RB; ++rb)
        for (uint kb = 0; kb < KB; ++kb) simdgroup_load(pf[rb][kb], Ps + rb * 8 * PST + kb * 8, PST);
      for (uint c = 0; c < CB; ++c) {
        for (uint kb = 0; kb < KB; ++kb) {
          simdgroup_matrix<T, 8, 8> vf;
          simdgroup_load(vf, Vs + kb * 8 * KST + c * 8, KST);
          for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate(o[rb][c], pf[rb][kb], vf, o[rb][c]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // epilogue: stage KT output cols at a time, each lane writes O / l
  const ulong obase = (ulong(batch) * p.hq + head) * tq;
  if (part == 0) Dg[(r / 8) * 64 + (r % 8) * 9] = normalizer;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c0 = 0; c0 < CB; c0 += KB) {
    for (uint rb = 0; rb < RB; ++rb)
      for (uint kb = 0; kb < KB; ++kb) simdgroup_store(o[rb][c0 + kb], Ss + rb * 8 * SST + kb * 8, SST);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < RS * KT; e += 32) {
      const uint row = e / KT, c = c0 * 8 + e % KT, q = sg_first + row;
      const float l = Dg[(row / 8) * 64 + (row % 8) * 9];
      if (q < tq && c < d) O[(obase + q) * d + c] = l > 0.0f ? Ss[row * SST + e % KT] / l : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (valid && part == 0)
    LSE[obase + query] = normalizer > 0.0f ? running_max + log(normalizer) : -INFINITY;
}

// one entry point per (type, padded head dim DP), D zero padded to DP.
// threadgroup mem = 2*KT*(DP+8)*2 + NSG*RS*((KT+4)*4 + 32) bytes, kept <= 16 KB because the
// debug layer counts it twice against 32 KB and MTL_SHADER_VALIDATION runs must still launch
#define ATTN_MMA(NAME, T, DP, RS, NSG, KT)                                             \
[[max_total_threads_per_threadgroup(NSG * 32)]]                                        \
kernel void NAME(device const T* Q [[buffer(0)]],                                      \
                 device const T* K [[buffer(1)]],                                      \
                 device const T* V [[buffer(2)]],                                      \
                 device float* O [[buffer(3)]],                                        \
                 device float* LSE [[buffer(4)]],                                      \
                 constant AttnParams& p [[buffer(5)]],                                 \
                 uint3 group [[threadgroup_position_in_grid]],                         \
                 uint sg [[simdgroup_index_in_threadgroup]],                           \
                 uint lane [[thread_index_in_simdgroup]]) {                            \
  threadgroup T Ks[KT * (DP + 8)];                                                     \
  threadgroup T Vs[KT * (DP + 8)];                                                     \
  threadgroup float Ss[NSG * RS * (KT + 4)];                                           \
  threadgroup float Dg[NSG * RS * 8];                                                  \
  attn_mma_body<T, DP, RS, NSG, KT>(Q, K, V, O, LSE, p, Ks, Vs, Ss, Dg, group, sg, lane); \
}
// (DP, RS, NSG, KT) per bucket; host table in the .mm must use RS * NSG rows, NSG * 32 threads
#define ATTN_MMA_BUCKETS(SUFFIX, T)                                                    \
  ATTN_MMA(attn_mma_##SUFFIX##_d32, T, 32, 16, 4, 32)                                  \
  ATTN_MMA(attn_mma_##SUFFIX##_d64, T, 64, 16, 4, 16)                                  \
  ATTN_MMA(attn_mma_##SUFFIX##_d128, T, 128, 8, 8, 16)
ATTN_MMA_BUCKETS(f16, half)
#if __METAL_VERSION__ >= 310
ATTN_MMA_BUCKETS(bf16, bfloat)  // bfloat and simdgroup_bfloat8x8 need MSL 3.1
#endif
#undef ATTN_MMA_BUCKETS
#undef ATTN_MMA

// ---------------------------------------------------------------------------
// flash attention backward (fp32), recomputes P from the saved lse. two deterministic passes, no atomics:
//   1. query-major: delta_i = dO_i . O_i, then dQ_i = scale * sum_j P_ij (dP_ij - delta_i) K_j
//   2. key-major:   dV_j = sum_i P_ij dO_i,  dK_j = scale * sum_i P_ij (dP_ij - delta_i) Q_i
// P_ij = exp(scale * Q_i.K_j - lse_i), dP_ij = dO_i . V_j. pass 2 sums over every query head
// of a gqa group. same 4-lanes-per-row layout as the forward
// ---------------------------------------------------------------------------
static inline float quad_sum(float x) {
  x += simd_shuffle_xor(x, ushort(1));
  return x + simd_shuffle_xor(x, ushort(2));
}

template <uint DPT, uint KT>
static inline void flash_backward_dq_body(device const float* Q, device const float* K,
    device const float* V, device const float* O, device const float* LSE,
    device const float* G, device float* DQ, device float* DELTA, constant AttnParams& p,
    threadgroup float* Ks, threadgroup float* Vs, uint3 group, uint tid) {
  constexpr uint DPAD = DPT * FA_QUAD;
  const uint sub = tid % FA_QUAD;
  const uint first = group.x * FA_ROWS;
  const uint query = first + tid / FA_QUAD;
  const uint head = group.y, batch = group.z;
  const uint kvhead = head / (p.hq / p.hkv);
  const bool valid = query < p.tq;
  const ulong row = (ulong(batch) * p.hq + head) * p.tq + query;

  float q[DPT], g[DPT], dq[DPT];
  float delta = 0.0f;
  const ulong qbase = p.qo + ulong(batch) * p.qs[0] + ulong(head) * p.qs[1] + ulong(query) * p.qs[2];
  const ulong gbase = p.go + ulong(batch) * p.gs[0] + ulong(head) * p.gs[1] + ulong(query) * p.gs[2];
  for (uint r = 0; r < DPT; ++r) {
    const uint c = sub + FA_QUAD * r;
    const bool inside = valid && c < p.d;
    q[r] = inside ? Q[qbase + ulong(c) * p.qs[3]] : 0.0f;
    g[r] = inside ? G[gbase + ulong(c) * p.gs[3]] : 0.0f;
    if (inside) delta = fma(g[r], O[row * p.d + c], delta);
    dq[r] = 0.0f;
  }
  delta = quad_sum(delta);
  const float lse = valid ? LSE[row] : 0.0f;
  if (valid && sub == 0) DELTA[row] = delta;

  const uint shift = p.tk - p.tq;
  const uint last = min(p.tq, first + FA_ROWS);
  const uint limit = p.causal ? min(p.tk, shift + last) : p.tk;
  const ulong kbase = p.ko + ulong(batch) * p.ks[0] + ulong(kvhead) * p.ks[1];
  const ulong vbase = p.vo + ulong(batch) * p.vs[0] + ulong(kvhead) * p.vs[1];
  for (uint start = 0; start < limit; start += KT) {
    const uint count = min(KT, limit - start);
    for (uint e = tid; e < KT * DPAD; e += FA_THREADS) {
      const uint j = e / DPAD, c = e % DPAD;
      const bool inside = j < count && c < p.d;
      const ulong key = start + j;
      Ks[e] = inside ? K[kbase + key * p.ks[2] + ulong(c) * p.ks[3]] : 0.0f;
      Vs[e] = inside ? V[vbase + key * p.vs[2] + ulong(c) * p.vs[3]] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < KT; ++j) {
      float dot = 0.0f, dp = 0.0f;
      for (uint r = 0; r < DPT; ++r) {
        dot = fma(q[r], Ks[j * DPAD + sub + FA_QUAD * r], dot);
        dp = fma(g[r], Vs[j * DPAD + sub + FA_QUAD * r], dp);
      }
      dot = quad_sum(dot);
      dp = quad_sum(dp);
      const bool visible = valid && j < count && (p.causal == 0 || start + j <= shift + query);
      const float prob = visible ? exp(p.scale * dot - lse) : 0.0f;
      const float ds = p.scale * prob * (dp - delta);
      for (uint r = 0; r < DPT; ++r) dq[r] = fma(ds, Ks[j * DPAD + sub + FA_QUAD * r], dq[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (valid) {
    for (uint r = 0; r < DPT; ++r) {
      const uint c = sub + FA_QUAD * r;
      if (c < p.d) DQ[row * p.d + c] = dq[r];
    }
  }
}

template <uint DPT, uint QT>
static inline void flash_backward_dkv_body(device const float* Q, device const float* K,
    device const float* V, device const float* LSE, device const float* DELTA,
    device const float* G, device float* DK, device float* DV, constant AttnParams& p,
    threadgroup float* Qs, threadgroup float* Gs, threadgroup float* Ls, threadgroup float* Ds,
    uint3 group, uint tid) {
  constexpr uint DPAD = DPT * FA_QUAD;
  const uint sub = tid % FA_QUAD;
  const uint first = group.x * FA_ROWS;
  const uint key = first + tid / FA_QUAD;
  const uint kvhead = group.y, batch = group.z;
  const bool valid = key < p.tk;

  float k[DPT], v[DPT], dk[DPT], dv[DPT];
  const ulong kbase = p.ko + ulong(batch) * p.ks[0] + ulong(kvhead) * p.ks[1] + ulong(key) * p.ks[2];
  const ulong vbase = p.vo + ulong(batch) * p.vs[0] + ulong(kvhead) * p.vs[1] + ulong(key) * p.vs[2];
  for (uint r = 0; r < DPT; ++r) {
    const uint c = sub + FA_QUAD * r;
    const bool inside = valid && c < p.d;
    k[r] = inside ? K[kbase + ulong(c) * p.ks[3]] : 0.0f;
    v[r] = inside ? V[vbase + ulong(c) * p.vs[3]] : 0.0f;
    dk[r] = dv[r] = 0.0f;
  }

  const uint shift = p.tk - p.tq;
  // query i sees key j iff j <= shift + i, so the first useful query is first - shift
  const uint earliest = (p.causal && first > shift) ? first - shift : 0;
  const uint group_size = p.hq / p.hkv;
  for (uint head = kvhead * group_size; head < (kvhead + 1) * group_size; ++head) {
    const ulong qbase = p.qo + ulong(batch) * p.qs[0] + ulong(head) * p.qs[1];
    const ulong gbase = p.go + ulong(batch) * p.gs[0] + ulong(head) * p.gs[1];
    const ulong rowbase = (ulong(batch) * p.hq + head) * p.tq;
    for (uint start = earliest; start < p.tq; start += QT) {
      const uint count = min(QT, p.tq - start);
      for (uint e = tid; e < QT * DPAD; e += FA_THREADS) {
        const uint j = e / DPAD, c = e % DPAD;
        const bool inside = j < count && c < p.d;
        const ulong query = start + j;
        Qs[e] = inside ? Q[qbase + query * p.qs[2] + ulong(c) * p.qs[3]] : 0.0f;
        Gs[e] = inside ? G[gbase + query * p.gs[2] + ulong(c) * p.gs[3]] : 0.0f;
      }
      if (tid < QT) {
        Ls[tid] = tid < count ? LSE[rowbase + start + tid] : 0.0f;
        Ds[tid] = tid < count ? DELTA[rowbase + start + tid] : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = 0; j < QT; ++j) {
        float dot = 0.0f, dp = 0.0f;
        for (uint r = 0; r < DPT; ++r) {
          dot = fma(k[r], Qs[j * DPAD + sub + FA_QUAD * r], dot);
          dp = fma(v[r], Gs[j * DPAD + sub + FA_QUAD * r], dp);
        }
        dot = quad_sum(dot);
        dp = quad_sum(dp);
        const bool visible = valid && j < count && (p.causal == 0 || key <= shift + start + j);
        const float prob = visible ? exp(p.scale * dot - Ls[j]) : 0.0f;
        const float ds = p.scale * prob * (dp - Ds[j]);
        for (uint r = 0; r < DPT; ++r) {
          dk[r] = fma(ds, Qs[j * DPAD + sub + FA_QUAD * r], dk[r]);
          dv[r] = fma(prob, Gs[j * DPAD + sub + FA_QUAD * r], dv[r]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (valid) {
    const ulong row = ((ulong(batch) * p.hkv + kvhead) * p.tk + key) * p.d;
    for (uint r = 0; r < DPT; ++r) {
      const uint c = sub + FA_QUAD * r;
      if (c < p.d) { DK[row + c] = dk[r]; DV[row + c] = dv[r]; }
    }
  }
}

#define FLASH_BACKWARD(SUFFIX, DPT, KT, QT)                                                \
[[max_total_threads_per_threadgroup(128)]]                                             \
kernel void flash_backward_dq_##SUFFIX(device const float* Q [[buffer(0)]],            \
    device const float* K [[buffer(1)]], device const float* V [[buffer(2)]],          \
    device const float* O [[buffer(3)]], device const float* LSE [[buffer(4)]],        \
    device const float* G [[buffer(5)]], device float* DQ [[buffer(6)]],               \
    device float* DELTA [[buffer(7)]], constant AttnParams& p [[buffer(8)]],           \
    uint3 group [[threadgroup_position_in_grid]],                                      \
    uint tid [[thread_index_in_threadgroup]]) {                                        \
  threadgroup float Ks[KT * DPT * FA_QUAD];                                            \
  threadgroup float Vs[KT * DPT * FA_QUAD];                                            \
  flash_backward_dq_body<DPT, KT>(Q, K, V, O, LSE, G, DQ, DELTA, p, Ks, Vs, group, tid); \
}                                                                                      \
[[max_total_threads_per_threadgroup(128)]]                                             \
kernel void flash_backward_dkv_##SUFFIX(device const float* Q [[buffer(0)]],           \
    device const float* K [[buffer(1)]], device const float* V [[buffer(2)]],          \
    device const float* LSE [[buffer(3)]], device const float* DELTA [[buffer(4)]],    \
    device const float* G [[buffer(5)]], device float* DK [[buffer(6)]],               \
    device float* DV [[buffer(7)]], constant AttnParams& p [[buffer(8)]],              \
    uint3 group [[threadgroup_position_in_grid]],                                      \
    uint tid [[thread_index_in_threadgroup]]) {                                        \
  threadgroup float Qs[QT * DPT * FA_QUAD];                                            \
  threadgroup float Gs[QT * DPT * FA_QUAD];                                            \
  threadgroup float Ls[QT];                                                            \
  threadgroup float Ds[QT];                                                            \
  flash_backward_dkv_body<DPT, QT>(Q, K, V, LSE, DELTA, G, DK, DV, p, Qs, Gs, Ls, Ds,  \
                                   group, tid);                                        \
}
// last arg: dK/dV query-tile length, largest under the 32 KB threadgroup limit (31/15/7 at D=64/128/256)
FLASH_BACKWARD(d16, 4, 32, 32)
FLASH_BACKWARD(d32, 8, 32, 32)
FLASH_BACKWARD(d64, 16, 32, 31)
FLASH_BACKWARD(d128, 32, 16, 15)
FLASH_BACKWARD(d256, 64, 8, 7)
#undef FLASH_BACKWARD
)MSL"
