// single-query simt cache decode (NEEDLE_CACHE_DECODE=single), included inside needle::cuda
// one query per (batch, head): each warp takes its own strided 32-key chunks, one key per lane
// (q broadcast from smem), online softmax once per chunk, lanes own output dims for the values.
// the 4 warps' (max, sum, acc) merge in smem w/ the same stable lse math as CacheMergeKernel.
// split/O/LSE layout + empty-split semantics match AttentionQueryKernel, so the merge is unchanged;
// different summation order -> fp32 rounding-level diffs

namespace decode {

// load N consecutive elements from i; VEC needs N-element alignment (only picked when head dim == PAD)
template <int FORMAT, int N>
__device__ __forceinline__ void LoadRow(const attention::CacheView& x, size_t i, float* out) {
  if constexpr (FORMAT == 0) {
    const float* s = x.data + i;
    if constexpr (N % 4 == 0) {
      #pragma unroll
      for (int a = 0; a < N; a += 4) {
        const float4 t = *reinterpret_cast<const float4*>(s + a);
        out[a] = t.x; out[a+1] = t.y; out[a+2] = t.z; out[a+3] = t.w;
      }
    } else if constexpr (N == 2) {
      const float2 t = *reinterpret_cast<const float2*>(s);
      out[0] = t.x; out[1] = t.y;
    } else {
      out[0] = s[0];
    }
  } else {
    const uint16_t* s = x.packed + i;
    auto two = [](uint32_t w, float* o) {
      o[0] = attention::Unpack16(uint16_t(w & 0xFFFFu), FORMAT);
      o[1] = attention::Unpack16(uint16_t(w >> 16), FORMAT);
    };
    if constexpr (N % 8 == 0) {
      #pragma unroll
      for (int a = 0; a < N; a += 8) {
        const uint4 t = *reinterpret_cast<const uint4*>(s + a);
        two(t.x, out + a); two(t.y, out + a + 2); two(t.z, out + a + 4); two(t.w, out + a + 6);
      }
    } else if constexpr (N == 4) {
      const uint2 t = *reinterpret_cast<const uint2*>(s);
      two(t.x, out); two(t.y, out + 2);
    } else if constexpr (N == 2) {
      two(*reinterpret_cast<const uint32_t*>(s), out);
    } else {
      out[0] = attention::Unpack16(s[0], FORMAT);
    }
  }
}

// LoadRow split in two: NW raw 16-byte loads, then the conversion, so callers can issue every
// row's loads before using any. UnpackRow gives exactly LoadRow's values.
template <int FORMAT, int N>
struct RawWords { static constexpr int value = N*(FORMAT ? 2 : 4)/16; };

template <int FORMAT, int N>
__device__ __forceinline__ void LoadRaw(const attention::CacheView& x, size_t i,
    uint4 (&raw)[RawWords<FORMAT, N>::value]) {
  const uint4* s = FORMAT ? reinterpret_cast<const uint4*>(x.packed + i)
                          : reinterpret_cast<const uint4*>(x.data + i);
  #pragma unroll
  for (int w = 0; w < RawWords<FORMAT, N>::value; ++w) raw[w] = s[w];
}

template <int FORMAT, int N>
__device__ __forceinline__ void UnpackRow(const uint4 (&raw)[RawWords<FORMAT, N>::value], float* out) {
  #pragma unroll
  for (int w = 0; w < RawWords<FORMAT, N>::value; ++w) {
    const uint32_t word[4] = {raw[w].x, raw[w].y, raw[w].z, raw[w].w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (FORMAT == 0) {
        out[w*4 + j] = __uint_as_float(word[j]);
      } else {
        out[w*8 + 2*j] = attention::Unpack16(uint16_t(word[j] & 0xFFFFu), FORMAT);
        out[w*8 + 2*j + 1] = attention::Unpack16(uint16_t(word[j] >> 16), FORMAT);
      }
    }
  }
}

__device__ __forceinline__ float WarpMax(float x) {
  #pragma unroll
  for (int s = 16; s; s /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, s));
  return x;
}
__device__ __forceinline__ float WarpSum(float x) {
  #pragma unroll
  for (int s = 16; s; s /= 2) x += __shfl_xor_sync(0xffffffffu, x, s);
  return x;
}

}  // namespace decode

// VEC: head dim == PAD, rows 16-byte aligned, each lane owns REG contiguous dims.
// otherwise lanes own dims lane+32r w/ scalar loads + tails
template <int PAD, int FORMAT, bool VEC>
__global__ void __launch_bounds__(128) DecodeQueryKernel(attention::View q,
    attention::CacheView k, attention::CacheView v, float* out, float* stats,
    attention::Params p) {
  constexpr int WARPS = 4, REG = PAD / 32, KVEC = FORMAT ? 8 : 4;
  static_assert(PAD % 32 == 0 && PAD % KVEC == 0, "unsupported decode PAD");
  __shared__ float qs[PAD];
  __shared__ float merge_acc[WARPS][PAD];
  __shared__ float merge_max[WARPS], merge_sum[WARPS];
  const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
  const int bh = blockIdx.x, batch = bh / p.hq, head = bh % p.hq;
  const int kvhead = head / (p.hq / p.hkv);
  const int tk = k.kv_length(batch, p.tk), queries = k.query_length(batch, p.tq);
  const int span = (tk + p.splits - 1) / p.splits, begin = blockIdx.y*span;
  const int end = min(tk, begin + span);
  // tq == 1, so row = split*QRows + batch*hq + head
  const size_t row = size_t(blockIdx.y)*attention::QRows(p) + size_t(batch)*p.hq + head;
  for (int c = tid; c < PAD; c += WARPS*32)
    qs[c] = queries > 0 && c < p.d ? q.template get_typed<FORMAT>(batch, head, 0, c) : 0.0f;
  __syncthreads();

  float maximum = -CUDART_INF_F, normalizer = 0.0f, acc[REG];
  #pragma unroll
  for (int r = 0; r < REG; ++r) acc[r] = 0.0f;
  // causal mask can't drop anything for a single query at position tk-1
  if (queries > 0) {
    for (int chunk = begin + warp*32; chunk < end; chunk += WARPS*32) {
      const int key = chunk + lane;
      const bool live = key < end;
      float score = -CUDART_INF_F;
      if (live) {
        const size_t base = k.index(batch, kvhead, key, 0);
        float dot = 0.0f;
        if constexpr (VEC) {
          #pragma unroll
          for (int c = 0; c < PAD; c += KVEC) {
            float x[KVEC];
            decode::LoadRow<FORMAT, KVEC>(k, base + c, x);
            #pragma unroll
            for (int e = 0; e < KVEC; ++e) dot += qs[c + e]*x[e];
          }
        } else {
          for (int c = 0; c < p.d; ++c) dot += qs[c]*k.template get_typed<FORMAT>(batch, kvhead, key, c);
        }
        score = p.scale*dot;
      }
      // chunk < end so lane 0 is live -> chunk max is a real score (no -inf - -inf)
      const float next = fmaxf(maximum, decode::WarpMax(score));
      const float alpha = expf(maximum - next);
      const float weight = live ? expf(score - next) : 0.0f;
      normalizer = alpha*normalizer + decode::WarpSum(weight);
      #pragma unroll
      for (int r = 0; r < REG; ++r) acc[r] *= alpha;
      const int count = min(32, end - chunk);  // uniform across the warp
      #pragma unroll 4
      for (int j = 0; j < count; ++j) {
        const float w = __shfl_sync(0xffffffffu, weight, j);
        const size_t vrow = v.index(batch, kvhead, chunk + j, 0);
        if constexpr (VEC) {
          float x[REG];
          decode::LoadRow<FORMAT, REG>(v, vrow + size_t(lane)*REG, x);
          #pragma unroll
          for (int r = 0; r < REG; ++r) acc[r] += w*x[r];
        } else {
          #pragma unroll
          for (int r = 0; r < REG; ++r) {
            const int c = lane + r*32;
            if (c < p.d) acc[r] += w*v.template get_typed<FORMAT>(batch, kvhead, chunk + j, c);
          }
        }
      }
      maximum = next;
    }
  }

  if (!lane) { merge_max[warp] = maximum; merge_sum[warp] = normalizer; }
  #pragma unroll
  for (int r = 0; r < REG; ++r) merge_acc[warp][VEC ? lane*REG + r : lane + r*32] = acc[r];
  __syncthreads();
  float top = -CUDART_INF_F, total = 0.0f;
  #pragma unroll
  for (int w = 0; w < WARPS; ++w) top = fmaxf(top, merge_max[w]);
  if (isfinite(top)) {
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) total += merge_sum[w]*expf(merge_max[w] - top);
  }
  for (int c = tid; c < p.d; c += WARPS*32) {
    float sum = 0.0f;
    if (total > 0) {
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) sum += merge_acc[w][c]*expf(merge_max[w] - top);
    }
    out[row*p.d + c] = total > 0 ? sum/total : 0.0f;
  }
  if (!tid) stats[row] = total > 0 ? top + logf(total) : -CUDART_INF_F;
}

template <int PAD, int FORMAT>
void LaunchDecodeQuery(attention::View q, attention::CacheView k, attention::CacheView v,
    float* out, float* stats, attention::Params p) {
  const size_t blocks = size_t(p.batch)*p.hq;
  if (blocks > INT_MAX) throw std::invalid_argument("decode launch exceeds CUDA grid limit");
  const dim3 grid(unsigned(blocks), unsigned(p.splits)), block(32, 4);
  if (p.d == PAD) DecodeQueryKernel<PAD, FORMAT, true><<<grid, block, 0, NeedleStream()>>>(q, k, v, out, stats, p);
  else DecodeQueryKernel<PAD, FORMAT, false><<<grid, block, 0, NeedleStream()>>>(q, k, v, out, stats, p);
  CheckCuda(cudaGetLastError());
}

// row-group single-query decode (NEEDLE_CACHE_DECODE=rows; BATCHED = rows2, the default)
// G lanes read one row w/ 16-byte vectors (G=16 for bf16 at D=128), so a warp load covers
// R = 32/G adjacent rows; each group keeps U=8 rows in flight for keys and values.
// score = G-lane shuffle sum; one warp-wide max, each group accumulates its own rows' values +
// normalizer, summed across groups at the end. 8 warps/CTA (~80 regs/thread), same smem merge.
// needs head dim == PAD (16-byte rows); layout + empty-split results match DecodeQueryKernel,
// different summation order -> fp32 rounding-level diffs.
// BATCHED: clamp row indices into the split (end - 1 is always live) and issue all U key + U value
// loads before first use, instead of one DRAM round trip per row. dead rows get masked the same
// way, same math in the same order -> bit-identical to unbatched. costs 2*U*RawWords 16-byte regs.
template <int PAD, int FORMAT, bool BATCHED = false>
__global__ void __launch_bounds__(256) DecodeRowsKernel(attention::View q,
    attention::CacheView k, attention::CacheView v, float* out, float* stats,
    attention::Params p) {
  constexpr int BYTES = FORMAT ? 2 : 4;
  constexpr int G = PAD*BYTES/16 < 32 ? PAD*BYTES/16 : 32;   // lanes per row
  constexpr int V = PAD/G, R = 32/G, U = 8, WARPS = 8, CHUNK = R*U;
  static_assert(V == 4 || V == 8, "unsupported row-group decode PAD");
  __shared__ float merge_acc[WARPS][PAD];
  __shared__ float merge_max[WARPS], merge_sum[WARPS];
  const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
  const int group = lane / G, part = lane % G;
  const int bh = blockIdx.x, batch = bh / p.hq, head = bh % p.hq;
  const int kvhead = head / (p.hq / p.hkv);
  const int tk = k.kv_length(batch, p.tk), queries = k.query_length(batch, p.tq);
  const int span = (tk + p.splits - 1) / p.splits, begin = blockIdx.y*span;
  const int end = min(tk, begin + span);
  const size_t row = size_t(blockIdx.y)*attention::QRows(p) + size_t(batch)*p.hq + head;
  float qr[V], acc[V];
  #pragma unroll
  for (int e = 0; e < V; ++e) {
    qr[e] = queries > 0 ? q.template get_typed<FORMAT>(batch, head, 0, part*V + e) : 0.0f;
    acc[e] = 0.0f;
  }
  float maximum = -CUDART_INF_F, normalizer = 0.0f;   // normalizer: this group's rows only
  if (queries > 0) {
    constexpr int NW = decode::RawWords<FORMAT, V>::value;
    for (int base = begin + warp*CHUNK; base < end; base += WARPS*CHUNK) {
      float score[U];
      uint4 vraw[BATCHED ? U : 1][NW];   // batched: value rows loaded together with the keys
      if constexpr (BATCHED) {
        uint4 kraw[U][NW];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
          const int key = min(base + u*R + group, end - 1);   // dead rows load a live row
          decode::LoadRaw<FORMAT, V>(k, k.index(batch, kvhead, key, 0) + size_t(part)*V, kraw[u]);
          decode::LoadRaw<FORMAT, V>(v, v.index(batch, kvhead, key, 0) + size_t(part)*V, vraw[u]);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
          float x[V], dot = 0.0f;
          decode::UnpackRow<FORMAT, V>(kraw[u], x);
          #pragma unroll
          for (int e = 0; e < V; ++e) dot += qr[e]*x[e];
          score[u] = dot;   // dead rows get masked below
        }
      } else {
        #pragma unroll
        for (int u = 0; u < U; ++u) {
          const int key = base + u*R + group;
          float dot = 0.0f;
          if (key < end) {
            float x[V];
            decode::LoadRow<FORMAT, V>(k, k.index(batch, kvhead, key, 0) + size_t(part)*V, x);
            #pragma unroll
            for (int e = 0; e < V; ++e) dot += qr[e]*x[e];
          }
          score[u] = dot;
        }
      }
      float top = -CUDART_INF_F;
      #pragma unroll
      for (int u = 0; u < U; ++u) {
        #pragma unroll
        for (int s = G/2; s; s /= 2) score[u] += __shfl_xor_sync(0xffffffffu, score[u], s);
        score[u] = base + u*R + group < end ? p.scale*score[u] : -CUDART_INF_F;
        top = fmaxf(top, score[u]);
      }
      #pragma unroll
      for (int s = G; s < 32; s *= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, s));
      // key `base` (u=0, group 0) is live, so `top` is a real score
      const float next = fmaxf(maximum, top), alpha = expf(maximum - next);
      normalizer *= alpha;
      #pragma unroll
      for (int e = 0; e < V; ++e) acc[e] *= alpha;
      #pragma unroll
      for (int u = 0; u < U; ++u) {
        const int key = base + u*R + group;
        if (key < end) {
          const float w = expf(score[u] - next);
          float x[V];
          if constexpr (BATCHED) decode::UnpackRow<FORMAT, V>(vraw[u], x);
          else decode::LoadRow<FORMAT, V>(v, v.index(batch, kvhead, key, 0) + size_t(part)*V, x);
          normalizer += w;
          #pragma unroll
          for (int e = 0; e < V; ++e) acc[e] += w*x[e];
        }
      }
      maximum = next;
    }
  }
  // all groups share the warp max, so warp totals are plain sums over groups
  #pragma unroll
  for (int s = G; s < 32; s *= 2) {
    normalizer += __shfl_xor_sync(0xffffffffu, normalizer, s);
    #pragma unroll
    for (int e = 0; e < V; ++e) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], s);
  }
  if (!lane) { merge_max[warp] = maximum; merge_sum[warp] = normalizer; }
  if (!group) {
    #pragma unroll
    for (int e = 0; e < V; ++e) merge_acc[warp][part*V + e] = acc[e];
  }
  __syncthreads();
  float top = -CUDART_INF_F, total = 0.0f;
  #pragma unroll
  for (int w = 0; w < WARPS; ++w) top = fmaxf(top, merge_max[w]);
  if (isfinite(top)) {
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) total += merge_sum[w]*expf(merge_max[w] - top);
  }
  for (int c = tid; c < PAD; c += WARPS*32) {
    float sum = 0.0f;
    if (total > 0) {
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) sum += merge_acc[w][c]*expf(merge_max[w] - top);
    }
    out[row*PAD + c] = total > 0 ? sum/total : 0.0f;
  }
  if (!tid) stats[row] = total > 0 ? top + logf(total) : -CUDART_INF_F;
}

template <int PAD, int FORMAT, bool BATCHED>
void LaunchDecodeRows(attention::View q, attention::CacheView k, attention::CacheView v,
    float* out, float* stats, attention::Params p) {
  const size_t blocks = size_t(p.batch)*p.hq;
  if (blocks > INT_MAX) throw std::invalid_argument("decode launch exceeds CUDA grid limit");
  DecodeRowsKernel<PAD, FORMAT, BATCHED><<<dim3(unsigned(blocks), unsigned(p.splits)), dim3(32, 8), 0, NeedleStream()>>>(
      q, k, v, out, stats, p);
  CheckCuda(cudaGetLastError());
}

// row-group kernel ok: one query, non-quantized cache, head dim is a PAD
inline bool DecodeRowsEligible(int tq, bool quantized, int d) {
  return tq == 1 && !quantized && (d == 32 || d == 64 || d == 128 || d == 256);
}

template <int FORMAT, bool BATCHED>
void DispatchDecodeRowsFormat(attention::View q, attention::CacheView k, attention::CacheView v,
    float* out, float* stats, attention::Params p) {
  if (p.d == 32) LaunchDecodeRows<32, FORMAT, BATCHED>(q, k, v, out, stats, p);
  else if (p.d == 64) LaunchDecodeRows<64, FORMAT, BATCHED>(q, k, v, out, stats, p);
  else if (p.d == 128) LaunchDecodeRows<128, FORMAT, BATCHED>(q, k, v, out, stats, p);
  else LaunchDecodeRows<256, FORMAT, BATCHED>(q, k, v, out, stats, p);
}

template <bool BATCHED>
void DispatchDecodeRowsBatched(attention::View q, attention::CacheView k, attention::CacheView v,
    float* out, float* stats, attention::Params p) {
  if (q.format == 0) DispatchDecodeRowsFormat<0, BATCHED>(q, k, v, out, stats, p);
  else if (q.format == 1) DispatchDecodeRowsFormat<1, BATCHED>(q, k, v, out, stats, p);
  else DispatchDecodeRowsFormat<2, BATCHED>(q, k, v, out, stats, p);
}

// same preconditions as DispatchDecodeQuery, head dim must be 32/64/128/256.
// batched = rows2 variant (same bits, loads issued together)
void DispatchDecodeRows(attention::View q, attention::CacheView k, attention::CacheView v,
    float* out, float* stats, attention::Params p, bool batched = false) {
  if (!DecodeRowsEligible(p.tq, k.codes != nullptr, p.d) || q.format != k.format)
    throw std::invalid_argument("row-group decode preconditions not met");
  if (batched) DispatchDecodeRowsBatched<true>(q, k, v, out, stats, p);
  else DispatchDecodeRowsBatched<false>(q, k, v, out, stats, p);
}

template <int FORMAT>
void DispatchDecodeFormat(attention::View q, attention::CacheView k, attention::CacheView v,
    float* out, float* stats, attention::Params p) {
  if (p.d <= 32) LaunchDecodeQuery<32, FORMAT>(q, k, v, out, stats, p);
  else if (p.d <= 64) LaunchDecodeQuery<64, FORMAT>(q, k, v, out, stats, p);
  else if (p.d <= 128) LaunchDecodeQuery<128, FORMAT>(q, k, v, out, stats, p);
  else LaunchDecodeQuery<256, FORMAT>(q, k, v, out, stats, p);
}

// caller checks: tq == 1, non-quantized cache, q.format == cache storage format, head dim <= 256
void DispatchDecodeQuery(attention::View q, attention::CacheView k, attention::CacheView v,
    float* out, float* stats, attention::Params p) {
  if (p.tq != 1 || p.d > 256 || k.codes || q.format != k.format)
    throw std::invalid_argument("single-query decode preconditions not met");
  if (q.format == 0) DispatchDecodeFormat<0>(q, k, v, out, stats, p);
  else if (q.format == 1) DispatchDecodeFormat<1>(q, k, v, out, stats, p);
  else DispatchDecodeFormat<2>(q, k, v, out, stats, p);
}
