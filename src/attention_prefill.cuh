// tiled simt prompt attention for the kv cache (NEEDLE_CACHE_PREFILL=tiled, the default)
// included inside needle::cuda after attention_decode.cuh
// flashattention-2 forward loop as two register-tiled fp32 products:
// - 256-thread CTA owns BR=64 query rows of one (batch, head) + one key split; thread (ty, tx)
//   of a 16x16 grid holds a 4x4 block of the 64x64 score tile and 4 rows x PAD/16 cols of O
// - S = Q K^T over the head dim in 16-wide chunks staged in smem (2 x 16-byte loads + 16 FMAs)
// - online softmax: row max/sum via xor shuffles over the row's 16 threads (half-warp),
//   output rescaled once per tile
// - P -> smem, then O += P V over 16-key chunks
// all fp32, P never rounded, only summation order differs from the simt baseline. splits,
// causal alignment and O/LSE layout match it, so CacheMergeKernel is unchanged.

namespace prefill {
constexpr int BR = 64, BC = 64, DK = 16, VK = 16, THREADS = 256, PADDED = BC + 4;
}

inline bool PrefillTilesEligible(bool quantized, int d) { return !quantized && d <= 128; }

template <int FORMAT>
__device__ __forceinline__ float PrefillLoad(const attention::CacheView& x, size_t i) {
  if constexpr (FORMAT == 0) return x.data[i];
  else return attention::Unpack16(x.packed[i], FORMAT);
}

template <int FORMAT>
__device__ __forceinline__ float PrefillLoadQ(const attention::View& q, size_t i) {
  if constexpr (FORMAT == 0) return q.data[i];
  else return attention::Unpack16(q.packed[i], FORMAT);
}

template <int PAD, int FORMAT>
__global__ void __launch_bounds__(prefill::THREADS)
PrefillTileKernel(attention::View q, attention::CacheView k, attention::CacheView v,
                  float* out, float* stats, attention::Params p) {
  using namespace prefill;
  constexpr int GROUPS = PAD / 64;          // output columns g*64 + tx*4 + i, i < 4
  __shared__ __align__(16) float qs[DK][PADDED];
  __shared__ __align__(16) float ks[DK][PADDED];
  __shared__ __align__(16) float ps[BR][PADDED];
  __shared__ __align__(16) float vs[VK][PAD];
  __shared__ size_t base[BC];               // element index of each staged key row, d = 0

  const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
  const int tiles = (p.tq + BR - 1) / BR;
  const int bh = blockIdx.x / tiles, first = (blockIdx.x % tiles) * BR;
  const int batch = bh / p.hq, head = bh % p.hq, kvhead = head / (p.hq / p.hkv);
  const int tk = k.kv_length(batch, p.tk), tq = k.query_length(batch, p.tq);
  const int span = (tk + p.splits - 1) / p.splits, begin = blockIdx.y * span;
  const int end = min(tk, begin + span);
  // last valid row of this tile + the keys any of its rows may see
  const int last = min(first + BR, tq) - 1;
  const int limit = last < first ? begin : min(end, p.causal ? tk - tq + last + 1 : tk);

  // each thread stages Q/K elements (row tid/16 + 16*i, col tid%16) of every chunk
  const int lrow = tid / 16, lcol = tid % 16;
  size_t qbase[4];
  bool qvalid[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = first + lrow + 16 * i;
    qvalid[i] = row < tq;
    qbase[i] = qvalid[i] ? q.index(batch, head, row, 0) : 0;
  }

  float o[4][GROUPS * 4], m[4], l[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    m[r] = -CUDART_INF_F; l[r] = 0.0f;
    #pragma unroll
    for (int c = 0; c < GROUPS * 4; ++c) o[r][c] = 0.0f;
  }

  for (int start = begin; start < limit; start += BC) {
    const int count = min(BC, limit - start);
    if (tid < BC) base[tid] = tid < count ? k.index(batch, kvhead, start + tid, 0) : 0;
    __syncthreads();

    float s[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
      #pragma unroll
      for (int c = 0; c < 4; ++c) s[r][c] = 0.0f;
    for (int d0 = 0; d0 < PAD; d0 += DK) {
      const int d = d0 + lcol;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = lrow + 16 * i;
        qs[lcol][row] = qvalid[i] && d < p.d ? PrefillLoadQ<FORMAT>(q, qbase[i] + size_t(d) * q.s3) : 0.0f;
        ks[lcol][row] = row < count && d < p.d ? PrefillLoad<FORMAT>(k, base[row] + d) : 0.0f;
      }
      __syncthreads();
      #pragma unroll
      for (int dd = 0; dd < DK; ++dd) {
        const float4 a = *reinterpret_cast<const float4*>(&qs[dd][ty * 4]);
        const float4 b = *reinterpret_cast<const float4*>(&ks[dd][tx * 4]);
        const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int r = 0; r < 4; ++r)
          #pragma unroll
          for (int c = 0; c < 4; ++c) s[r][c] = fmaf(av[r], bv[c], s[r][c]);
      }
      __syncthreads();
    }

    // mask, scale + online softmax update for this thread's 4 rows
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = first + ty * 4 + r;
      float top = -CUDART_INF_F;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int key = start + tx * 4 + c;
        const bool allowed = tx * 4 + c < count && row < tq && (!p.causal || key <= tk - tq + row);
        s[r][c] = allowed ? p.scale * s[r][c] : -CUDART_INF_F;
        top = fmaxf(top, s[r][c]);
      }
      #pragma unroll
      for (int shift = 1; shift < 16; shift *= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, shift));
      const float next = fmaxf(m[r], top);
      // row w/ no allowed key yet keeps m = -inf, l = 0, o = 0
      const float alpha = next == -CUDART_INF_F ? 1.0f : expf(m[r] - next);
      float sum = 0.0f;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        s[r][c] = s[r][c] == -CUDART_INF_F ? 0.0f : expf(s[r][c] - next);
        sum += s[r][c];
      }
      #pragma unroll
      for (int shift = 1; shift < 16; shift *= 2) sum += __shfl_xor_sync(0xffffffff, sum, shift);
      l[r] = alpha * l[r] + sum;
      m[r] = next;
      #pragma unroll
      for (int c = 0; c < GROUPS * 4; ++c) o[r][c] *= alpha;
      *reinterpret_cast<float4*>(&ps[ty * 4 + r][tx * 4]) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }

    // O += P V, 16 keys of V at a time (P writes above land before the first barrier)
    for (int j0 = 0; j0 < count; j0 += VK) {
      #pragma unroll
      for (int i = tid; i < VK * PAD; i += THREADS) {
        const int jj = i / PAD, c = i % PAD;
        vs[jj][c] = j0 + jj < count && c < p.d ? PrefillLoad<FORMAT>(v, base[j0 + jj] + c) : 0.0f;
      }
      __syncthreads();
      #pragma unroll
      for (int jj = 0; jj < VK; jj += 4) {
        float4 pr[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) pr[r] = *reinterpret_cast<const float4*>(&ps[ty * 4 + r][j0 + jj]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          #pragma unroll
          for (int g = 0; g < GROUPS; ++g) {
            const float4 x = *reinterpret_cast<const float4*>(&vs[jj + u][g * 64 + tx * 4]);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              const float w = u == 0 ? pr[r].x : u == 1 ? pr[r].y : u == 2 ? pr[r].z : pr[r].w;
              o[r][g * 4 + 0] = fmaf(w, x.x, o[r][g * 4 + 0]);
              o[r][g * 4 + 1] = fmaf(w, x.y, o[r][g * 4 + 1]);
              o[r][g * 4 + 2] = fmaf(w, x.z, o[r][g * 4 + 2]);
              o[r][g * 4 + 3] = fmaf(w, x.w, o[r][g * 4 + 3]);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // every row below p.tq gets a result: zero output + -inf LSE if it saw no key
  const size_t rows = attention::QRows(p), offset = size_t(blockIdx.y) * rows + size_t(bh) * p.tq;
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = first + ty * 4 + r;
    if (row >= p.tq) continue;
    const float inverse = l[r] > 0 ? 1.0f / l[r] : 0.0f;
    float* dst = out + (offset + row) * p.d;
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g)
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = g * 64 + tx * 4 + i;
        if (c < p.d) dst[c] = o[r][g * 4 + i] * inverse;
      }
    if (!tx) stats[offset + row] = l[r] > 0 ? m[r] + logf(l[r]) : -CUDART_INF_F;
  }
}

template <int PAD, int FORMAT>
void LaunchPrefillTiles(attention::View q, attention::CacheView k, attention::CacheView v,
                        float* out, float* stats, attention::Params p) {
  const size_t blocks = size_t(p.batch) * p.hq * ((size_t(p.tq) + prefill::BR - 1) / prefill::BR);
  if (blocks > INT_MAX || p.splits > 65535) throw std::invalid_argument("prefill launch exceeds CUDA grid limit");
  PrefillTileKernel<PAD, FORMAT><<<dim3(unsigned(blocks), unsigned(p.splits)), prefill::THREADS, 0, NeedleStream()>>>(
      q, k, v, out, stats, p);
  CheckCuda(cudaGetLastError());
}

template <int FORMAT>
void DispatchPrefillTilesFormat(attention::View q, attention::CacheView k, attention::CacheView v,
                                float* out, float* stats, attention::Params p) {
  if (p.d <= 64) LaunchPrefillTiles<64, FORMAT>(q, k, v, out, stats, p);
  else LaunchPrefillTiles<128, FORMAT>(q, k, v, out, stats, p);
}

// needs: non-quantized cache, head dim <= 128, q.format == cache storage format
// (the cache packs Q to its format first)
void DispatchPrefillTiles(attention::View q, attention::CacheView k, attention::CacheView v,
                          float* out, float* stats, attention::Params p) {
  if (!PrefillTilesEligible(k.codes != nullptr, p.d) || q.format != k.format)
    throw std::invalid_argument("tiled prefill preconditions not met");
  if (q.format == 0) DispatchPrefillTilesFormat<0>(q, k, v, out, stats, p);
  else if (q.format == 1) DispatchPrefillTilesFormat<1>(q, k, v, out, stats, p);
  else DispatchPrefillTilesFormat<2>(q, k, v, out, stats, p);
}
