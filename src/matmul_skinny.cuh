// skinny decode gemm for M <= 8: one CTA per 128-col strip of B x K chunk, serving every row
// fp32 loads/products/sums. included inside needle::cuda after matmul_cuda.cuh
//   - each warp reads one contiguous 512B row segment of B per load (float4 per lane)
//   - kSkinnyUnroll independent B loads in flight per thread
//   - A[:, chunk] staged once in smem, read as a warp broadcast
//   - 4 warps interleave K rows, merged in fixed order (w0 + w1) + (w2 + w3)
//   - split-k: partials go to a workspace, 2nd kernel adds them in split order (deterministic, no atomics)

constexpr int kSkinnyWarps = 4;
constexpr int kSkinnyThreads = 32 * kSkinnyWarps;
constexpr int kSkinnyColumns = 128;     // 32 lanes x 4 columns
constexpr int kSkinnyUnroll = 4;        // B loads in flight per thread
constexpr int kSkinnyMinChunk = kSkinnyWarps * kSkinnyUnroll;
constexpr int kSkinnyMaxChunk = 512;    // bounds the shared A tile (8 x 512 floats)
constexpr size_t kSkinnyWorkspaceLimit = size_t(16) << 20;  // floats (64 MiB)

template<bool VEC>
__device__ __forceinline__ float4 SkinnyLoadB(const float* row, size_t col, size_t n) {
  float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (VEC) {
    // host only enables VEC for 16B-aligned rows and n % 4 == 0,
    // so a lane's 4 columns are all inside or all outside the matrix
    if (col < n) v = __ldg(reinterpret_cast<const float4*>(row + col));
  } else {
    if (col < n) v.x = __ldg(row + col);
    if (col + 1 < n) v.y = __ldg(row + col + 1);
    if (col + 2 < n) v.z = __ldg(row + col + 2);
    if (col + 3 < n) v.w = __ldg(row + col + 3);
  }
  return v;
}

// grouped qkv: up to 3 same-shape gemms (a layer's Q, K, V) in one launch.
// with GROUP, grid z picks each problem's A, B, out from this table instead of batch strides
constexpr int kSkinnyGroupMax = 3;
struct SkinnyGroup {
  const float* a[kSkinnyGroupMax];
  const float* b[kSkinnyGroupMax];
  float* out[kSkinnyGroupMax];
};

// grid: x = column strips, y = K chunks (splits), z = batch items (GROUP: problems)
// EPI: apply epi to each finished sum right before its store
template<int MT, bool AT, bool VEC, bool EPI = false, bool GROUP = false>
__global__ void __launch_bounds__(kSkinnyThreads) SkinnyGemmKernel(
    const float* a, const float* b, float* out, float* partial,
    uint32_t m, uint32_t k, uint32_t n, uint32_t chunk,
    size_t al, size_t ast, size_t bl, size_t bst, Epilogue epi, SkinnyGroup grp) {
  static_assert(!(GROUP && EPI), "E12 groups carry no epilogue");
  __shared__ float tile_a[MT][kSkinnyMaxChunk];
  __shared__ __align__(16) float sums[kSkinnyWarps][MT][kSkinnyColumns];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t z = blockIdx.z;
  const uint32_t split = blockIdx.y, splits = gridDim.y;
  const uint32_t k0 = split * chunk, rows = min(chunk, k - k0);  // host: k0 < k
  if constexpr (GROUP) {
    a = grp.a[z]; b = grp.b[z]; out = grp.out[z];
  } else {
    a += z * ast;
    b += z * bst;
  }
  const size_t zo = GROUP ? 0 : z;   // the output's batch item
  // stage A[:, k0:k0+rows]; rows >= m are zeroed so the fma loop needs no row guard
  for (uint32_t i = threadIdx.x; i < MT * rows; i += kSkinnyThreads) {
    const uint32_t r = i / rows, q = i % rows;
    tile_a[r][q] = r < m ? a[AT ? size_t(k0 + q) * al + r : size_t(r) * al + k0 + q] : 0.0f;
  }
  __syncthreads();

  const size_t col = size_t(blockIdx.x) * kSkinnyColumns + size_t(lane) * 4;
  float acc[MT][4];
  #pragma unroll
  for (int r = 0; r < MT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
  // warp w owns chunk rows w, w+4, w+8, ... ascending
  for (uint32_t q = warp; q < rows; q += kSkinnyWarps * kSkinnyUnroll) {
    float4 bv[kSkinnyUnroll];
    #pragma unroll
    for (int u = 0; u < kSkinnyUnroll; ++u) {
      const uint32_t qq = q + u * kSkinnyWarps;
      bv[u] = qq < rows ? SkinnyLoadB<VEC>(b + size_t(k0 + qq) * bl, col, n)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    #pragma unroll
    for (int u = 0; u < kSkinnyUnroll; ++u) {
      const uint32_t qq = q + u * kSkinnyWarps;
      if (qq < rows) {
        #pragma unroll
        for (int r = 0; r < MT; ++r) {
          const float av = tile_a[r][qq];
          acc[r][0] += av * bv[u].x;
          acc[r][1] += av * bv[u].y;
          acc[r][2] += av * bv[u].z;
          acc[r][3] += av * bv[u].w;
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < MT; ++r)
    *reinterpret_cast<float4*>(&sums[warp][r][lane * 4]) =
        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  // fixed merge order; consecutive threads store consecutive columns
  for (int i = threadIdx.x; i < MT * kSkinnyColumns; i += kSkinnyThreads) {
    const int r = i / kSkinnyColumns, c = i % kSkinnyColumns;
    const size_t column = size_t(blockIdx.x) * kSkinnyColumns + c;
    if (r < int(m) && column < n) {
      const float v = (sums[0][r][c] + sums[1][r][c]) + (sums[2][r][c] + sums[3][r][c]);
      const size_t o = (zo * m + r) * n + column;
      if (splits == 1) out[o] = EPI ? EpilogueValue(epi, v, o, column) : v;
      else partial[((z * splits + split) * m + r) * n + column] = v;
    }
  }
}

// ---------------------------------------------------------------------------------
// skinny2: same strip x K-chunk split, fp32, deterministic. skinny is latency bound (too few
// bytes in flight per SM) and its separate reduce kernel can cost more than the gemm itself.
//   - 2x loads in flight per thread (unroll 8), plan aims at 4 CTAs/SM instead of 2
//   - no 2nd kernel: each CTA publishes its partial, the last CTA of a strip to arrive (per-strip
//     counter) reduces it. warp w sums splits w, w+4, ... ascending, merged (w0 + w1) + (w2 + w3),
//     so arrival order doesn't matter. last CTA resets the counter, so every launch starts at zero
//     (launches are ordered on the one stream)
constexpr int kSkinny2Unroll = 8;
constexpr int kSkinny2MinChunk = kSkinnyWarps * kSkinny2Unroll;   // 32 rows: one pass
constexpr int kSkinny2CtasPerSm = 4;
constexpr uint32_t kSkinny2Slots = 1u << 16;                      // column strips per launch
__device__ unsigned int g_skinny2_arrivals[kSkinny2Slots];        // zero at module load

// stream: skinny2's kernel at every M <= 8, with shorter chains of dependent memory round trips
//   - B before A: first pass of B loads goes out before A is staged in smem, so the trips overlap
//   - last CTA loads every row's partials in one pass (kStreamReduce float4 per lane), not row by row
// per-element arithmetic and order are skinny2's, so at one row it matches skinny2 bit for bit
constexpr int kStreamReduce = 16;   // partial float4 loads in flight per lane in the reduction

template<int MT, bool AT, bool VEC, bool EPI = false, bool E11 = false, bool GROUP = false>
__global__ void __launch_bounds__(kSkinnyThreads) SkinnyStreamKernel(
    const float* a, const float* b, float* out, float* partial,
    uint32_t m, uint32_t k, uint32_t n, uint32_t chunk,
    size_t al, size_t ast, size_t bl, size_t bst, Epilogue epi, SkinnyGroup grp) {
  static_assert(!(GROUP && EPI), "E12 groups carry no epilogue");
  __shared__ float tile_a[MT][kSkinnyMaxChunk];
  __shared__ __align__(16) float sums[kSkinnyWarps][MT][kSkinnyColumns];
  __shared__ bool last;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t z = blockIdx.z;
  const uint32_t split = blockIdx.y, splits = gridDim.y;
  const uint32_t k0 = split * chunk, rows = min(chunk, k - k0);  // host: k0 < k
  if constexpr (GROUP) {
    a = grp.a[z]; b = grp.b[z]; out = grp.out[z];
  } else {
    a += z * ast;
    b += z * bst;
  }
  const size_t zo = GROUP ? 0 : z;   // the output's batch item
  float acc[MT][4];
  #pragma unroll
  for (int r = 0; r < MT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
  const size_t col = size_t(blockIdx.x) * kSkinnyColumns + size_t(lane) * 4;
  if constexpr (E11) {
    // B before A: first pass of B loads is in flight while the CTA stages A
    float4 bv[kSkinny2Unroll];
    #pragma unroll
    for (int u = 0; u < kSkinny2Unroll; ++u) {
      const uint32_t qq = warp + u * kSkinnyWarps;
      bv[u] = qq < rows ? SkinnyLoadB<VEC>(b + size_t(k0 + qq) * bl, col, n)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (uint32_t i = threadIdx.x; i < MT * rows; i += kSkinnyThreads) {
      const uint32_t r = i / rows, q = i % rows;
      tile_a[r][q] = r < m ? a[AT ? size_t(k0 + q) * al + r : size_t(r) * al + k0 + q] : 0.0f;
    }
    __syncthreads();
    for (uint32_t q = warp; q < rows; q += kSkinnyWarps * kSkinny2Unroll) {
      if (q != uint32_t(warp)) {
        #pragma unroll
        for (int u = 0; u < kSkinny2Unroll; ++u) {
          const uint32_t qq = q + u * kSkinnyWarps;
          bv[u] = qq < rows ? SkinnyLoadB<VEC>(b + size_t(k0 + qq) * bl, col, n)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
      #pragma unroll
      for (int u = 0; u < kSkinny2Unroll; ++u) {
        const uint32_t qq = q + u * kSkinnyWarps;
        if (qq < rows) {
          #pragma unroll
          for (int r = 0; r < MT; ++r) {
            const float av = tile_a[r][qq];
            acc[r][0] += av * bv[u].x;
            acc[r][1] += av * bv[u].y;
            acc[r][2] += av * bv[u].z;
            acc[r][3] += av * bv[u].w;
          }
        }
      }
    }
  } else {
    for (uint32_t i = threadIdx.x; i < MT * rows; i += kSkinnyThreads) {
      const uint32_t r = i / rows, q = i % rows;
      tile_a[r][q] = r < m ? a[AT ? size_t(k0 + q) * al + r : size_t(r) * al + k0 + q] : 0.0f;
    }
    __syncthreads();

    // warp w owns chunk rows w, w+4, w+8, ... ascending (same as skinny)
    for (uint32_t q = warp; q < rows; q += kSkinnyWarps * kSkinny2Unroll) {
      float4 bv[kSkinny2Unroll];
      #pragma unroll
      for (int u = 0; u < kSkinny2Unroll; ++u) {
        const uint32_t qq = q + u * kSkinnyWarps;
        bv[u] = qq < rows ? SkinnyLoadB<VEC>(b + size_t(k0 + qq) * bl, col, n)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      #pragma unroll
      for (int u = 0; u < kSkinny2Unroll; ++u) {
        const uint32_t qq = q + u * kSkinnyWarps;
        if (qq < rows) {
          #pragma unroll
          for (int r = 0; r < MT; ++r) {
            const float av = tile_a[r][qq];
            acc[r][0] += av * bv[u].x;
            acc[r][1] += av * bv[u].y;
            acc[r][2] += av * bv[u].z;
            acc[r][3] += av * bv[u].w;
          }
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < MT; ++r)
    *reinterpret_cast<float4*>(&sums[warp][r][lane * 4]) =
        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  const size_t mn = size_t(m) * n;
  for (int i = threadIdx.x; i < MT * kSkinnyColumns; i += kSkinnyThreads) {
    const int r = i / kSkinnyColumns, c = i % kSkinnyColumns;
    const size_t column = size_t(blockIdx.x) * kSkinnyColumns + c;
    if (r < int(m) && column < n) {
      const float v = (sums[0][r][c] + sums[1][r][c]) + (sums[2][r][c] + sums[3][r][c]);
      const size_t o = (zo * m + r) * n + column;
      if (splits == 1) out[o] = EPI ? EpilogueValue(epi, v, o, column) : v;
      else partial[(z * splits + split) * mn + size_t(r) * n + column] = v;
    }
  }
  if (splits == 1) return;   // uniform across the CTA
  // publish this CTA's partial, then count arrivals for this column strip
  __threadfence();
  __syncthreads();
  const uint32_t slot = blockIdx.z * gridDim.x + blockIdx.x;   // host: < kSkinny2Slots
  if (threadIdx.x == 0) last = atomicAdd(&g_skinny2_arrivals[slot], 1u) == splits - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  // last CTA reduces the strip. lane = 4 columns; warp w sums splits w, w+4, ...
  const float* strip = partial + z * splits * mn;
  const bool pvec = (n & 3u) == 0;   // partial rows are then 16-byte aligned
  #pragma unroll
  for (int r = 0; r < MT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
  if constexpr (E11) {
    // all rows' loads in one pass: RU splits per warp per pass, ascending, for all MT rows
    constexpr int RU = kStreamReduce / MT > 0 ? kStreamReduce / MT : 1;
    for (uint32_t s = warp; s < splits; s += kSkinnyWarps * RU) {
      float4 pv[MT][RU];
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        #pragma unroll
        for (int u = 0; u < RU; ++u) {
          const uint32_t ss = s + u * kSkinnyWarps;
          const float* row = strip + size_t(ss) * mn + size_t(r) * n;
          pv[r][u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (r < int(m) && ss < splits && col < n) {
            if (pvec) {
              pv[r][u] = __ldcg(reinterpret_cast<const float4*>(row + col));
            } else {
              pv[r][u].x = __ldcg(row + col);
              if (col + 1 < n) pv[r][u].y = __ldcg(row + col + 1);
              if (col + 2 < n) pv[r][u].z = __ldcg(row + col + 2);
              if (col + 3 < n) pv[r][u].w = __ldcg(row + col + 3);
            }
          }
        }
      }
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        #pragma unroll
        for (int u = 0; u < RU; ++u) {
          if (r < int(m) && s + u * kSkinnyWarps < splits) {
            acc[r][0] += pv[r][u].x; acc[r][1] += pv[r][u].y;
            acc[r][2] += pv[r][u].z; acc[r][3] += pv[r][u].w;
          }
        }
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < MT; ++r) {
    if (E11 || r >= int(m)) break;
    for (uint32_t s = warp; s < splits; s += kSkinnyWarps * kSkinny2Unroll) {
      float4 pv[kSkinny2Unroll];
      #pragma unroll
      for (int u = 0; u < kSkinny2Unroll; ++u) {
        const uint32_t ss = s + u * kSkinnyWarps;
        const float* row = strip + size_t(ss) * mn + size_t(r) * n;
        pv[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ss < splits && col < n) {
          if (pvec) {
            pv[u] = __ldcg(reinterpret_cast<const float4*>(row + col));
          } else {
            pv[u].x = __ldcg(row + col);
            if (col + 1 < n) pv[u].y = __ldcg(row + col + 1);
            if (col + 2 < n) pv[u].z = __ldcg(row + col + 2);
            if (col + 3 < n) pv[u].w = __ldcg(row + col + 3);
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < kSkinny2Unroll; ++u) {
        if (s + u * kSkinnyWarps < splits) {
          acc[r][0] += pv[u].x; acc[r][1] += pv[u].y;
          acc[r][2] += pv[u].z; acc[r][3] += pv[u].w;
        }
      }
    }
  }
  // merge loop reads sums that finished before the arrival barriers above
  #pragma unroll
  for (int r = 0; r < MT; ++r)
    *reinterpret_cast<float4*>(&sums[warp][r][lane * 4]) =
        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  for (int i = threadIdx.x; i < MT * kSkinnyColumns; i += kSkinnyThreads) {
    const int r = i / kSkinnyColumns, c = i % kSkinnyColumns;
    const size_t column = size_t(blockIdx.x) * kSkinnyColumns + c;
    if (r < int(m) && column < n) {
      const float v = (sums[0][r][c] + sums[1][r][c]) + (sums[2][r][c] + sums[3][r][c]);
      const size_t o = (zo * m + r) * n + column;
      out[o] = EPI ? EpilogueValue(epi, v, o, column) : v;
    }
  }
  if (threadIdx.x == 0) g_skinny2_arrivals[slot] = 0;
}

// out[z, e] = sum over s (ascending) of partial[z, s, e]; e indexes m x n
// GROUP: item z's output is grp.out[z]
template<bool EPI = false, bool GROUP = false>
__global__ void SkinnyReduceKernel(const float* partial, float* out, size_t total,
                                   size_t mn, uint32_t splits, size_t n, Epilogue epi, SkinnyGroup grp) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += size_t(gridDim.x) * blockDim.x) {
    const float* p = partial + (i / mn) * splits * mn + i % mn;
    float v = p[0];
    for (uint32_t s = 1; s < splits; ++s) v += p[size_t(s) * mn];
    if constexpr (GROUP) grp.out[i / mn][i % mn] = v;
    else out[i] = EPI ? EpilogueValue(epi, v, i, i % n) : v;
  }
}

inline int SkinnyMultiprocessors() {
  static int count = [] {
    int device; CheckCuda(cudaGetDevice(&device));
    int value = 0; CheckCuda(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
    return std::max(value, 1);
  }();
  return count;
}

struct SkinnyPlan { uint32_t chunk, splits; };

// plan: aim for SkinnyCtasPerSm() CTAs per SM. K chunk is a multiple of 16 rows (one unrolled pass
// of every warp) and <= 512 rows, so K alone can force splits. tests/test_decode_gemm.py mirrors this.
// NEEDLE_CUDA_SKINNY_CTAS = 2 (default) to 6; at 2, 8-row launches sit at low occupancy / DRAM bw.
// read at every plan so tests can change it between calls; the decode graph is keyed on it
inline int SkinnyCtasPerSm() {
  const char* v = std::getenv("NEEDLE_CUDA_SKINNY_CTAS");
  if (!v || !*v) return 2;
  if (v[0] >= '2' && v[0] <= '6' && v[1] == '\0') return v[0] - '0';
  throw std::invalid_argument("NEEDLE_CUDA_SKINNY_CTAS must be 2 (default) to 6");
}

inline SkinnyPlan SkinnyPlanFor(size_t batch, size_t k, size_t n, int multiprocessors,
                                int per_sm = SkinnyCtasPerSm()) {
  const size_t groups = MatmulCheckedProduct((n + kSkinnyColumns - 1) / kSkinnyColumns, batch);
  const size_t target = size_t(per_sm) * size_t(std::max(multiprocessors, 1));
  const size_t want = groups >= target ? 1 : (target + groups - 1) / groups;
  size_t chunk = (k + want - 1) / want;
  chunk = (chunk + kSkinnyMinChunk - 1) / kSkinnyMinChunk * kSkinnyMinChunk;
  chunk = std::min<size_t>(std::max<size_t>(chunk, kSkinnyMinChunk), kSkinnyMaxChunk);
  return {uint32_t(chunk), uint32_t((k + chunk - 1) / chunk)};
}

// skinny2 plan: same math aiming at 4 CTAs/SM, in 32-row steps (one pass of every warp's 8 loads).
// tests/test_decode_gemm.py mirrors it too
inline SkinnyPlan Skinny2PlanFor(size_t batch, size_t k, size_t n, int multiprocessors) {
  const size_t groups = MatmulCheckedProduct((n + kSkinnyColumns - 1) / kSkinnyColumns, batch);
  const size_t target = kSkinny2CtasPerSm * size_t(std::max(multiprocessors, 1));
  const size_t want = groups >= target ? 1 : (target + groups - 1) / groups;
  size_t chunk = (k + want - 1) / want;
  chunk = (chunk + kSkinny2MinChunk - 1) / kSkinny2MinChunk * kSkinny2MinChunk;
  chunk = std::min<size_t>(std::max<size_t>(chunk, kSkinny2MinChunk), kSkinnyMaxChunk);
  return {uint32_t(chunk), uint32_t((k + chunk - 1) / chunk)};
}

// kind: 0 skinny (gemm kernel, then reduce kernel if split), 1 skinny2, 2 stream (one launch each)
// GROUP: items are grp's problems (a, b, out unused)
template<int MT, bool AT, bool VEC, bool EPI = false, bool GROUP = false>
void LaunchSkinny(int kind, const float* a, const float* b, float* out, float* partial, size_t items,
    uint32_t m, uint32_t k, uint32_t n, SkinnyPlan plan,
    size_t al, size_t ast, size_t bl, size_t bst, const Epilogue& epi = Epilogue(),
    const SkinnyGroup& grp = SkinnyGroup()) {
  dim3 grid(unsigned((n + kSkinnyColumns - 1) / kSkinnyColumns), plan.splits, unsigned(items));
  if (kind == 2) {   // stream: one launch, B before A, rows reduced together
    SkinnyStreamKernel<MT, AT, VEC, EPI, true><<<grid, kSkinnyThreads, 0, NeedleStream()>>>(a, b, out, partial,
        m, k, n, plan.chunk, al, ast, bl, bst, epi, grp);
    CheckCuda(cudaGetLastError());
    return;
  }
  if (kind == 1) {   // one launch: last CTA of each strip reduces it
    SkinnyStreamKernel<MT, AT, VEC, EPI, false, GROUP><<<grid, kSkinnyThreads, 0, NeedleStream()>>>(a, b, out,
        partial, m, k, n, plan.chunk, al, ast, bl, bst, epi, grp);
    CheckCuda(cudaGetLastError());
    return;
  }
  // with splits the reduce kernel does the stores, so it applies the epilogue
  SkinnyGemmKernel<MT, AT, VEC, EPI, GROUP><<<grid, kSkinnyThreads, 0, NeedleStream()>>>(a, b, out, partial,
      m, k, n, plan.chunk, al, ast, bl, bst, epi, grp);
  CheckCuda(cudaGetLastError());
  if (plan.splits > 1) {
    const size_t total = items * m * n;
    const unsigned blocks = unsigned(std::min<size_t>((total + 255) / 256, 4096));
    SkinnyReduceKernel<EPI, GROUP><<<blocks, 256, 0, NeedleStream()>>>(partial, out, total, size_t(m) * n,
                                                                       plan.splits, n, epi, grp);
    CheckCuda(cudaGetLastError());
  }
}

// active epilogue: fused store for plain A; transposed A runs the plain kernels, then
// EpilogueKernel over this launch's outputs
template<int MT>
void DispatchSkinny(int kind, bool at, bool vec, const float* a, const float* b, float* out,
    float* partial, size_t items, uint32_t m, uint32_t k, uint32_t n, SkinnyPlan plan,
    size_t al, size_t ast, size_t bl, size_t bst, const Epilogue& epi) {
  if (epi.active() && !at) {
    if (vec) LaunchSkinny<MT, false, true, true>(kind, a, b, out, partial, items, m, k, n, plan, al, ast, bl, bst, epi);
    else LaunchSkinny<MT, false, false, true>(kind, a, b, out, partial, items, m, k, n, plan, al, ast, bl, bst, epi);
    return;
  }
  if (at && vec) LaunchSkinny<MT, true, true>(kind, a, b, out, partial, items, m, k, n, plan, al, ast, bl, bst);
  else if (at) LaunchSkinny<MT, true, false>(kind, a, b, out, partial, items, m, k, n, plan, al, ast, bl, bst);
  else if (vec) LaunchSkinny<MT, false, true>(kind, a, b, out, partial, items, m, k, n, plan, al, ast, bl, bst);
  else LaunchSkinny<MT, false, false>(kind, a, b, out, partial, items, m, k, n, plan, al, ast, bl, bst);
  LaunchEpilogue(out, items * m * n, n, epi);
}

// gemm above the skinny range. large: 0 pipeline kernel (MatmulRegister); 1 wide 128 x 128 tiles
// where WideWorthwhile (128-lane SMs, sm_80; the default); 2 wide wherever the layout allows, any gpu
// (wide-forced, for per-shape measuring). wide only runs where the pipeline kernel would (M > 8,
// N and K >= 16), so the two compare bit for bit
void MatmulLarge(int large, const CudaArray& a, const CudaArray& b, CudaArray* out,
    uint32_t batch, uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo,
    bool at, size_t al, size_t ast, bool bt, size_t bl, size_t bst, const Epilogue& epi = Epilogue()) {
  if (large && batch && m > 8 && n >= 16 && k >= 16 && WideLayoutEligible(at, bt, m) &&
      (large == 2 || WideWorthwhile(batch, m, n, SkinnyMultiprocessors(), WideDeviceRate()))) {
    if (out->size != MatmulCheckedProduct(MatmulCheckedProduct(batch, m), n))
      throw std::invalid_argument("matmul output size mismatch");
    ValidateMatmulOperand(a, ao, batch, m, k, at, al, ast);
    ValidateMatmulOperand(b, bo, batch, k, n, bt, bl, bst);
    LaunchMatmulWide(a, b, out, batch, m, k, n, ao, bo, al, ast, bl, bst, epi);
    return;
  }
  MatmulRegisterEpilogue(a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst, true, epi);
}

// eligible M <= 8: kind 0 (skinny), 1 (skinny2: skinny2 kernel at M = 1, skinny at 2-8) or 2 (stream).
// everything else, incl transposed B, goes to MatmulLarge
void MatmulSkinnyImpl(int kind, int large, const CudaArray& a, const CudaArray& b, CudaArray* out,
    uint32_t batch, uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo,
    bool at, size_t al, size_t ast, bool bt, size_t bl, size_t bst, const Epilogue& epi = Epilogue()) {
  (void)SkinnyCtasPerSm();   // bad NEEDLE_CUDA_SKINNY_CTAS raises on every call
  if (m > 8 || bt || !batch || !m || !n || !k) {
    MatmulLarge(large, a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst, epi);
    return;
  }
  // skinny2 only wins at one row (its last-CTA reduce walks the rows in turn), so 2-8 rows use
  // skinny's kernels and plan. stream (kind 2) reduces rows together and runs at every M <= 8
  if (kind == 1 && m != 1) kind = 0;
  const bool e3r = kind != 0;
  if (out->size != MatmulCheckedProduct(MatmulCheckedProduct(batch, m), n))
    throw std::invalid_argument("matmul output size mismatch");
  ValidateMatmulOperand(a, ao, batch, m, k, at, al, ast);
  ValidateMatmulOperand(b, bo, batch, k, n, bt, bl, bst);
  const SkinnyPlan plan = e3r ? Skinny2PlanFor(batch, k, n, SkinnyMultiprocessors())
                              : SkinnyPlanFor(batch, k, n, SkinnyMultiprocessors());
  const size_t strips = (size_t(n) + kSkinnyColumns - 1) / kSkinnyColumns;
  if (plan.splits > 65535 || (e3r && plan.splits > 1 && strips > kSkinny2Slots)) {
    // grid.y limit (K beyond 33.5M rows) or more skinny2 strips than arrival counters: MatmulLarge
    MatmulLarge(large, a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst, epi);
    return;
  }
  // batch items per launch: z grid limit and split workspace limit
  size_t per = std::min<size_t>(batch, 65535);
  if (plan.splits > 1) {
    const size_t item = MatmulCheckedProduct(MatmulCheckedProduct(plan.splits, m), n);
    if (item > kSkinnyWorkspaceLimit) {  // one item's partials wouldn't fit: MatmulLarge
      MatmulLarge(large, a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst, epi);
      return;
    }
    per = std::min(per, kSkinnyWorkspaceLimit / item);
    if (e3r) per = std::min<size_t>(per, kSkinny2Slots / strips);   // one counter per strip and item
  }
  const bool vec = n % 4 == 0 && bl % 4 == 0 && (batch == 1 || bst % 4 == 0) &&
                   reinterpret_cast<uintptr_t>(b.ptr + bo) % 16 == 0;
  // pooled under the caching allocator. freeing it while kernels are queued is fine:
  // any reuse is ordered after them on the single stream
  std::unique_ptr<CudaArray> workspace;
  if (plan.splits > 1) workspace.reset(new CudaArray(per * plan.splits * m * n));
  float* partial = workspace ? workspace->ptr : nullptr;
  for (size_t first = 0; first < batch; first += per) {
    const size_t items = std::min(per, size_t(batch) - first);
    const float* ap = a.ptr + ao + first * ast;
    const float* bp = b.ptr + bo + first * bst;
    float* op = out->ptr + first * m * n;
    const Epilogue ep = EpilogueChunk(epi, first, m, n);
    if (m == 1) DispatchSkinny<1>(kind, at, vec, ap, bp, op, partial, items, m, k, n, plan, al, ast, bl, bst, ep);
    else if (m == 2) DispatchSkinny<2>(kind, at, vec, ap, bp, op, partial, items, m, k, n, plan, al, ast, bl, bst, ep);
    else if (m <= 4) DispatchSkinny<4>(kind, at, vec, ap, bp, op, partial, items, m, k, n, plan, al, ast, bl, bst, ep);
    else DispatchSkinny<8>(kind, at, vec, ap, bp, op, partial, items, m, k, n, plan, al, ast, bl, bst, ep);
  }
}

void MatmulSkinny(const CudaArray& a, const CudaArray& b, CudaArray* out,
    uint32_t batch, uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo,
    bool at, size_t al, size_t ast, bool bt, size_t bl, size_t bst) {
  MatmulSkinnyImpl(0, 0, a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst);
}

void MatmulSkinny2(const CudaArray& a, const CudaArray& b, CudaArray* out,
    uint32_t batch, uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo,
    bool at, size_t al, size_t ast, bool bt, size_t bl, size_t bst) {
  MatmulSkinnyImpl(1, 0, a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst);
}

// wide (default): skinny2 for M <= 8; above that 128 x 128 tiles on 128-lane SMs where
// WideWorthwhile (forced: wherever the layout allows, any gpu), else the pipeline kernel
void MatmulWide(const CudaArray& a, const CudaArray& b, CudaArray* out,
    uint32_t batch, uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo,
    bool at, size_t al, size_t ast, bool bt, size_t bl, size_t bst, bool forced) {
  MatmulSkinnyImpl(1, forced ? 2 : 1, a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst);
}

// stream: stream kernel for every M <= 8, wide's gemms above
void MatmulStream(const CudaArray& a, const CudaArray& b, CudaArray* out,
    uint32_t batch, uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo,
    bool at, size_t al, size_t ast, bool bt, size_t bl, size_t bst) {
  MatmulSkinnyImpl(2, 1, a, b, out, batch, m, k, n, ao, bo, at, al, ast, bt, bl, bst);
}

// fused linear epilogue: default gemm dispatch (large: 0 skinny2, 1 wide, 2 wide-forced, 3 stream)
// plus bias[bias_offset + c], optional relu, optional compact residual[residual_offset + i]
// (output's shape), all applied in the store
void MatmulEpilogue(const CudaArray& a, const CudaArray& b, CudaArray* out,
    uint32_t batch, uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo,
    bool at, size_t al, size_t ast, bool bt, size_t bl, size_t bst, int large,
    const CudaArray* bias, size_t bias_offset, const CudaArray* residual, size_t residual_offset,
    bool relu) {
  if (large < 0 || large > 3) throw std::invalid_argument("matmul epilogue: unknown GEMM mode");
  if (out->size != MatmulCheckedProduct(MatmulCheckedProduct(batch, m), n))
    throw std::invalid_argument("matmul output size mismatch");
  if (!k) throw std::invalid_argument("matmul epilogue: K must be positive");
  Epilogue epi;
  if (bias) {
    if (bias_offset > bias->size || bias->size - bias_offset < n)
      throw std::invalid_argument("matmul epilogue: bias out of bounds");
    epi.bias = bias->ptr + bias_offset;
  }
  if (residual) {
    if (residual_offset > residual->size || residual->size - residual_offset < out->size)
      throw std::invalid_argument("matmul epilogue: residual out of bounds");
    if (residual->ptr + residual_offset == out->ptr)
      throw std::invalid_argument("matmul epilogue: residual must not alias the output");
    epi.residual = residual->ptr + residual_offset;
  }
  epi.relu = relu;
  MatmulSkinnyImpl(large == 3 ? 2 : 1, large == 3 ? 1 : large, a, b, out, batch, m, k, n, ao, bo, at, al, ast,
                   bt, bl, bst, epi);
}

// grouped qkv (NEEDLE_CUDA_QKV=grouped / grouped-same): a layer's Q, K, V gemms in one skinny launch.
// out_i = a_i @ b_i, a_i m x k (row stride al), b_i k x n (row stride bl), 1 <= m <= 8, no
// transposes, compact m x n outputs. skinny2 at one row, skinny at 2-8, like the default dispatch.
// same_plan: each problem's own plan (bit for bit = 3 separate calls); else the plan of a batch
// of 3 (bit for bit = one batched call). large: fallback gemm mode outside one launch's limits
template<int MT>
void DispatchGrouped(bool e3r, bool vec, const SkinnyGroup& g, float* partial, uint32_t m, uint32_t k,
    uint32_t n, SkinnyPlan plan, size_t al, size_t bl) {
  if (vec) LaunchSkinny<MT, false, true, false, true>(e3r ? 1 : 0, nullptr, nullptr, nullptr, partial,
      kSkinnyGroupMax, m, k, n, plan, al, 0, bl, 0, Epilogue(), g);
  else LaunchSkinny<MT, false, false, false, true>(e3r ? 1 : 0, nullptr, nullptr, nullptr, partial,
      kSkinnyGroupMax, m, k, n, plan, al, 0, bl, 0, Epilogue(), g);
}

void MatmulGrouped3(const CudaArray& a0, const CudaArray& a1, const CudaArray& a2,
    const CudaArray& b0, const CudaArray& b1, const CudaArray& b2,
    CudaArray* o0, CudaArray* o1, CudaArray* o2, std::vector<size_t> ao, std::vector<size_t> bo,
    uint32_t m, uint32_t k, uint32_t n, size_t al, size_t bl, bool same_plan, int large) {
  const CudaArray* as[kSkinnyGroupMax] = {&a0, &a1, &a2};
  const CudaArray* bs[kSkinnyGroupMax] = {&b0, &b1, &b2};
  CudaArray* os[kSkinnyGroupMax] = {o0, o1, o2};
  if (ao.size() != kSkinnyGroupMax || bo.size() != kSkinnyGroupMax)
    throw std::invalid_argument("matmul grouped: three A and three B offsets");
  if (m < 1 || m > 8 || !k || !n) throw std::invalid_argument("matmul grouped: needs 1 <= m <= 8 and positive k, n");
  if (large < 0 || large > 2) throw std::invalid_argument("matmul grouped: unknown GEMM mode");
  (void)SkinnyCtasPerSm();   // bad NEEDLE_CUDA_SKINNY_CTAS raises at one row too
  for (int i = 0; i < kSkinnyGroupMax; ++i) {
    if (os[i]->size != size_t(m) * n) throw std::invalid_argument("matmul output size mismatch");
    ValidateMatmulOperand(*as[i], ao[i], 1, m, k, false, al, 0);
    ValidateMatmulOperand(*bs[i], bo[i], 1, k, n, false, bl, 0);
    for (int j = 0; j < kSkinnyGroupMax; ++j)
      if (os[i]->ptr == as[j]->ptr || os[i]->ptr == bs[j]->ptr || (j != i && os[i]->ptr == os[j]->ptr))
        throw std::invalid_argument("matmul grouped: outputs must not alias the operands or each other");
  }
  const bool e3r = m == 1;
  const size_t problems = same_plan ? 1 : kSkinnyGroupMax;
  const SkinnyPlan plan = e3r ? Skinny2PlanFor(problems, k, n, SkinnyMultiprocessors())
                              : SkinnyPlanFor(problems, k, n, SkinnyMultiprocessors());
  const size_t strips = (size_t(n) + kSkinnyColumns - 1) / kSkinnyColumns;
  const size_t workspace_floats = MatmulCheckedProduct(MatmulCheckedProduct(kSkinnyGroupMax * plan.splits, m), n);
  if (plan.splits > 65535 || (plan.splits > 1 && workspace_floats > kSkinnyWorkspaceLimit) ||
      (e3r && plan.splits > 1 && kSkinnyGroupMax * strips > kSkinny2Slots)) {
    for (int i = 0; i < kSkinnyGroupMax; ++i)   // outside one launch's limits: three default calls
      MatmulSkinnyImpl(1, large, *as[i], *bs[i], os[i], 1, m, k, n, ao[i], bo[i], false, al, 0, false, bl, 0);
    return;
  }
  bool vec = n % 4 == 0 && bl % 4 == 0;
  SkinnyGroup g;
  for (int i = 0; i < kSkinnyGroupMax; ++i) {
    g.a[i] = as[i]->ptr + ao[i];
    g.b[i] = bs[i]->ptr + bo[i];
    g.out[i] = os[i]->ptr;
    vec = vec && reinterpret_cast<uintptr_t>(g.b[i]) % 16 == 0;
  }
  std::unique_ptr<CudaArray> workspace;
  if (plan.splits > 1) workspace.reset(new CudaArray(workspace_floats));
  float* partial = workspace ? workspace->ptr : nullptr;
  if (m == 1) DispatchGrouped<1>(e3r, vec, g, partial, m, k, n, plan, al, bl);
  else if (m == 2) DispatchGrouped<2>(e3r, vec, g, partial, m, k, n, plan, al, bl);
  else if (m <= 4) DispatchGrouped<4>(e3r, vec, g, partial, m, k, n, plan, al, bl);
  else DispatchGrouped<8>(e3r, vec, g, partial, m, k, n, plan, al, bl);
}
