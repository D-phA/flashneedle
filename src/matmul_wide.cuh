// wide: 128 x 128 fp32 gemm tiles for prompt-sized products (M > 8)
// included inside needle::cuda after matmul_cuda.cuh, before matmul_skinny.cuh
// why: the 64 x 64 pipeline kernel does 8 scalar smem loads per 16 FMAs, so smem caps it at
// 2 warp-FMAs/clock (full rate on 64-lane SMs, half on 128-lane ones)
// 256 threads per 128 x 128 tile; thread (ty, tx) of a 16 x 16 grid holds an 8 x 8 block
// (rows 4ty..4ty+3 and 64+4ty.., cols likewise). A is stored K-major so each K step is
// four 16B smem vector reads for 64 FMAs
//   - K goes 8 at a time through 2 smem buffers: next slab's global loads issued before this
//     slab's math, stored after it, one barrier per slab
//   - float4 global loads when all 4 elements exist and the address is 16B aligned, guarded
//     scalars otherwise (offsets, odd leading dims, tails)
// numerics: acc += a[k] * b[k] for k = 0..K-1 from zero, same order as the pipeline kernel,
// so the two agree bit for bit. fp32 throughout. plain (untransposed) A and B only

namespace wide {
constexpr int BM = 128, BN = 128, BK = 8, THREADS = 256;
constexpr int APAD = 4;   // K-major A rows are 132 floats so the transposing stores avoid bank conflicts
}

// one thread's share of a K slab: 4 A elements (row grow, K start+ak..) and 4 B elements
// (K row start+bk, cols gcol..), float4 where possible, guarded scalars otherwise
__device__ __forceinline__ void WideLoad(const float* a, const float* b, size_t m, size_t k, size_t n,
    size_t al, size_t bl, size_t grow, size_t gcol, int ak, int bk, size_t start, float* ra, float* rb) {
  const size_t ka = start + ak;
  const float* pa = a + grow * al + ka;
  if (grow < m && ka + 3 < k && (reinterpret_cast<uintptr_t>(pa) & 15) == 0) {
    const float4 v = *reinterpret_cast<const float4*>(pa);
    ra[0] = v.x; ra[1] = v.y; ra[2] = v.z; ra[3] = v.w;
  } else {
    #pragma unroll
    for (int j = 0; j < 4; ++j) ra[j] = (grow < m && ka + j < k) ? a[grow * al + ka + j] : 0.f;
  }
  const size_t kb = start + bk;
  const float* pb = b + kb * bl + gcol;
  if (kb < k && gcol + 3 < n && (reinterpret_cast<uintptr_t>(pb) & 15) == 0) {
    const float4 v = *reinterpret_cast<const float4*>(pb);
    rb[0] = v.x; rb[1] = v.y; rb[2] = v.z; rb[3] = v.w;
  } else {
    #pragma unroll
    for (int j = 0; j < 4; ++j) rb[j] = (kb < k && gcol + j < n) ? b[kb * bl + gcol + j] : 0.f;
  }
}

// A goes in K-major (as[k][row]); B keeps its layout (bs[k][column])
__device__ __forceinline__ void WideStore(float* as, float* bs, int ar, int ak, int bk, int bc,
    const float* ra, const float* rb) {
  #pragma unroll
  for (int j = 0; j < 4; ++j) as[(ak + j) * (wide::BM + wide::APAD) + ar] = ra[j];
  *reinterpret_cast<float4*>(bs + bk * wide::BN + bc) = make_float4(rb[0], rb[1], rb[2], rb[3]);
}

// EPI: apply epi to each sum before its store
template <bool EPI = false>
__global__ void __launch_bounds__(256, 2) MatmulWideKernel(const float* __restrict__ a,
    const float* __restrict__ b, float* __restrict__ out, size_t m, size_t k, size_t n,
    size_t al, size_t ast, size_t bl, size_t bst, Epilogue epi) {
  using namespace wide;
  __shared__ __align__(16) float as[2][BK][BM + APAD];
  __shared__ __align__(16) float bs[2][BK][BN];
  a += size_t(blockIdx.z) * ast;
  b += size_t(blockIdx.z) * bst;
  out += size_t(blockIdx.z) * m * n;
  if (EPI && epi.residual) epi.residual += size_t(blockIdx.z) * m * n;
  const size_t row0 = size_t(blockIdx.y) * BM, col0 = size_t(blockIdx.x) * BN;
  const int t = threadIdx.x, ty = t / 16, tx = t % 16;
  // loaders: A row t/2 with K offset 4(t%2); B K row t/32 with columns 4(t%32)
  const int ar = t >> 1, ak = (t & 1) * 4, bk = t >> 5, bc = (t & 31) * 4;
  const size_t grow = row0 + ar, gcol = col0 + bc;
  float ra[4], rb[4];

  float acc[8][8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
  }
  const size_t slabs = (k + BK - 1) / BK;
  WideLoad(a, b, m, k, n, al, bl, grow, gcol, ak, bk, 0, ra, rb);
  WideStore(&as[0][0][0], &bs[0][0][0], ar, ak, bk, bc, ra, rb);
  __syncthreads();
  for (size_t slab = 0; slab < slabs; ++slab) {
    const int s = int(slab & 1);
    if (slab + 1 < slabs) WideLoad(a, b, m, k, n, al, bl, grow, gcol, ak, bk, (slab + 1) * BK, ra, rb);
    #pragma unroll
    for (int q = 0; q < BK; ++q) {
      const float4 a0 = *reinterpret_cast<const float4*>(&as[s][q][4 * ty]);
      const float4 a1 = *reinterpret_cast<const float4*>(&as[s][q][64 + 4 * ty]);
      const float4 b0 = *reinterpret_cast<const float4*>(&bs[s][q][4 * tx]);
      const float4 b1 = *reinterpret_cast<const float4*>(&bs[s][q][64 + 4 * tx]);
      const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] += av[i] * bv[j];
      }
    }
    // the other buffer was last read in the previous slab, before the barrier that ended it
    if (slab + 1 < slabs) WideStore(&as[s ^ 1][0][0], &bs[s ^ 1][0][0], ar, ak, bk, bc, ra, rb);
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const size_t r = row0 + (i < 4 ? 4 * ty + i : 64 + 4 * ty + i - 4);
    if (r >= m) continue;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t c = col0 + 64 * h + 4 * tx;
      float* po = out + r * n + c;
      float v[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = acc[i][4 * h + j];
      if (EPI) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (c + j < n) v[j] = EpilogueValue(epi, v[j], r * n + c + j, c + j);
      }
      if (c + 3 < n && (reinterpret_cast<uintptr_t>(po) & 15) == 0) {
        *reinterpret_cast<float4*>(po) = make_float4(v[0], v[1], v[2], v[3]);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (c + j < n) po[j] = v[j];
      }
    }
  }
}

// plain A and B, row-tile count within the grid's y limit
inline bool WideLayoutEligible(bool at, bool bt, size_t m) {
  return !at && !bt && (m + wide::BM - 1) / wide::BM <= 65535;
}

// compare per-SM load of the two grids in 64 x 64 tile units, weighting wide by its measured
// per-SM rate r over the pipeline kernel: wide when 4 * ceil(t128 / SMs) <= r * ceil(t64 / SMs).
// r in twentieths (rate_x20 = 20 r). small grids favour the pipeline kernel (4x the tiles keeps
// more SMs busy). mirrored in tests/test_wide_gemm.py
inline bool WideWorthwhile(size_t batch, size_t m, size_t n, int multiprocessors, int rate_x20 = 40) {
  if (rate_x20 <= 0) return false;
  const size_t sms = size_t(std::max(multiprocessors, 1));
  const size_t wide_tiles = batch * ((m + wide::BM - 1) / wide::BM) * ((n + wide::BN - 1) / wide::BN);
  const size_t parent_tiles = batch * ((m + 63) / 64) * ((n + 63) / 64);
  return 80 * ((wide_tiles + sms - 1) / sms) <= size_t(rate_x20) * ((parent_tiles + sms - 1) / sms);
}

// the 2x only holds on SMs with 128 fp32 lanes (cc 8.6, 8.7, 8.9, 9.0+: L40S, L4),
// where the pipeline kernel's 2 warp-FMAs/clock is half the rate
inline bool WideLanesEligible(int major, int minor) {
  return major > 8 || (major == 8 && minor >= 6);
}

// measured wide/pipeline rate in twentieths: 33 on sm_10x, 40 on other 128-lane SMs, 23 on sm_80
// (64 lanes, only the 16B smem reads help, ~1.2x), 0 elsewhere (unmeasured, keep the pipeline kernel)
inline int WideRateX20(int major, int minor) {
  if (major == 10) return 33;
  if (WideLanesEligible(major, minor)) return 40;
  return major == 8 && minor == 0 ? 23 : 0;
}

inline int WideDeviceRate() {
  static const int rate = [] {
    int device; CheckCuda(cudaGetDevice(&device));
    int major = 0, minor = 0;
    CheckCuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CheckCuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    return WideRateX20(major, minor);
  }();
  return rate;
}

inline bool WideDeviceEligible() { return WideDeviceRate() > 0; }

void LaunchMatmulWide(const CudaArray& a, const CudaArray& b, CudaArray* out,
    size_t batch, size_t m, size_t k, size_t n, size_t ao, size_t bo,
    size_t al, size_t ast, size_t bl, size_t bst, const Epilogue& epi = Epilogue()) {
  const dim3 tiles(unsigned((n + wide::BN - 1) / wide::BN), unsigned((m + wide::BM - 1) / wide::BM));
  for (size_t first = 0; first < batch; first += 65535) {
    const dim3 grid(tiles.x, tiles.y, unsigned(std::min(batch - first, size_t(65535))));
    const Epilogue chunk = EpilogueChunk(epi, first, m, n);
    if (epi.active())
      MatmulWideKernel<true><<<grid, wide::THREADS, 0, NeedleStream()>>>(a.ptr + ao + first * ast,
          b.ptr + bo + first * bst, out->ptr + first * m * n, m, k, n, al, ast, bl, bst, chunk);
    else
      MatmulWideKernel<false><<<grid, wide::THREADS, 0, NeedleStream()>>>(a.ptr + ao + first * ast,
          b.ptr + bo + first * bst, out->ptr + first * m * n, m, k, n, al, ast, bl, bst, chunk);
    CheckCuda(cudaGetLastError());
  }
}
