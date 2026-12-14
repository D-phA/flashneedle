// fused linear epilogue: bias add, relu and residual add done in the gemm's store
// included inside needle::cuda before matmul_cuda.cuh
// saves the separate bias/relu/residual kernels (launches + traffic). the cached-model gemms
// (skinny2/skinny for M <= 8, wide, pipeline) apply this to each finished sum v at index i, col c:
//     v = v + bias[c];  v = fmaxf(v, 0);  v = residual[i] + v;
// each step only if requested. other layouts run the plain gemm, then EpilogueKernel in place.
// numerics: same fp32 ops in the same order as the unfused kernels, so bit-identical outputs.
// NEEDLE_LINEAR_EPILOGUE: decode (default, only calls with <= 8 rows), fused (all eligible), unfused

struct Epilogue {
  const float* bias = nullptr;       // n values at stride 1, broadcast over rows
  const float* residual = nullptr;   // compact, the output's shape: indexed like the output
  bool relu = false;
  __host__ __device__ bool active() const { return bias != nullptr || residual != nullptr || relu; }
};

__device__ __forceinline__ float EpilogueValue(const Epilogue& e, float v, size_t index, size_t column) {
  if (e.bias) v = v + e.bias[column];
  if (e.relu) v = fmaxf(v, 0.0f);
  if (e.residual) v = e.residual[index] + v;
  return v;
}

// same expression over a finished product, in place (layouts without a fused store)
__global__ void EpilogueKernel(float* out, size_t count, size_t n, Epilogue e) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    out[i] = EpilogueValue(e, out[i], i, i % n);
}

inline void LaunchEpilogue(float* out, size_t count, size_t n, const Epilogue& e) {
  if (!count || !n || !e.active()) return;
  const unsigned blocks = unsigned(std::min<size_t>((count + 255) / 256, 65535));
  EpilogueKernel<<<blocks, 256, 0, NeedleStream()>>>(out, count, n, e);
  CheckCuda(cudaGetLastError());
}
// epilogue for launch chunk `first` (items of m x n outputs): residual moves with the output
inline Epilogue EpilogueChunk(Epilogue e, size_t first, size_t m, size_t n) {
  if (e.residual) e.residual += first * m * n;
  return e;
}
