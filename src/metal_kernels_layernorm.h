R"MSL(
// ---------------------------------------------------------------------------
// fused inference layernorm (no grad), mirrors layernorm_cuda.cuh: centered fp32 mean/var,
// separate affine params, strided input. one simdgroup per row, 4 rows per 128 threads
// ---------------------------------------------------------------------------
struct LayerNormParams {
  Layout view;
  uint rows, dim, wo, bo, ws, bs;
  float eps;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void layer_norm_inference(device const float* X [[buffer(0)]],
                                 device const float* W [[buffer(1)]],
                                 device const float* Bv [[buffer(2)]],
                                 device float* O [[buffer(3)]],
                                 constant LayerNormParams& p [[buffer(4)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = group * 4 + sg;
  if (row >= p.rows) return;  // whole simdgroup exits together; no threadgroup barriers
  const long base = strided_index(row * p.dim, p.view);
  const long step = long(p.view.strides[p.view.ndim - 1]);
  float sum = 0.0f;
  for (uint c = lane; c < p.dim; c += 32) sum += X[base + long(c) * step];
  sum = simd_reduce(sum, false);
  const float mean = sum / float(p.dim);
  float variance = 0.0f;
  for (uint c = lane; c < p.dim; c += 32) {
    const float centered = X[base + long(c) * step] - mean;
    const float square = centered * centered;
    variance = variance + square;
  }
  variance = simd_reduce(variance, false);
  const float denominator = sqrt(variance / float(p.dim) + p.eps);
  for (uint c = lane; c < p.dim; c += 32) {
    const float centered = X[base + long(c) * step] - mean;
    const float normalized = centered / denominator;
    const float scaled = normalized * W[p.wo + ulong(c) * p.ws];
    O[ulong(row) * p.dim + c] = scaled + Bv[p.bo + ulong(c) * p.bs];
  }
}
)MSL"
