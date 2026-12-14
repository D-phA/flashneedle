// ---------------------------------------------------------------------------
// gemm (`gemm` and `gemm_simdgroup_*` in the msl source)
// ---------------------------------------------------------------------------
constexpr uint32_t kGemmTile = 64;
// simdgroup_matrix gemm tile, must match SGM_BM/SGM_BN/SGM_THREADS
constexpr uint32_t kGemmSimdTileM = 64, kGemmSimdTileN = 64;
constexpr NSUInteger kGemmSimdThreads = 128;

// NEEDLE_METAL_MATMUL: "simdgroup" (default, fp32 on simdgroup_matrix) or "scalar" (4x4
// register tiles). read every call so tests can switch it in one process
const char* MetalMatmulKernel() {
  const char* mode = std::getenv("NEEDLE_METAL_MATMUL");
  if (!mode || !*mode) return "simdgroup";
  if (!std::strcmp(mode, "simdgroup")) return "simdgroup";
  if (!std::strcmp(mode, "scalar")) return "scalar";
  throw std::invalid_argument("NEEDLE_METAL_MATMUL must be simdgroup (default) or scalar");
}

void Gemm(const MetalArray& a, const MetalArray& b, MetalArray* out, const GemmParams& p) {
  if (!p.batch || !p.m || !p.n) return;
  if (size_t(p.batch) * p.m * p.n != out->size)
    throw std::invalid_argument("GEMM output size mismatch");
  const char* kernel = MetalMatmulKernel();
  if (!p.k) { Fill(out, 0); return; }
  if (!std::strcmp(kernel, "simdgroup")) {
    static const char* const kNames[4] = {"gemm_simdgroup_nn", "gemm_simdgroup_nt",
                                          "gemm_simdgroup_tn", "gemm_simdgroup_tt"};
    const MTLSize grid = MTLSizeMake((p.n + kGemmSimdTileN - 1) / kGemmSimdTileN,
                                     (p.m + kGemmSimdTileM - 1) / kGemmSimdTileM, p.batch);
    Launch(kNames[2 * (p.at != 0) + (p.bt != 0)])
        .Buffer(a).Buffer(b).Buffer(*out).Bytes(p).Groups(grid, kGemmSimdThreads);
    return;
  }
  const MTLSize grid = MTLSizeMake((p.n + kGemmTile - 1) / kGemmTile,
                                   (p.m + kGemmTile - 1) / kGemmTile, p.batch);
  Launch("gemm").Buffer(a).Buffer(b).Buffer(*out).Bytes(p).Groups(grid, kThreads);
}

void Matmul(const MetalArray& a, const MetalArray& b, MetalArray* out, uint32_t M, uint32_t N,
            uint32_t P) {
  Gemm(a, b, out, {1, M, N, P, 0, 0, 0, 0, N, P, 0, 0});
}

void BatchedMatmul(const MetalArray& a, const MetalArray& b, MetalArray* out, uint32_t batch,
                   uint32_t M, uint32_t N, uint32_t P) {
  Gemm(a, b, out, {batch, M, N, P, 0, 0, 0, 0, N, P, CheckedU32(size_t(M) * N, "batch stride"),
                   CheckedU32(size_t(N) * P, "batch stride")});
}

// same contract as cuda matmul_view: per-operand offset, transpose, leading dim, batch stride
// (stride 0 = broadcast one matrix over the batch)
void MatmulView(const MetalArray& a, const MetalArray& b, MetalArray* out, uint32_t batch,
                uint32_t m, uint32_t k, uint32_t n, size_t ao, size_t bo, bool at, size_t al,
                size_t ast, bool bt, size_t bl, size_t bst) {
  Gemm(a, b, out, {batch, m, k, n, CheckedU32(ao, "GEMM offset"), CheckedU32(bo, "GEMM offset"),
                   uint32_t(at), uint32_t(bt), CheckedU32(al, "leading dimension"),
                   CheckedU32(bl, "leading dimension"), CheckedU32(ast, "batch stride"),
                   CheckedU32(bst, "batch stride")});
}
