// original sm100a experiment (tcgen05, fa4-inspired). explicit opt-in only, never auto-selected.
// single CTA, synchronous stages, no TMA/overlap/two-CTA pipeline
#ifdef NEEDLE_CUDA_SM100

__device__ __forceinline__ int SM100Index(int row, int column, int width) {
  // ptx canonical K-major, no swizzle, 16-bit: 8x8 atomic tiles
  return (row/8)*(8*width)+(column/8)*64+(row%8)*8+column%8;
}
__device__ __forceinline__ uint64_t SM100Descriptor(const uint16_t* data, int width) {
  const uint64_t address = __cvta_generic_to_shared(data);
  // LBO = 128 B (next 8 K elements), SBO = 16*width (next 8 rows)
  return ((address & 0x3ffff) >> 4) | (uint64_t(8) << 16) |
         (uint64_t(width) << 32) | (uint64_t(1) << 46);
}
__device__ __forceinline__ uint32_t SM100Instruction(int n, int format) {
  const uint32_t type = format == 2 ? 1 : 0;
  return (1u << 4) | (type << 7) | (type << 10) | (uint32_t(n/8) << 17) | (8u << 24);
}
__device__ __forceinline__ void SM100MMA(uint32_t tmem, uint64_t a, uint64_t b,
                                        uint32_t desc, bool accumulate) {
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;\n"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(tmem), "l"(a), "l"(b), "r"(desc), "r"(int(accumulate)) : "memory");
}
__device__ __forceinline__ void SM100Wait(uint32_t barrier, int phase) {
  asm volatile("{ .reg .pred p; WAIT_LOOP:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_LOOP; }" :: "r"(barrier), "r"(phase) : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ float SM100Load(uint32_t address) {
  float value;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
               : "=f"(value) : "r"(address));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  return value;
}

template <int PAD, typename KVView>
__global__ void AttentionSM100Kernel(attention::View q, KVView k,
    KVView v, float* out, float* lse, attention::Params p) {
  constexpr int ROWS = 128, COLS = 32;
  extern __shared__ __align__(128) uint16_t storage[];
  uint16_t* queries = storage;
  uint16_t* keys = queries+ROWS*PAD;
  uint16_t* values = keys+COLS*PAD;  // transposed: [D, keys], K-major
  uint16_t* probabilities = values+PAD*COLS;
  __shared__ uint32_t tmem_base;
  __shared__ __align__(8) uint64_t barrier;
  const int tid = threadIdx.x, warp = tid/32;
  const uint32_t bar_address = __cvta_generic_to_shared(&barrier);
  if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar_address) : "memory");
  if (warp == 0) {
    const uint32_t address = __cvta_generic_to_shared(&tmem_base);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(address), "r"(PAD) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  const size_t blocks = (size_t(p.tq)+ROWS-1)/ROWS;
  const int bh = size_t(blockIdx.x)/blocks, b = bh/p.hq, h = bh%p.hq;
  const int hk = h/(p.hq/p.hkv), first = (size_t(blockIdx.x)%blocks)*ROWS;
  const int tk = k.kv_length(b,p.tk), tq = k.query_length(b,p.tq);
  const int span = (tk+p.splits-1)/p.splits, begin = blockIdx.y*span;
  const int end = min(tk,begin+span);
  const bool valid = first+tid < tq;
  for (int x = tid; x < ROWS*PAD; x += ROWS) {
    const int r = x/PAD, c = x%PAD;
    queries[SM100Index(r,c,PAD)] = (first+r < tq && c < p.d ? q.packed[q.index(b,h,first+r,c)] : uint16_t(0));
  }
  __syncthreads();
  // each warp reads its own 32 TMEM lanes; every lane passes the SAME base
  // address, the collective load maps lane -> row
  const uint32_t row_base = tmem_base+(uint32_t(warp*32) << 16);
  float maximum = -CUDART_INF_F, normalizer = 0.0f, acc[PAD] = {};
  int phase = 0;
  const int limit = min(end,p.causal ? tk-tq+first+min(ROWS,max(0,tq-first)) : tk);
  for (int start = begin; start < limit; start += COLS) {
    for (int x = tid; x < COLS*PAD; x += ROWS) {
      const int j = x/PAD, c = x%PAD;
      keys[SM100Index(j,c,PAD)] = (start+j < end && c < p.d ? k.packed[k.index(b,hk,start+j,c)] : uint16_t(0));
      values[SM100Index(c,j,COLS)] = (start+j < end && c < p.d ? v.packed[v.index(b,hk,start+j,c)] : uint16_t(0));
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (tid == 0) {
      for (int c = 0; c < PAD; c += 16)
        SM100MMA(tmem_base,SM100Descriptor(queries+SM100Index(0,c,PAD),PAD),
                 SM100Descriptor(keys+SM100Index(0,c,PAD),PAD),SM100Instruction(COLS,q.format),c != 0);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(bar_address) : "memory");
    }
    SM100Wait(bar_address,phase); phase ^= 1;
    float scores[COLS], next_max = maximum;
    #pragma unroll
    for (int j = 0; j < COLS; ++j) {
      const float dot = SM100Load(row_base+j);
      const bool visible = valid && start+j < end && (!p.causal || start+j <= tk-tq+first+tid);
      scores[j] = visible ? dot*p.scale : -CUDART_INF_F;
      next_max = fmaxf(next_max,scores[j]);
    }
    const float alpha = valid && isfinite(next_max) ? expf(maximum-next_max) : 0.0f;
    normalizer *= alpha;
    #pragma unroll
    for (int j = 0; j < COLS; ++j) {
      const float weight = valid && isfinite(next_max) ? expf(scores[j]-next_max) : 0.0f;
      normalizer += weight;
      probabilities[SM100Index(tid,j,COLS)] = attention::Pack16(weight,q.format);
    }
    maximum = next_max;
    // all loads done before any warp lets the producer reuse TMEM
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (tid == 0) {
      for (int c = 0; c < COLS; c += 16)
        SM100MMA(tmem_base,SM100Descriptor(probabilities+SM100Index(0,c,COLS),COLS),
                 SM100Descriptor(values+SM100Index(0,c,COLS),COLS),SM100Instruction(PAD,q.format),c != 0);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(bar_address) : "memory");
    }
    SM100Wait(bar_address,phase); phase ^= 1;
    #pragma unroll
    for (int c = 0; c < PAD; ++c) acc[c] = alpha*acc[c]+SM100Load(row_base+c);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
  }
  if (first+tid < p.tq) {
    const size_t row = size_t(blockIdx.y)*attention::QRows(p)+(size_t(b)*p.hq+h)*p.tq+first+tid;
    for (int c = 0; c < p.d; ++c) out[row*p.d+c] = normalizer > 0 ? acc[c]/normalizer : 0;
    lse[row] = normalizer > 0 ? maximum+logf(normalizer) : -CUDART_INF_F;
  }
  __syncthreads();
  if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                             :: "r"(tmem_base), "r"(PAD) : "memory");
  if (tid == 0) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar_address) : "memory");
}

template <int PAD, typename KVView>
void LaunchAttentionSM100(attention::View q, KVView k, KVView v,
                          float* out, float* lse, attention::Params p) {
  const size_t blocks = size_t(p.batch)*p.hq*((size_t(p.tq)+127)/128);
  if (blocks > INT_MAX) throw std::invalid_argument("attention launch exceeds CUDA grid limit");
  constexpr int shared = 2*(128*PAD+64*PAD+128*32);
  CheckCuda(cudaFuncSetAttribute(AttentionSM100Kernel<PAD,KVView>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
  AttentionSM100Kernel<PAD><<<dim3(unsigned(blocks),p.splits),128,shared, NeedleStream()>>>(q,k,v,out,lse,p);
  CheckCuda(cudaGetLastError());
}
#endif

template <typename KVView>
void DispatchAttentionSM100(attention::View q, KVView k, KVView v,
                            float* out, float* lse, attention::Params p) {
#ifdef NEEDLE_CUDA_SM100
  if (p.d <= 32) LaunchAttentionSM100<32>(q,k,v,out,lse,p);
  else if (p.d <= 64) LaunchAttentionSM100<64>(q,k,v,out,lse,p);
  else if (p.d <= 128) LaunchAttentionSM100<128>(q,k,v,out,lse,p);
  else throw std::invalid_argument("sm100 attention supports D <= 128");
#else
  throw std::invalid_argument("sm100 attention requires NEEDLE_CUDA_ARCH=sm_100a");
#endif
}
