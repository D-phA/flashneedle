// original synchronous tensor core candidate (not a fa4 blackwell pipeline)
// QK and PV via 16x16x16 WMMA w/ fp32 accumulators, 4 warps x 16 query rows.
// streaming softmax keeps O(T*D) state; P gets rounded to the 16-bit operand format for PV
template <typename T, int PAD, typename KVView>
__global__ void AttentionWMMAKernel(attention::View q, KVView k,
    KVView v, float* out, float* lse, attention::Params p) {
  namespace wmma = nvcuda::wmma;
  constexpr int ROWS = 64, COLS = 16;
  __shared__ __align__(32) T queries[ROWS*PAD], keys[COLS*PAD], values[COLS*PAD];
  __shared__ __align__(32) T probabilities[ROWS*COLS];
  __shared__ __align__(32) float scores[ROWS*COLS], temporary[ROWS*COLS];
  __shared__ float maxima[ROWS], sums[ROWS], alphas[ROWS];
  const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32+lane;
  const size_t blocks = (size_t(p.tq)+ROWS-1)/ROWS;
  const int bh = size_t(blockIdx.x)/blocks, b = bh/p.hq, h = bh%p.hq;
  const int hk = h/(p.hq/p.hkv), first = (size_t(blockIdx.x)%blocks)*ROWS;
  const int tk = k.kv_length(b,p.tk), tq = k.query_length(b,p.tq);
  const int span = (tk+p.splits-1)/p.splits, begin = blockIdx.y*span;
  const int end = min(tk,begin+span);
  for (int x = tid; x < ROWS*PAD; x += 128) {
    const int r = x/PAD, c = x%PAD;
    queries[x] = (first+r < tq && c < p.d ? reinterpret_cast<const T*>(q.packed)[q.index(b,h,first+r,c)] : T(0.0f));
  }
  if (tid < ROWS) { maxima[tid] = -CUDART_INF_F; sums[tid] = 0.0f; }
  wmma::fragment<wmma::accumulator,16,16,16,float> acc[PAD/16];
  #pragma unroll
  for (int c = 0; c < PAD/16; ++c) wmma::fill_fragment(acc[c], 0.0f);
  __syncthreads();
  const int limit = min(end,p.causal ? tk-tq+first+min(ROWS,max(0,tq-first)) : tk);
  for (int start = begin; start < limit; start += COLS) {
    for (int x = tid; x < COLS*PAD; x += 128) {
      const int j = start+x/PAD, c = x%PAD;
      keys[x] = (j < end && c < p.d ? reinterpret_cast<const T*>(k.packed)[k.index(b,hk,j,c)] : T(0.0f));
      values[x] = (j < end && c < p.d ? reinterpret_cast<const T*>(v.packed)[v.index(b,hk,j,c)] : T(0.0f));
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator,16,16,16,float> dot;
    wmma::fill_fragment(dot,0.0f);
    #pragma unroll
    for (int c = 0; c < PAD; c += 16) {
      wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major> a;
      wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::col_major> bt;
      wmma::load_matrix_sync(a, queries+warp*16*PAD+c, PAD);
      wmma::load_matrix_sync(bt, keys+c, PAD);
      wmma::mma_sync(dot,a,bt,dot);
    }
    wmma::store_matrix_sync(scores+warp*256,dot,16,wmma::mem_row_major);
    __syncthreads();
    // one thread per row; all tile scores live in smem
    if (tid < ROWS) {
      const bool valid = first+tid < tq;
      float maximum = maxima[tid];
      for (int j = 0; j < COLS; ++j) {
        const bool visible = valid && start+j < end && (!p.causal || start+j <= tk-tq+first+tid);
        scores[tid*COLS+j] = visible ? p.scale*scores[tid*COLS+j] : -CUDART_INF_F;
        maximum = fmaxf(maximum,scores[tid*COLS+j]);
      }
      const float alpha = valid && isfinite(maximum) ? expf(maxima[tid]-maximum) : 0.0f;
      float normalizer = sums[tid]*alpha;
      for (int j = 0; j < COLS; ++j) {
        const float weight = valid && isfinite(maximum) ? expf(scores[tid*COLS+j]-maximum) : 0.0f;
        normalizer += weight;
        probabilities[tid*COLS+j] = T(weight);
      }
      alphas[tid] = alpha; sums[tid] = normalizer; maxima[tid] = maximum;
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a,16,16,16,T,wmma::row_major> a;
    wmma::load_matrix_sync(a,probabilities+warp*256,16);
    #pragma unroll
    for (int c = 0; c < PAD/16; ++c) {
      // WMMA fragment element->row mapping is unspecified, so rescale through
      // warp-private smem instead of relying on the layout
      float* tile = temporary+warp*256;
      wmma::store_matrix_sync(tile,acc[c],16,wmma::mem_row_major);
      __syncwarp();
      for (int x = lane; x < 256; x += 32) tile[x] *= alphas[warp*16+x/16];
      __syncwarp();
      wmma::load_matrix_sync(acc[c],tile,16,wmma::mem_row_major);
      wmma::fragment<wmma::matrix_b,16,16,16,T,wmma::row_major> vb;
      wmma::load_matrix_sync(vb,values+c*16,PAD);
      wmma::mma_sync(acc[c],a,vb,acc[c]);
      __syncwarp();
    }
    __syncthreads();
  }
  #pragma unroll
  for (int c = 0; c < PAD/16; ++c) {
    float* tile = temporary+warp*256;
    wmma::store_matrix_sync(tile,acc[c],16,wmma::mem_row_major);
    __syncwarp();
    for (int x = lane; x < 256; x += 32) {
      const int r = warp*16+x/16, channel = c*16+x%16;
      if (first+r < p.tq && channel < p.d)
        out[(size_t(blockIdx.y)*attention::QRows(p)+(size_t(b)*p.hq+h)*p.tq+first+r)*p.d+channel] = sums[r] > 0 ? tile[x]/sums[r] : 0;
    }
    __syncwarp();
  }
  if (tid < ROWS && first+tid < p.tq)
    lse[size_t(blockIdx.y)*attention::QRows(p)+(size_t(b)*p.hq+h)*p.tq+first+tid] = sums[tid] > 0 ? maxima[tid]+logf(sums[tid]) : -CUDART_INF_F;
}

template <typename T, typename KVView>
void LaunchAttentionWMMA(attention::View q, KVView k, KVView v,
                         float* out, float* lse, attention::Params p) {
  const size_t blocks = size_t(p.batch)*p.hq*((size_t(p.tq)+63)/64);
  if (blocks > INT_MAX) throw std::invalid_argument("attention launch exceeds CUDA grid limit");
  if (p.d <= 32) AttentionWMMAKernel<T,32><<<dim3(unsigned(blocks),p.splits),dim3(32,4), 0, NeedleStream()>>>(q,k,v,out,lse,p);
  else if (p.d <= 64) AttentionWMMAKernel<T,64><<<dim3(unsigned(blocks),p.splits),dim3(32,4), 0, NeedleStream()>>>(q,k,v,out,lse,p);
  else if (p.d <= 128) AttentionWMMAKernel<T,128><<<dim3(unsigned(blocks),p.splits),dim3(32,4), 0, NeedleStream()>>>(q,k,v,out,lse,p);
  else throw std::invalid_argument("wmma attention supports D <= 128");
  CheckCuda(cudaGetLastError());
}

template <typename KVView>
void DispatchAttentionWMMA(attention::View q, KVView k, KVView v,
                          float* out, float* lse, attention::Params p) {
  if (q.format == 1) LaunchAttentionWMMA<__half>(q,k,v,out,lse,p);
  else {
#if defined(NEEDLE_CUDA_BF16_WMMA)
    LaunchAttentionWMMA<__nv_bfloat16>(q,k,v,out,lse,p);
#else
    throw std::invalid_argument("BF16 WMMA requires a backend built for SM80 or later");
#endif
  }
}
