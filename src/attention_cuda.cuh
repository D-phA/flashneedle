// original portable simt correctness baseline (not fa4 / tensor cores), inside needle::cuda
// one warp per query/key row; 4 warps share each staged K/V or Q/dO tile

__device__ __forceinline__ float AttentionWarpSum(float x) {
  for (int shift = 16; shift; shift /= 2) x += __shfl_down_sync(0xffffffff, x, shift);
  return __shfl_sync(0xffffffff, x, 0);
}

template <int PAD, bool BACKWARD, int FORMAT, typename KVView>
__global__ void AttentionQueryKernel(attention::View q, KVView k,
    KVView v, attention::View go, const float* saved_out,
    const float* saved_lse, float* out, float* stats, attention::Params p) {
  constexpr int ROWS = 4, COLS = PAD > 128 ? 16 : 32, REG = PAD / 32;
  __shared__ float keys[COLS * PAD], values[COLS * PAD];
  const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32 + lane;
  const size_t blocks = (size_t(p.tq) + ROWS - 1) / ROWS;
  const int bh = size_t(blockIdx.x) / blocks;
  const int batch = bh / p.hq, head = bh % p.hq, kvhead = head / (p.hq / p.hkv);
  const int first = (size_t(blockIdx.x) % blocks)*ROWS, query = first + warp;
  const int tk = k.kv_length(batch,p.tk), tq = k.query_length(batch,p.tq);
  const bool valid = query < tq;
  const int span = (tk+p.splits-1)/p.splits, begin = blockIdx.y*span;
  const int end = min(tk,begin+span);
  const size_t row = size_t(blockIdx.y)*attention::QRows(p)+(size_t(batch)*p.hq+head)*p.tq+query;
  float qr[REG], gr[REG], acc[REG];
  float delta = 0.0f, lse = 0.0f, maximum = -CUDART_INF_F, normalizer = 0.0f;
  #pragma unroll
  for (int r = 0; r < REG; ++r) {
    const int c = lane + r*32;
    qr[r] = valid && c < p.d ? q.get_typed<FORMAT>(batch,head,query,c) : 0.0f;
    acc[r] = 0.0f;
    if constexpr (BACKWARD) {
      gr[r] = valid && c < p.d ? go.get_typed<0>(batch,head,query,c) : 0.0f;
      if (valid && c < p.d) delta += gr[r]*saved_out[row*p.d+c];
    }
  }
  if constexpr (BACKWARD) {
    delta = AttentionWarpSum(delta);
    if (valid) {
      lse = saved_lse[row];
      if (!lane) stats[row] = delta;
    }
  }
  // all threads (tail rows too) hit both CTA barriers
  const int limit = min(end,p.causal ? tk-tq+first+min(ROWS,max(0,tq-first)) : tk);
  for (int start = begin; start < limit;) {
    const int count = min(COLS, limit-start);
    for (int i = tid; i < COLS*PAD; i += ROWS*32) {
      const int j = i / PAD, c = i % PAD;
      keys[i] = j < count && c < p.d ? k.template get_typed<FORMAT>(batch,kvhead,start+j,c) : 0.0f;
      values[i] = j < count && c < p.d ? v.template get_typed<FORMAT>(batch,kvhead,start+j,c) : 0.0f;
    }
    __syncthreads();
    if (valid) for (int j = 0; j < count; ++j) {
      if (p.causal && start+j > tk-tq+query) break;
      float dot = 0.0f;
      #pragma unroll
      for (int r = 0; r < REG; ++r) dot += qr[r]*keys[j*PAD+lane+r*32];
      const float score = p.scale * AttentionWarpSum(dot);
      if constexpr (BACKWARD) {
        float dp = 0.0f;
        #pragma unroll
        for (int r = 0; r < REG; ++r) dp += gr[r]*values[j*PAD+lane+r*32];
        const float ds = p.scale*expf(score-lse)*(AttentionWarpSum(dp)-delta);
        #pragma unroll
        for (int r = 0; r < REG; ++r) acc[r] += ds*keys[j*PAD+lane+r*32];
      } else {
        const float next_max = fmaxf(maximum, score);
        const float alpha = expf(maximum-next_max), weight = expf(score-next_max);
        normalizer = alpha*normalizer + weight;
        #pragma unroll
        for (int r = 0; r < REG; ++r) acc[r] = alpha*acc[r] + weight*values[j*PAD+lane+r*32];
        maximum = next_max;
      }
    }
    __syncthreads();
    start += count;
  }
  if (query < p.tq) {
    #pragma unroll
    for (int r = 0; r < REG; ++r) {
      const int c = lane + r*32;
      if (c < p.d) out[row*p.d+c] = BACKWARD ? acc[r] : (normalizer > 0 ? acc[r]/normalizer : 0);
    }
    if constexpr (!BACKWARD) if (!lane) stats[row] = normalizer > 0 ? maximum+logf(normalizer) : -CUDART_INF_F;
  }
}

template <int PAD, int FORMAT>
__global__ void AttentionKVKernel(attention::View q, attention::View k,
    attention::View v, attention::View go, const float* lse, const float* delta,
    float* dk, float* dv, attention::Params p) {
  constexpr int ROWS = 4, COLS = PAD > 128 ? 16 : 32, REG = PAD / 32;
  __shared__ float queries[COLS*PAD], grads[COLS*PAD], normalizers[COLS], deltas[COLS];
  const int lane = threadIdx.x, warp = threadIdx.y, tid = warp*32+lane;
  const size_t blocks = (size_t(p.tk)+ROWS-1)/ROWS;
  const int bh = size_t(blockIdx.x)/blocks, batch = bh/p.hkv, kvhead = bh%p.hkv;
  const int first = (size_t(blockIdx.x)%blocks)*ROWS, key = first+warp;
  const bool valid = key < p.tk;
  float kr[REG], vr[REG], dkr[REG], dvr[REG];
  #pragma unroll
  for (int r = 0; r < REG; ++r) {
    const int c = lane+r*32;
    kr[r] = valid && c < p.d ? k.template get_typed<FORMAT>(batch,kvhead,key,c) : 0.0f;
    vr[r] = valid && c < p.d ? v.template get_typed<FORMAT>(batch,kvhead,key,c) : 0.0f;
    dkr[r] = dvr[r] = 0.0f;
  }
  const int group = p.hq/p.hkv;
  for (int head = kvhead*group; head < (kvhead+1)*group; ++head) {
    const int earliest = p.causal ? max(0, first-(p.tk-p.tq)) : 0;
    for (int start = earliest; start < p.tq;) {
      const int count = min(COLS,p.tq-start);
      for (int i = tid; i < COLS*PAD; i += ROWS*32) {
        const int j = i/PAD, c = i%PAD;
        queries[i] = j < count && c < p.d ? q.get_typed<FORMAT>(batch,head,start+j,c) : 0.0f;
        grads[i] = j < count && c < p.d ? go.get_typed<0>(batch,head,start+j,c) : 0.0f;
      }
      if (tid < count) {
        const size_t row = (size_t(batch)*p.hq+head)*p.tq+start+tid;
        normalizers[tid] = lse[row];
        deltas[tid] = delta[row];
      }
      __syncthreads();
      if (valid) for (int j = 0; j < count; ++j) {
        if (p.causal && key > p.tk-p.tq+start+j) continue;
        float dot = 0.0f, dp = 0.0f;
        #pragma unroll
        for (int r = 0; r < REG; ++r) {
          dot += kr[r]*queries[j*PAD+lane+r*32];
          dp += vr[r]*grads[j*PAD+lane+r*32];
        }
        const float prob = expf(p.scale*AttentionWarpSum(dot)-normalizers[j]);
        const float ds = p.scale*prob*(AttentionWarpSum(dp)-deltas[j]);
        #pragma unroll
        for (int r = 0; r < REG; ++r) {
          dkr[r] += ds*queries[j*PAD+lane+r*32];
          dvr[r] += prob*grads[j*PAD+lane+r*32];
        }
      }
      __syncthreads();
      start += count;
    }
  }
  if (valid) {
    const size_t row = ((size_t(batch)*p.hkv+kvhead)*p.tk+key)*p.d;
    #pragma unroll
    for (int r = 0; r < REG; ++r) {
      const int c = lane+r*32;
      if (c < p.d) { dk[row+c] = dkr[r]; dv[row+c] = dvr[r]; }
    }
  }
}

template <int PAD, bool BACKWARD, int FORMAT, typename KVView>
void LaunchAttention(attention::View q, KVView k, KVView v,
    attention::View go, const float* saved_out, const float* saved_lse,
    float* out, float* stats, float* dk, float* dv, attention::Params p) {
  const size_t qblocks = size_t(p.batch)*p.hq*((size_t(p.tq)+3)/4);
  const size_t kblocks = size_t(p.batch)*p.hkv*((size_t(p.tk)+3)/4);
  if (qblocks > INT_MAX || kblocks > INT_MAX)
    throw std::invalid_argument("attention launch exceeds CUDA grid limit");
  AttentionQueryKernel<PAD, BACKWARD, FORMAT><<<dim3(unsigned(qblocks),p.splits),dim3(32,4), 0, NeedleStream()>>>(
      q,k,v,go,saved_out,saved_lse,out,stats,p);
  CheckCuda(cudaGetLastError());
  if constexpr (BACKWARD) {
    // same stream: delta and dQ finish before dK/dV read delta
    AttentionKVKernel<PAD, FORMAT><<<unsigned(kblocks),dim3(32,4), 0, NeedleStream()>>>(q,k,v,go,saved_lse,stats,dk,dv,p);
    CheckCuda(cudaGetLastError());
  }
}

template <bool BACKWARD, int FORMAT, typename KVView>
void DispatchAttentionFormat(attention::View q, KVView k, KVView v,
    attention::View go, const float* saved_out, const float* saved_lse,
    float* out, float* stats, float* dk, float* dv, attention::Params p) {
  if (p.d > 256) throw std::invalid_argument("CUDA flash_attention supports head dimensions up to 256");
  if (p.d <= 32) LaunchAttention<32,BACKWARD,FORMAT>(q,k,v,go,saved_out,saved_lse,out,stats,dk,dv,p);
  else if (p.d <= 64) LaunchAttention<64,BACKWARD,FORMAT>(q,k,v,go,saved_out,saved_lse,out,stats,dk,dv,p);
  else if (p.d <= 128) LaunchAttention<128,BACKWARD,FORMAT>(q,k,v,go,saved_out,saved_lse,out,stats,dk,dv,p);
  else LaunchAttention<256,BACKWARD,FORMAT>(q,k,v,go,saved_out,saved_lse,out,stats,dk,dv,p);
}

// resolve precision once on the host, so the fp32 inner loops have no runtime
// format branch or low-precision conversion
template <bool BACKWARD, typename KVView>
void DispatchAttention(attention::View q, KVView k, KVView v,
    attention::View go, const float* saved_out, const float* saved_lse,
    float* out, float* stats, float* dk, float* dv, attention::Params p) {
  if (q.format == 0) DispatchAttentionFormat<BACKWARD,0>(q,k,v,go,saved_out,saved_lse,out,stats,dk,dv,p);
  else if (q.format == 1) DispatchAttentionFormat<BACKWARD,1>(q,k,v,go,saved_out,saved_lse,out,stats,dk,dv,p);
  else DispatchAttentionFormat<BACKWARD,2>(q,k,v,go,saved_out,saved_lse,out,stats,dk,dv,p);
}

void FlashAttentionForward(const CudaArray& q, const CudaArray& k, const CudaArray& v,
    CudaArray* out, CudaArray* lse, std::vector<int64_t> dims, std::vector<int64_t> qs,
    std::vector<int64_t> ks, std::vector<int64_t> vs,
    size_t qo, size_t ko, size_t vo, bool causal, float scale) {
  const auto p = attention::MakeParams(dims,causal,scale);
  const auto qv = attention::MakeView(q,attention::QShape(p),qs,qo);
  const auto kv = attention::MakeView(k,attention::KVShape(p),ks,ko);
  const auto vv = attention::MakeView(v,attention::KVShape(p),vs,vo);
  attention::CheckSize(*out,attention::QRows(p)*p.d);
  attention::CheckSize(*lse,attention::QRows(p));
  DispatchAttention<false>(qv,kv,vv,{},nullptr,nullptr,out->ptr,lse->ptr,nullptr,nullptr,p);
}

void FlashAttentionBackward(const CudaArray& q, const CudaArray& k, const CudaArray& v,
    const CudaArray& out, const CudaArray& lse, const CudaArray& dout,
    CudaArray* dq, CudaArray* dk, CudaArray* dv, CudaArray* delta,
    std::vector<int64_t> gs, size_t go, std::vector<int64_t> dims,
    std::vector<int64_t> qs, std::vector<int64_t> ks, std::vector<int64_t> vs,
    size_t qo, size_t ko, size_t vo, bool causal, float scale) {
  const auto p = attention::MakeParams(dims,causal,scale);
  const auto qv = attention::MakeView(q,attention::QShape(p),qs,qo);
  const auto kv = attention::MakeView(k,attention::KVShape(p),ks,ko);
  const auto vv = attention::MakeView(v,attention::KVShape(p),vs,vo);
  const auto gv = attention::MakeView(dout,attention::QShape(p),gs,go);
  attention::CheckSize(out,attention::QRows(p)*p.d);
  attention::CheckSize(lse,attention::QRows(p));
  attention::CheckSize(*dq,out.size);
  attention::CheckSize(*dk,attention::KVRows(p)*p.d);
  attention::CheckSize(*dv,dk->size);
  attention::CheckSize(*delta,lse.size);
  DispatchAttention<true>(qv,kv,vv,gv,out.ptr,lse.ptr,dq->ptr,delta->ptr,dk->ptr,dv->ptr,p);
}
