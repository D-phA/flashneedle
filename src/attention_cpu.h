// scalar reference, fp32 accumulation; views may load fp32/fp16/bf16
template <typename KVView>
void AttentionForwardCPU(attention::View qv, KVView kv, KVView vv,
    float* out_data, float* lse_data, attention::Params p) {
  const bool causal = p.causal;
  constexpr int TILE_K = 32;
  float scores[TILE_K];
  for (int split = 0; split < p.splits; ++split)
  for (int b = 0; b < p.batch; ++b) for (int h = 0; h < p.hq; ++h) {
    const int hk = h / (p.hq / p.hkv);
    const int tk = kv.kv_length(b,p.tk), tq = kv.query_length(b,p.tq);
    const int span = (tk+p.splits-1)/p.splits;
    const int begin = split*span, end = std::min(tk,begin+span);
    for (int i = 0; i < p.tq; ++i) {
      const size_t row = size_t(split)*attention::QRows(p)+(size_t(b)*p.hq+h)*p.tq+i;
      float* acc = out_data + row*p.d;
      std::fill(acc, acc + p.d, 0.0f);
      float maximum = -std::numeric_limits<float>::infinity(), normalizer = 0.0f;
      const int limit = i < tq ? std::min(end,causal ? tk-tq+i+1 : tk) : 0;
      for (int start = begin; start < limit;) {
        const int count = std::min(TILE_K, limit - start);
        float next_max = maximum;
        for (int j = 0; j < count; ++j) {
          float score = 0.0f;
          for (int c = 0; c < p.d; ++c) score += qv.get(b,h,i,c)*kv.get(b,hk,start+j,c);
          scores[j] = p.scale * score;
          next_max = std::max(next_max, scores[j]);
        }
        const float alpha = std::exp(maximum - next_max);
        normalizer *= alpha;
        for (int c = 0; c < p.d; ++c) acc[c] *= alpha;
        for (int j = 0; j < count; ++j) {
          const float w = std::exp(scores[j] - next_max);
          normalizer += w;
          for (int c = 0; c < p.d; ++c) acc[c] += w * vv.get(b,hk,start+j,c);
        }
        maximum = next_max;
        start += count;
      }
      for (int c = 0; c < p.d; ++c) acc[c] = normalizer > 0 ? acc[c]/normalizer : 0;
      lse_data[row] = normalizer > 0 ? maximum+std::log(normalizer) : -std::numeric_limits<float>::infinity();
    }
  }
}
void AttentionBackwardCPU(attention::View qv, attention::View kv, attention::View vv,
    attention::View gv, const float* out_data, const float* lse_data,
    float* dq_data, float* dk_data, float* dv_data, float* delta_data, attention::Params p) {
  const bool causal = p.causal;
  std::fill(dq_data, dq_data + attention::QRows(p)*p.d, 0.0f);
  std::fill(dk_data, dk_data + attention::KVRows(p)*p.d, 0.0f);
  std::fill(dv_data, dv_data + attention::KVRows(p)*p.d, 0.0f);
  for (int b = 0; b < p.batch; ++b) for (int h = 0; h < p.hq; ++h) {
    const int hk = h / (p.hq / p.hkv);
    for (int i = 0; i < p.tq; ++i) {
      const size_t row = (size_t(b)*p.hq + h)*p.tq + i;
      float delta = 0.0f;
      for (int c = 0; c < p.d; ++c) delta += gv.get(b,h,i,c)*out_data[row*p.d+c];
      delta_data[row] = delta;
      const int limit = causal ? p.tk - p.tq + i + 1 : p.tk;
      for (int j = 0; j < limit; ++j) {
        float dot = 0.0f, dp = 0.0f;
        for (int c = 0; c < p.d; ++c) {
          dot += qv.get(b,h,i,c)*kv.get(b,hk,j,c);
          dp += gv.get(b,h,i,c)*vv.get(b,hk,j,c);
        }
        const float prob = std::exp(p.scale*dot - lse_data[row]);
        const float ds = p.scale*prob*(dp - delta);
        const size_t kr = ((size_t(b)*p.hkv + hk)*p.tk+j)*p.d;
        for (int c = 0; c < p.d; ++c) {
          dq_data[row*p.d+c] += ds*kv.get(b,hk,j,c);
          dk_data[kr+c] += ds*qv.get(b,h,i,c);
          dv_data[kr+c] += prob*gv.get(b,h,i,c);
        }
      }
    }
  }
}
// included inside needle::cpu after AlignedArray; the cuda kernels are in attention_cuda.cuh
void FlashAttentionForward(const AlignedArray& q, const AlignedArray& k,
    const AlignedArray& v, AlignedArray* out, AlignedArray* lse,
    std::vector<int64_t> dims, std::vector<int64_t> qs,
    std::vector<int64_t> ks, std::vector<int64_t> vs,
    size_t qo, size_t ko, size_t vo, bool causal, float scale) {
  const auto p = attention::MakeParams(dims, causal, scale);
  const auto qv = attention::MakeView(q, attention::QShape(p), qs, qo);
  const auto kv = attention::MakeView(k, attention::KVShape(p), ks, ko);
  const auto vv = attention::MakeView(v, attention::KVShape(p), vs, vo);
  attention::CheckSize(*out, attention::QRows(p) * p.d);
  attention::CheckSize(*lse, attention::QRows(p));
  AttentionForwardCPU(qv, kv, vv, out->ptr, lse->ptr, p);
}

void FlashAttentionBackward(const AlignedArray& q, const AlignedArray& k,
    const AlignedArray& v, const AlignedArray& out, const AlignedArray& lse,
    const AlignedArray& dout, AlignedArray* dq, AlignedArray* dk, AlignedArray* dv, AlignedArray* deltas,
    std::vector<int64_t> gs, size_t go, std::vector<int64_t> dims,
    std::vector<int64_t> qs, std::vector<int64_t> ks, std::vector<int64_t> vs,
    size_t qo, size_t ko, size_t vo, bool causal, float scale) {
  const auto p = attention::MakeParams(dims, causal, scale);
  const auto qv = attention::MakeView(q, attention::QShape(p), qs, qo);
  const auto kv = attention::MakeView(k, attention::KVShape(p), ks, ko);
  const auto vv = attention::MakeView(v, attention::KVShape(p), vs, vo);
  const auto gv = attention::MakeView(dout, attention::QShape(p), gs, go);
  attention::CheckSize(out, attention::QRows(p)*p.d);
  attention::CheckSize(lse, attention::QRows(p));
  attention::CheckSize(*dq, out.size);
  attention::CheckSize(*dk, attention::KVRows(p)*p.d);
  attention::CheckSize(*dv, dk->size);
  attention::CheckSize(*deltas, lse.size);
  AttentionBackwardCPU(qv, kv, vv, gv, out.ptr, lse.ptr, dq->ptr, dk->ptr, dv->ptr, deltas->ptr, p);
}
