R"MSL(
// ---------------------------------------------------------------------------
// persistent kv cache (inference), contiguous or paged, split-kv decode.
// layouts: contiguous [B][Hkv][capacity][D]; paged [page][Hkv][page_size][D] + per-slot page table.
// attention = same 4-lanes-per-row online softmax, k/v read through the cache index.
// split-kv: grid z = (slot, split), each split writes partial O + lse, cache_merge combines exactly
// ---------------------------------------------------------------------------
struct CacheParams {
  uint batch, heads, dim, capacity, page_size, max_pages, paged;
  uint hq, tq;        // query heads and padded query rows per slot
  uint causal;
  float scale;
  uint splits;
  uint count;         // append: tokens in the input tensor
  uint qo, ko, vo;
  uint qs[4], ks[4], vs[4];
  uint format;        // 0 FP32, 1 FP16, 2 BF16, 3 INT8 storage
  uint qformat;       // 0/1/2: query rounding before attention (16-bit modes)
  uint group_size, groups;  // INT8 scale groups along the head dimension
};

// load one cached element as fp32, any storage format
static inline float cache_load(constant CacheParams& p, device const float* X32,
                               device const ushort* X16, device const char* X8,
                               device const float* XS, ulong at, uint c) {
  if (p.format == 0) return X32[at];
  if (p.format == 3) return float(X8[at]) * XS[(at / p.dim) * p.groups + c / p.group_size];
  return unpack16(X16[at], p.format);
}

static inline ulong cache_index(constant CacheParams& p, device const int* table,
                                uint b, uint h, uint t, uint c) {
  if (p.paged) {
    const uint page = uint(table[b * p.max_pages + t / p.page_size]);
    return ((ulong(page) * p.heads + h) * p.page_size + t % p.page_size) * p.dim + c;
  }
  return ((ulong(b) * p.heads + h) * p.capacity + t) * p.dim + c;
}

// one thread per (slot, head, token, channel); lengths already include the new tokens,
// so token t goes to lengths[b] - amounts[b] + t
kernel void cache_append(device const float* K [[buffer(0)]],
                         device const float* V [[buffer(1)]],
                         device float* CK [[buffer(2)]],
                         device float* CV [[buffer(3)]],
                         device const int* lengths [[buffer(4)]],
                         device const int* amounts [[buffer(5)]],
                         device const int* table [[buffer(6)]],
                         constant CacheParams& p [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
  const uint c = i % p.dim;
  uint x = i / p.dim;
  const uint t = x % p.count;
  x /= p.count;
  const uint h = x % p.heads, b = x / p.heads;
  if (t >= uint(amounts[b])) return;
  const uint position = uint(lengths[b]) - uint(amounts[b]) + t;
  const ulong dst = cache_index(p, table, b, h, position, c);
  CK[dst] = K[p.ko + ulong(b) * p.ks[0] + ulong(h) * p.ks[1] + ulong(t) * p.ks[2] + ulong(c) * p.ks[3]];
  CV[dst] = V[p.vo + ulong(b) * p.vs[0] + ulong(h) * p.vs[1] + ulong(t) * p.vs[2] + ulong(c) * p.vs[3]];
}

template <uint DPT, uint KT>
static inline void cache_attend_body(device const float* Q, device const float* CK,
    device const float* CV, device const int* lengths, device const int* queries,
    device const int* table, device float* O, device float* LSE, constant CacheParams& p,
    device const ushort* K16, device const ushort* V16, device const char* K8,
    device const char* V8, device const float* KS, device const float* VS,
    threadgroup float* Ks, threadgroup float* Vs, uint3 group, uint tid) {
  constexpr uint DPAD = DPT * FA_QUAD;
  const uint sub = tid % FA_QUAD;
  const uint first = group.x * FA_ROWS;
  const uint query = first + tid / FA_QUAD;
  const uint head = group.y;
  const uint batch = group.z / p.splits, split = group.z % p.splits;
  const uint kvhead = head / (p.hq / p.heads);
  const uint tk = uint(lengths[batch]), tq = uint(queries[batch]);
  const bool valid = query < tq;

  float q[DPT], acc[DPT];
  const ulong qbase = p.qo + ulong(batch) * p.qs[0] + ulong(head) * p.qs[1] + ulong(query) * p.qs[2];
  for (uint r = 0; r < DPT; ++r) {
    const uint c = sub + FA_QUAD * r;
    q[r] = (valid && c < p.dim) ? round16(Q[qbase + ulong(c) * p.qs[3]], p.qformat) : 0.0f;
    acc[r] = 0.0f;
  }
  float running_max = -INFINITY, normalizer = 0.0f;
  // this split's key range, then the causal limit (queries = last tq cached tokens)
  const uint span = (tk + p.splits - 1) / p.splits;
  const uint begin = min(tk, split * span), end = min(tk, begin + span);
  const uint shift = tk - min(tq, tk);
  uint limit = p.causal ? min(end, shift + min(tq, first + FA_ROWS)) : end;
  if (first >= tq) limit = begin;  // whole threadgroup is padding rows (uniform branch)

  for (uint start = begin; start < limit; start += KT) {
    const uint count = min(KT, limit - start);
    for (uint e = tid; e < KT * DPAD; e += FA_THREADS) {
      const uint j = e / DPAD, c = e % DPAD;
      const bool inside = j < count && c < p.dim;
      const ulong at = inside ? cache_index(p, table, batch, kvhead, start + j, c) : 0;
      Ks[e] = inside ? cache_load(p, CK, K16, K8, KS, at, c) : 0.0f;
      Vs[e] = inside ? cache_load(p, CV, V16, V8, VS, at, c) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[KT];
    float tile_max = -INFINITY;
    for (uint j = 0; j < KT; ++j) {
      float dot = 0.0f;
      for (uint r = 0; r < DPT; ++r) dot = fma(q[r], Ks[j * DPAD + sub + FA_QUAD * r], dot);
      dot += simd_shuffle_xor(dot, ushort(1));
      dot += simd_shuffle_xor(dot, ushort(2));
      const bool visible = valid && j < count && (p.causal == 0 || start + j <= shift + query);
      s[j] = visible ? p.scale * dot : -INFINITY;
      tile_max = max(tile_max, s[j]);
    }
    const float next_max = max(running_max, tile_max);
    if (next_max != -INFINITY) {
      const float alpha = exp(running_max - next_max);
      normalizer *= alpha;
      for (uint r = 0; r < DPT; ++r) acc[r] *= alpha;
      for (uint j = 0; j < KT; ++j) {
        const float w = exp(s[j] - next_max);
        normalizer += w;
        for (uint r = 0; r < DPT; ++r) acc[r] = fma(w, Vs[j * DPAD + sub + FA_QUAD * r], acc[r]);
      }
      running_max = next_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (query < p.tq) {  // padded rows are written too: zero output, -inf log-sum-exp
    const ulong rows = ulong(p.batch) * p.hq * p.tq;
    const ulong row = ulong(split) * rows + (ulong(batch) * p.hq + head) * p.tq + query;
    for (uint r = 0; r < DPT; ++r) {
      const uint c = sub + FA_QUAD * r;
      if (c < p.dim) O[row * p.dim + c] = normalizer > 0.0f ? acc[r] / normalizer : 0.0f;
    }
    if (sub == 0) LSE[row] = normalizer > 0.0f ? running_max + log(normalizer) : -INFINITY;
  }
}

#define CACHE_ATTEND(SUFFIX, DPT, KT)                                                  \
[[max_total_threads_per_threadgroup(128)]]                                             \
kernel void cache_attend_##SUFFIX(device const float* Q [[buffer(0)]],                 \
    device const float* CK [[buffer(1)]], device const float* CV [[buffer(2)]],        \
    device const int* lengths [[buffer(3)]], device const int* queries [[buffer(4)]],  \
    device const int* table [[buffer(5)]], device float* O [[buffer(6)]],              \
    device float* LSE [[buffer(7)]], constant CacheParams& p [[buffer(8)]],            \
    device const ushort* K16 [[buffer(9)]], device const ushort* V16 [[buffer(10)]],   \
    device const char* K8 [[buffer(11)]], device const char* V8 [[buffer(12)]],        \
    device const float* KS [[buffer(13)]], device const float* VS [[buffer(14)]],      \
    uint3 group [[threadgroup_position_in_grid]],                                      \
    uint tid [[thread_index_in_threadgroup]]) {                                        \
  threadgroup float Ks[KT * DPT * FA_QUAD];                                            \
  threadgroup float Vs[KT * DPT * FA_QUAD];                                            \
  cache_attend_body<DPT, KT>(Q, CK, CV, lengths, queries, table, O, LSE, p,            \
                             K16, V16, K8, V8, KS, VS, Ks, Vs, group, tid);            \
}
CACHE_ATTEND(d16, 4, 32)
CACHE_ATTEND(d32, 8, 32)
CACHE_ATTEND(d64, 16, 32)
CACHE_ATTEND(d128, 32, 16)
CACHE_ATTEND(d256, 64, 8)
#undef CACHE_ATTEND

// exact split-kv merge: O = sum_s exp(lse_s - M) O_s / sum_s exp(lse_s - M)
kernel void cache_merge(device const float* partial [[buffer(0)]],
                        device const float* stats [[buffer(1)]],
                        device float* O [[buffer(2)]],
                        device float* LSE [[buffer(3)]],
                        constant uint& rows [[buffer(4)]],
                        constant uint& dim [[buffer(5)]],
                        constant uint& splits [[buffer(6)]],
                        uint i [[thread_position_in_grid]]) {
  const uint row = i / dim, c = i % dim;
  float maximum = -INFINITY, denominator = 0.0f, sum = 0.0f;
  for (uint s = 0; s < splits; ++s) maximum = max(maximum, stats[ulong(s) * rows + row]);
  if (maximum != -INFINITY) {
    for (uint s = 0; s < splits; ++s) {
      const float w = exp(stats[ulong(s) * rows + row] - maximum);
      denominator += w;
      sum = fma(w, partial[(ulong(s) * rows + row) * dim + c], sum);
    }
  }
  O[ulong(row) * dim + c] = denominator > 0.0f ? sum / denominator : 0.0f;
  if (c == 0) LSE[row] = denominator > 0.0f ? maximum + log(denominator) : -INFINITY;
}
)MSL"
