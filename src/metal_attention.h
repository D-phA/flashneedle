// ---------------------------------------------------------------------------
// fused attention, same binding signature as the cpu/cuda backends
// ---------------------------------------------------------------------------
// shared host-side checks + param packing for the attention kernels
AttnParams PackAttention(const attention::Params& p, const MetalArray& q, const MetalArray& k,
                         const MetalArray& v, const std::vector<int64_t>& qs,
                         const std::vector<int64_t>& ks, const std::vector<int64_t>& vs,
                         size_t qo, size_t ko, size_t vo) {
  // shared checks: shape, gqa grouping, causal tq <= tk, bounds
  attention::MakeView(q, attention::QShape(p), qs, qo);
  attention::MakeView(k, attention::KVShape(p), ks, ko);
  attention::MakeView(v, attention::KVShape(p), vs, vo);
  if (p.d > 256) throw std::invalid_argument("Metal flash_attention supports head dimensions up to 256");
  AttnParams ap{};
  ap.batch = p.batch; ap.hq = p.hq; ap.hkv = p.hkv; ap.tq = p.tq; ap.tk = p.tk; ap.d = p.d;
  ap.causal = p.causal; ap.scale = p.scale;
  ap.qo = CheckedU32(qo, "offset"); ap.ko = CheckedU32(ko, "offset"); ap.vo = CheckedU32(vo, "offset");
  for (int i = 0; i < 4; ++i) {
    ap.qs[i] = CheckedU32(size_t(qs[i]), "stride");
    ap.ks[i] = CheckedU32(size_t(ks[i]), "stride");
    ap.vs[i] = CheckedU32(size_t(vs[i]), "stride");
  }
  return ap;
}

// kernel suffix for the head-dim bucket (d16 ... d256)
const char* DimBucket(int d) {
  return d <= 16 ? "d16" : d <= 32 ? "d32" : d <= 64 ? "d64" : d <= 128 ? "d128" : "d256";
}

void FlashAttentionForward(const MetalArray& q, const MetalArray& k, const MetalArray& v,
                           MetalArray* out, MetalArray* lse, std::vector<int64_t> dims,
                           std::vector<int64_t> qs, std::vector<int64_t> ks,
                           std::vector<int64_t> vs, size_t qo, size_t ko, size_t vo, bool causal,
                           float scale) {
  const auto p = attention::MakeParams(dims, causal, scale);
  const AttnParams ap = PackAttention(p, q, k, v, qs, ks, vs, qo, ko, vo);
  attention::CheckSize(*out, attention::QRows(p) * p.d);
  attention::CheckSize(*lse, attention::QRows(p));
  const std::string kernel = std::string("flash_forward_") + DimBucket(p.d);
  const MTLSize grid = MTLSizeMake((p.tq + 31) / 32, p.hq, p.batch);  // 32 query rows per group
  Launch(kernel.c_str()).Buffer(q).Buffer(k).Buffer(v).Buffer(*out).Buffer(*lse).Bytes(ap)
      .Groups(grid, 128);
}

void FlashAttentionBackward(const MetalArray& q, const MetalArray& k, const MetalArray& v,
                            const MetalArray& out, const MetalArray& lse, const MetalArray& dout,
                            MetalArray* dq, MetalArray* dk, MetalArray* dv, MetalArray* delta,
                            std::vector<int64_t> gs, size_t go, std::vector<int64_t> dims,
                            std::vector<int64_t> qs, std::vector<int64_t> ks,
                            std::vector<int64_t> vs, size_t qo, size_t ko, size_t vo, bool causal,
                            float scale) {
  const auto p = attention::MakeParams(dims, causal, scale);
  AttnParams ap = PackAttention(p, q, k, v, qs, ks, vs, qo, ko, vo);
  attention::MakeView(dout, attention::QShape(p), gs, go);
  attention::CheckSize(out, attention::QRows(p) * p.d);
  attention::CheckSize(lse, attention::QRows(p));
  attention::CheckSize(*dq, out.size);
  attention::CheckSize(*dk, attention::KVRows(p) * p.d);
  attention::CheckSize(*dv, dk->size);
  attention::CheckSize(*delta, lse.size);
  ap.go = CheckedU32(go, "offset");
  for (int i = 0; i < 4; ++i) ap.gs[i] = CheckedU32(size_t(gs[i]), "stride");
  const std::string bucket = DimBucket(p.d);
  // pass 1 writes delta; serial encoder orders it before pass 2 reads it
  Launch(("flash_backward_dq_" + bucket).c_str())
      .Buffer(q).Buffer(k).Buffer(v).Buffer(out).Buffer(lse).Buffer(dout).Buffer(*dq).Buffer(*delta)
      .Bytes(ap).Groups(MTLSizeMake((p.tq + 31) / 32, p.hq, p.batch), 128);
  Launch(("flash_backward_dkv_" + bucket).c_str())
      .Buffer(q).Buffer(k).Buffer(v).Buffer(lse).Buffer(*delta).Buffer(dout).Buffer(*dk).Buffer(*dv)
      .Bytes(ap).Groups(MTLSizeMake((p.tk + 31) / 32, p.hkv, p.batch), 128);
}
