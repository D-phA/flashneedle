// ---------------------------------------------------------------------------
// fp16/bf16 attention storage (same contract as attention_packed.h).
// q/k/v rounded once into compact 16-bit copies kept for backprop (2 bytes/elem).
// "simt": unpack to fp32 scratch + fp32 kernels; "wmma": attn_mma_* on the 16-bit copies.
// backward is always fp32, so accumulation, outputs and grads stay fp32.
// ---------------------------------------------------------------------------
struct MetalPackedAttention {
  attention::Params params;
  int format;
  size_t qsize, kvsize, nbytes;
  std::string kernel;
  id<MTLBuffer> packed = nil;
  MetalPackedAttention(attention::Params p, int fmt, std::string implementation)
      : params(p), format(fmt), qsize(attention::QRows(p) * p.d), kvsize(attention::KVRows(p) * p.d),
        kernel(std::move(implementation)) {
    nbytes = 2 * (qsize + 2 * kvsize);
    packed = [Context::Get().device() newBufferWithLength:std::max(nbytes, size_t(2)) options:MTLResourceStorageModeShared];
    if (!packed) throw std::bad_alloc();
  }
  size_t offset_bytes(int which) const { return 2 * (which == 0 ? 0 : qsize + (which - 1) * kvsize); }
};

// compact fp32 copies of the rounded q/k/v, rebuilt from the 16-bit state
static void UnpackSaved(const MetalPackedAttention& saved, MetalArray* q, MetalArray* k, MetalArray* v) {
  MetalArray* targets[3] = {q, k, v};
  const uint32_t format = uint32_t(saved.format);
  for (int which = 0; which < 3; ++which) {
    Context& context = Context::Get();
    id<MTLComputeCommandEncoder> encoder = context.Encoder();
    id<MTLComputePipelineState> pipeline = context.Pipeline("unpack16_compact");
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:saved.packed offset:saved.offset_bytes(which) atIndex:0];
    targets[which]->gpu_write = context.OpenSerial();
    [encoder setBuffer:targets[which]->buffer offset:0 atIndex:1];
    [encoder setBytes:&format length:sizeof(format) atIndex:2];
    const size_t n = which == 0 ? saved.qsize : saved.kvsize;
    if (!n) continue;
    [encoder dispatchThreads:MTLSizeMake(n, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(kThreads, pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
    context.Dispatched();
  }
}

std::vector<int64_t> CompactStrides(const std::array<int, 4>& shape) {
  return {int64_t(shape[1]) * shape[2] * shape[3], int64_t(shape[2]) * shape[3], int64_t(shape[3]), 1};
}

// "wmma": pack strided fp32 views into the 16-bit state, then run the simdgroup-matrix forward.
// launch shapes must match ATTN_MMA_BUCKETS in the msl header
static void PackedAttentionMatrixForward(const MetalPackedAttention& saved, const MetalArray& q,
    const MetalArray& k, const MetalArray& v, MetalArray* out, MetalArray* lse,
    const std::vector<int64_t>& qs, const std::vector<int64_t>& ks, const std::vector<int64_t>& vs,
    size_t qo, size_t ko, size_t vo) {
  const auto& p = saved.params;
  struct Bucket { const char* suffix; uint32_t rows, threads; };  // rows = RS * NSG, threads = 32 * NSG
  static const Bucket buckets[] = {{"d32", 64, 128}, {"d64", 64, 128}, {"d128", 64, 256}};
  const Bucket& bucket = p.d <= 32 ? buckets[0] : p.d <= 64 ? buckets[1] : buckets[2];
  const std::string name = std::string(saved.format == 2 ? "attn_mma_bf16_" : "attn_mma_f16_") + bucket.suffix;
  Context& context = Context::Get();
  id<MTLComputePipelineState> pipeline = nil;
  try {
    pipeline = context.Pipeline(name.c_str());
  } catch (const std::runtime_error& error) {
    throw std::invalid_argument(std::string("this Metal device/toolchain cannot run ") + name + " (" +
                                error.what() + "); bfloat16 needs MSL 3.1 (macOS 14+)");
  }
  const MetalArray* sources[3] = {&q, &k, &v};
  const std::vector<int64_t>* strides[3] = {&qs, &ks, &vs};
  const size_t offsets[3] = {qo, ko, vo};
  for (int which = 0; which < 3; ++which) {
    const auto shape = which == 0 ? attention::QShape(p) : attention::KVShape(p);
    PackParams pp{uint32_t(saved.format), uint32_t(shape[0]), uint32_t(shape[1]), uint32_t(shape[2]),
                  uint32_t(shape[3]), CheckedU32(offsets[which], "offset"), {}};
    for (int i = 0; i < 4; ++i) pp.strides[i] = CheckedU32(size_t((*strides[which])[i]), "stride");
    id<MTLComputeCommandEncoder> encoder = context.Encoder();
    id<MTLComputePipelineState> pack = context.Pipeline("pack16_view_packed");
    [encoder setComputePipelineState:pack];
    [encoder setBuffer:sources[which]->buffer offset:0 atIndex:0];
    [encoder setBuffer:saved.packed offset:saved.offset_bytes(which) atIndex:1];
    [encoder setBytes:&pp length:sizeof(pp) atIndex:2];
    const size_t n = which == 0 ? saved.qsize : saved.kvsize;
    [encoder dispatchThreads:MTLSizeMake(n, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(kThreads, pack.maxTotalThreadsPerThreadgroup), 1, 1)];
    context.Dispatched();
  }
  // kernel indexes the compact copies; only dims, causal and scale are read
  AttnParams ap{};
  ap.batch = p.batch; ap.hq = p.hq; ap.hkv = p.hkv; ap.tq = p.tq; ap.tk = p.tk; ap.d = p.d;
  ap.causal = p.causal; ap.scale = p.scale;
  if (pipeline.maxTotalThreadsPerThreadgroup < bucket.threads)
    throw std::runtime_error("Metal kernel cannot run the required threadgroup size");
  id<MTLComputeCommandEncoder> encoder = context.Encoder();
  [encoder setComputePipelineState:pipeline];
  for (int which = 0; which < 3; ++which)
    [encoder setBuffer:saved.packed offset:saved.offset_bytes(which) atIndex:which];
  out->gpu_write = lse->gpu_write = context.OpenSerial();
  [encoder setBuffer:out->buffer offset:0 atIndex:3];
  [encoder setBuffer:lse->buffer offset:0 atIndex:4];
  [encoder setBytes:&ap length:sizeof(ap) atIndex:5];
  [encoder dispatchThreadgroups:MTLSizeMake((p.tq + bucket.rows - 1) / bucket.rows, p.hq, p.batch)
          threadsPerThreadgroup:MTLSizeMake(bucket.threads, 1, 1)];
  context.Dispatched();
}

std::shared_ptr<MetalPackedAttention> PackedAttentionForward(const MetalArray& q, const MetalArray& k,
    const MetalArray& v, MetalArray* out, MetalArray* lse, std::vector<int64_t> dims,
    std::vector<int64_t> qs, std::vector<int64_t> ks, std::vector<int64_t> vs, size_t qo, size_t ko,
    size_t vo, bool causal, float scale, std::string precision, std::string kernel) {
  const auto p = attention::MakeParams(dims, causal, scale);
  const int format = attention::PrecisionFormat(precision);
  attention::MakeView(q, attention::QShape(p), qs, qo);
  attention::MakeView(k, attention::KVShape(p), ks, ko);
  attention::MakeView(v, attention::KVShape(p), vs, vo);
  attention::CheckSize(*out, attention::QRows(p) * p.d);
  attention::CheckSize(*lse, attention::QRows(p));
  if (kernel != "simt" && kernel != "wmma")
    throw std::invalid_argument("Metal packed attention supports kernel=simt or wmma (simdgroup matrix); sm100 requires CUDA");
  if (p.d > 256) throw std::invalid_argument("Metal flash_attention supports head dimensions up to 256");
  if (kernel == "wmma") {
    if (p.d > 128) throw std::invalid_argument("wmma attention supports D <= 128");
    auto saved = std::make_shared<MetalPackedAttention>(p, format, kernel);
    PackedAttentionMatrixForward(*saved, q, k, v, out, lse, qs, ks, vs, qo, ko, vo);
    return saved;
  }
  auto saved = std::make_shared<MetalPackedAttention>(p, format, kernel);
  MetalArray qr(saved->qsize), kr(saved->kvsize), vr(saved->kvsize);
  const MetalArray* sources[3] = {&q, &k, &v};
  MetalArray* rounded[3] = {&qr, &kr, &vr};
  const std::vector<int64_t>* strides[3] = {&qs, &ks, &vs};
  const size_t offsets[3] = {qo, ko, vo};
  for (int which = 0; which < 3; ++which) {
    const auto shape = which == 0 ? attention::QShape(p) : attention::KVShape(p);
    PackParams pp{uint32_t(format), uint32_t(shape[0]), uint32_t(shape[1]), uint32_t(shape[2]),
                  uint32_t(shape[3]), CheckedU32(offsets[which], "offset"), {}};
    for (int i = 0; i < 4; ++i) pp.strides[i] = CheckedU32(size_t((*strides[which])[i]), "stride");
    Context& context = Context::Get();
    id<MTLComputeCommandEncoder> encoder = context.Encoder();
    id<MTLComputePipelineState> pipeline = context.Pipeline("pack16_view");
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:sources[which]->buffer offset:0 atIndex:0];
    [encoder setBuffer:saved->packed offset:saved->offset_bytes(which) atIndex:1];
    rounded[which]->gpu_write = context.OpenSerial();
    [encoder setBuffer:rounded[which]->buffer offset:0 atIndex:2];
    [encoder setBytes:&pp length:sizeof(pp) atIndex:3];
    const size_t n = which == 0 ? saved->qsize : saved->kvsize;
    [encoder dispatchThreads:MTLSizeMake(n, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(kThreads, pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
    context.Dispatched();
  }
  FlashAttentionForward(qr, kr, vr, out, lse, dims, CompactStrides(attention::QShape(p)),
                        CompactStrides(attention::KVShape(p)), CompactStrides(attention::KVShape(p)), 0, 0, 0,
                        causal, scale);
  return saved;  // scratch buffers stay alive until their command buffer completes
}

void PackedAttentionBackward(const MetalPackedAttention& saved, const MetalArray& out, const MetalArray& lse,
                             const MetalArray& dout, MetalArray* dq, MetalArray* dk, MetalArray* dv,
                             MetalArray* delta, std::vector<int64_t> gs, size_t go) {
  const auto p = saved.params;
  attention::MakeView(dout, attention::QShape(p), gs, go);
  attention::CheckSize(out, saved.qsize);
  attention::CheckSize(lse, attention::QRows(p));
  attention::CheckSize(*dq, saved.qsize);
  attention::CheckSize(*dk, saved.kvsize);
  attention::CheckSize(*dv, saved.kvsize);
  attention::CheckSize(*delta, lse.size);
  MetalArray qr(saved.qsize), kr(saved.kvsize), vr(saved.kvsize);
  UnpackSaved(saved, &qr, &kr, &vr);
  const std::vector<int64_t> dims{p.batch, p.hq, p.hkv, p.tq, p.tk, p.d};
  FlashAttentionBackward(qr, kr, vr, out, lse, dout, dq, dk, dv, delta, gs, go, dims,
                         CompactStrides(attention::QShape(p)), CompactStrides(attention::KVShape(p)),
                         CompactStrides(attention::KVShape(p)), 0, 0, 0, p.causal, p.scale);
}
