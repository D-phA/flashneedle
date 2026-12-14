// included in each native backend after its fp32 attention.
// real 2-byte Q/K/V storage, owned by the saved per-invocation state
struct PackedAttention {
  attention::Params params;
  int format;
  size_t qsize, kvsize, nbytes;
  uint16_t* ptr = nullptr;
  std::string kernel;
#ifdef __CUDACC__
  DeviceBlock block;  // direct or pooled device storage
#endif
  PackedAttention(attention::Params p, int fmt, std::string implementation)
      : params(p), format(fmt), qsize(attention::QRows(p)*p.d),
        kvsize(attention::KVRows(p)*p.d), kernel(implementation) {
    if (qsize > SIZE_MAX/2 || kvsize > (SIZE_MAX / 2 - qsize) / 2)
      throw std::invalid_argument("packed attention allocation exceeds size_t");
    nbytes = 2*(qsize+2*kvsize);
#ifdef __CUDACC__
    block = DeviceAllocate(nbytes);
    ptr = static_cast<uint16_t*>(block.ptr);
#else
    ptr = new uint16_t[nbytes/2];
#endif
  }
  PackedAttention(const PackedAttention&) = delete;
  PackedAttention& operator=(const PackedAttention&) = delete;
  ~PackedAttention() {
#ifdef __CUDACC__
    DeviceRelease(block);
#else
    delete[] ptr;
#endif
  }
  attention::View q() const { return attention::PackedView(ptr, attention::QShape(params), format); }
  attention::View k() const { return attention::PackedView(ptr+qsize, attention::KVShape(params), format); }
  attention::View v() const { return attention::PackedView(ptr+qsize+kvsize, attention::KVShape(params), format); }
};

#ifdef __CUDACC__
using AttentionArray = CudaArray;
__global__ void PackAttentionKernel(attention::View q, attention::View k,
    attention::View v, uint16_t* out, attention::Params p, int format) {
  const size_t qsize = attention::QRows(p)*p.d, kvsize = attention::KVRows(p)*p.d;
  for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i < qsize+2*kvsize;
       i += size_t(gridDim.x)*blockDim.x) {
    const bool isq = i < qsize, isk = i < qsize+kvsize;
    size_t x = isq ? i : isk ? i-qsize : i-qsize-kvsize;
    const int c = x % p.d; x /= p.d;
    const int t = x % (isq ? p.tq : p.tk); x /= (isq ? p.tq : p.tk);
    const int h = x % (isq ? p.hq : p.hkv), b = x / (isq ? p.hq : p.hkv);
    out[i] = attention::Pack16((isq ? q : isk ? k : v).get(b,h,t,c), format);
  }
}
#else
using AttentionArray = AlignedArray;
#endif

std::shared_ptr<PackedAttention> PackedAttentionForward(const AttentionArray& q,
    const AttentionArray& k, const AttentionArray& v, AttentionArray* out, AttentionArray* lse,
    std::vector<int64_t> dims, std::vector<int64_t> qs, std::vector<int64_t> ks,
    std::vector<int64_t> vs, size_t qo, size_t ko, size_t vo, bool causal, float scale,
    std::string precision, std::string kernel) {
  const auto p = attention::MakeParams(dims, causal, scale);
  const int format = attention::PrecisionFormat(precision);
  const auto qv = attention::MakeView(q, attention::QShape(p), qs, qo);
  const auto kv = attention::MakeView(k, attention::KVShape(p), ks, ko);
  const auto vv = attention::MakeView(v, attention::KVShape(p), vs, vo);
  attention::CheckSize(*out, attention::QRows(p)*p.d);
  attention::CheckSize(*lse, attention::QRows(p));
#ifdef __CUDACC__
  if (kernel != "simt" && kernel != "wmma" && kernel != "sm100") throw std::invalid_argument("unsupported packed attention kernel");
  if (kernel == "sm100") {
#ifndef NEEDLE_CUDA_SM100
    throw std::invalid_argument("sm100 attention requires NEEDLE_CUDA_ARCH=sm_100a");
#else
    int device; CheckCuda(cudaGetDevice(&device));
    cudaDeviceProp prop; CheckCuda(cudaGetDeviceProperties(&prop, device));
    if (prop.major != 10 || prop.minor != 0) throw std::invalid_argument("sm100 attention requires a B200/SM100 GPU");
    if (p.d > 128) throw std::invalid_argument("sm100 attention supports D <= 128");
#endif
  }
  if (kernel == "wmma") {
    if (p.d > 128) throw std::invalid_argument("wmma attention supports D <= 128");
    int device; CheckCuda(cudaGetDevice(&device));
    cudaDeviceProp prop; CheckCuda(cudaGetDeviceProperties(&prop, device));
    if (prop.major < (format == 2 ? 8 : 7)) throw std::invalid_argument("GPU does not support requested WMMA precision");
#ifndef NEEDLE_CUDA_BF16_WMMA
    if (format == 2) throw std::invalid_argument("BF16 WMMA requires a backend built for SM80 or later");
#endif
  }
#else
  if (kernel != "simt") throw std::invalid_argument("Tensor Core attention requires CUDA");
#endif
#ifdef __CUDACC__
  if (p.d > 256) throw std::invalid_argument("CUDA flash_attention supports head dimensions up to 256");
#endif
  auto saved = std::make_shared<PackedAttention>(p, format, kernel);
#ifdef __CUDACC__
  const unsigned blocks = unsigned(std::min(size_t(65535), (saved->nbytes/2+255)/256));
  PackAttentionKernel<<<blocks,256, 0, NeedleStream()>>>(qv,kv,vv,saved->ptr,p,format);
  CheckCuda(cudaGetLastError());
  if (kernel == "wmma")
    DispatchAttentionWMMA(saved->q(),saved->k(),saved->v(),out->ptr,lse->ptr,p);
  else if (kernel == "sm100")
    DispatchAttentionSM100(saved->q(),saved->k(),saved->v(),out->ptr,lse->ptr,p);
  else
    DispatchAttention<false>(saved->q(),saved->k(),saved->v(),{},nullptr,nullptr,
                             out->ptr,lse->ptr,nullptr,nullptr,p);
#else
  for (int which = 0; which < 3; ++which) {
    auto view = which == 0 ? qv : which == 1 ? kv : vv;
    auto shape = which == 0 ? attention::QShape(p) : attention::KVShape(p);
    uint16_t* dest = saved->ptr+(which == 0 ? 0 : saved->qsize+(which-1)*saved->kvsize);
    for (int b = 0; b < shape[0]; ++b) for (int h = 0; h < shape[1]; ++h)
      for (int t = 0; t < shape[2]; ++t) for (int c = 0; c < shape[3]; ++c)
        *dest++ = attention::Pack16(view.get(b,h,t,c), format);
  }
  AttentionForwardCPU(saved->q(),saved->k(),saved->v(),out->ptr,lse->ptr,p);
#endif
  return saved;
}

void PackedAttentionBackward(const PackedAttention& saved, const AttentionArray& out,
    const AttentionArray& lse, const AttentionArray& dout, AttentionArray* dq,
    AttentionArray* dk, AttentionArray* dv, AttentionArray* delta,
    std::vector<int64_t> gs, size_t go) {
  const auto p = saved.params;
  const auto gv = attention::MakeView(dout,attention::QShape(p),gs,go);
  attention::CheckSize(out,saved.qsize);
  attention::CheckSize(lse,attention::QRows(p));
  attention::CheckSize(*dq,saved.qsize);
  attention::CheckSize(*dk,saved.kvsize);
  attention::CheckSize(*dv,saved.kvsize);
  attention::CheckSize(*delta,lse.size);
#ifdef __CUDACC__
  DispatchAttention<true>(saved.q(),saved.k(),saved.v(),gv,out.ptr,lse.ptr,
                         dq->ptr,delta->ptr,dk->ptr,dv->ptr,p);
#else
  AttentionBackwardCPU(saved.q(),saved.k(),saved.v(),gv,out.ptr,lse.ptr,
                      dq->ptr,dk->ptr,dv->ptr,delta->ptr,p);
#endif
}
