// persistent kv cache, included inside each native backend.
// host owns allocation metadata; only metadata crosses host/device.
// all data ops run in order on the single needle stream.
template<typename T> struct CacheBuffer {
  T* ptr = nullptr;
  size_t size;
#ifdef __CUDACC__
  DeviceBlock block;  // direct or pooled device storage (cuda_runtime.cuh)
#endif
  explicit CacheBuffer(size_t count) : size(count) {
    if (count > SIZE_MAX/sizeof(T)) throw std::invalid_argument("cache allocation overflow");
#ifdef __CUDACC__
    block = DeviceAllocate(std::max(size_t(1),count)*sizeof(T));
    ptr = static_cast<T*>(block.ptr);
#else
    ptr = new T[std::max(size_t(1),count)];
#endif
  }
  ~CacheBuffer() {
#ifdef __CUDACC__
    DeviceRelease(block);
#else
    delete[] ptr;
#endif
  }
  CacheBuffer(const CacheBuffer&) = delete;
  void upload(const std::vector<T>& values) {
    if (values.size() != size) throw std::invalid_argument("cache metadata size mismatch");
#ifdef __CUDACC__
    DeviceUpload(ptr,values.data(),size*sizeof(T));
#else
    std::copy(values.begin(),values.end(),ptr);
#endif
  }
};

// int8 kv quantization; a numpy oracle pins the rounding/range semantics
#ifdef __CUDACC__
#define CACHE_HD __host__ __device__
#else
#define CACHE_HD
#endif
CACHE_HD inline bool CacheFinite(float x) {
  return x <= 3.4028234663852886e38f && x >= -3.4028234663852886e38f;
}
CACHE_HD inline int CacheInt8Code(float value, float scale) {
#ifdef __CUDA_ARCH__
  int code=__float2int_rn(__fdiv_rn(value,scale));
#else
  const float ratio=value/scale, lower=std::floor(ratio);
  int code=int(lower);
  const float fraction=ratio-lower;
  if(fraction>0.5f || (fraction==0.5f && code%2!=0)) ++code;
#endif
  return code < -127 ? -127 : (code > 127 ? 127 : code);
}
CACHE_HD inline bool CacheQuantizeGroup(attention::View x,int b,int h,int t,
    int first,int stop,int8_t* codes,float* scales,size_t target,size_t scale_index) {
  float maximum=0;
  for(int c=first;c<stop;++c) {
    const float value=x.get(b,h,t,c);
    if(!CacheFinite(value)) return false;
    maximum=fmaxf(maximum,fabsf(value));
  }
  const float scale=maximum==0 ? 1.0f :
      fmaxf(float(double(maximum)/127.0),1.1754943508222875e-38f);
  for(int c=first;c<stop;++c) {
    const int code=CacheInt8Code(x.get(b,h,t,c),scale);
    if(!CacheFinite(float(code)*scale)) return false;
    if(codes) codes[target+size_t(c-first)]=int8_t(code);
  }
  if(scales) scales[scale_index]=scale;
  return true;
}
#undef CACHE_HD

#ifdef __CUDACC__
// preflight checks every group before mutating any cache data/length/page,
// then append recomputes codes+scales and stores them together.
// conservative: the d2h error check is counted in append time
template<bool WRITE>
__global__ void CacheInt8Append(attention::View k,attention::View v,
    attention::CacheView dst,int8_t* kc,int8_t* vc,float* ks,float* vs,
    int batch,int count,const int* amounts,int* invalid) {
  const size_t n=size_t(batch)*dst.heads*count*dst.groups;
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x) {
    size_t x=i; const int g=x%dst.groups; x/=dst.groups;
    const int t=x%count; x/=count;
    const int h=x%dst.heads,b=x/dst.heads;
    if(t>=amounts[b]) continue;
    const int first=g*dst.group_size,stop=first+dst.group_size<dst.dim ? first+dst.group_size:dst.dim;
    size_t target=0,si=0;
    if constexpr(WRITE) {
      target=dst.index(b,h,dst.lengths[b]-amounts[b]+t,first);
      si=(target/size_t(dst.dim))*dst.groups+g;
    }
    const bool key_ok=CacheQuantizeGroup(k,b,h,t,first,stop,WRITE?kc:nullptr,WRITE?ks:nullptr,target,si);
    const bool value_ok=CacheQuantizeGroup(v,b,h,t,first,stop,WRITE?vc:nullptr,WRITE?vs:nullptr,target,si);
    if constexpr(!WRITE) if(!key_ok || !value_ok) atomicExch(invalid,1);
  }
}
__global__ void CacheAppendKernel(attention::View k, attention::View v,
    attention::CacheView destination, float* k32, float* v32, uint16_t* k16,
    uint16_t* v16, int batch, int count, int d, const int* amounts) {
  const size_t n = size_t(batch)*destination.heads*count*d;
  for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i < n;
       i += size_t(blockDim.x)*gridDim.x) {
    size_t x = i; const int c = x%d; x /= d;
    const int t = x%count; x /= count;
    const int h = x%destination.heads, b = x/destination.heads;
    if (t >= amounts[b]) continue;
    const size_t target = destination.index(b,h,destination.lengths[b]-amounts[b]+t,c);
    const float key = k.get(b,h,t,c), value = v.get(b,h,t,c);
    if (destination.format) {
      k16[target] = attention::Pack16(key,destination.format);
      v16[target] = attention::Pack16(value,destination.format);
    } else { k32[target] = key; v32[target] = value; }
  }
}
__global__ void CachePackQuery(attention::View q, uint16_t* packed, attention::Params p, int format) {
  const size_t n = attention::QRows(p)*p.d;
  for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i < n;
       i += size_t(blockDim.x)*gridDim.x) {
    size_t x=i; const int c=x%p.d; x/=p.d; const int t=x%p.tq; x/=p.tq;
    packed[i] = attention::Pack16(q.get(x/p.hq,x%p.hq,t,c),format);
  }
}
// one warp per query row. every split writes O/LSE even when empty,
// so no workspace memset or atomics. stable (max-shifted) LSE merge
__global__ void CacheMergeKernel(const float* partial, const float* stats,
    float* out, float* lse, size_t rows, int d, int splits) {
  const int lane=threadIdx.x, warp=threadIdx.y;
  const size_t row=size_t(blockIdx.x)*4+warp;
  if (row >= rows) return;
  float maximum=-CUDART_INF_F, denominator=0;
  for (int s=0;s<splits;++s) maximum=fmaxf(maximum,stats[size_t(s)*rows+row]);
  if (isfinite(maximum)) for (int s=0;s<splits;++s)
    denominator += expf(stats[size_t(s)*rows+row]-maximum);
  for (int c=lane;c<d;c+=32) {
    float sum=0;
    if (denominator > 0) for (int s=0;s<splits;++s)
      sum += expf(stats[size_t(s)*rows+row]-maximum)*partial[(size_t(s)*rows+row)*d+c];
    out[row*d+c]=denominator > 0 ? sum/denominator : 0;
  }
  if (!lane) lse[row]=denominator > 0 ? maximum+logf(denominator) : -CUDART_INF_F;
}
#endif

struct NativeKVCache {
  int batch, heads, dim, capacity, page_size, max_pages, num_pages, format;
  int group_size=64, groups=0;
  bool paged, quantized=false, closed=false;
  std::vector<int> lengths, table, free_pages;
  std::unique_ptr<CacheBuffer<float>> k32,v32;
  std::unique_ptr<CacheBuffer<uint16_t>> k16,v16;
  std::unique_ptr<CacheBuffer<int8_t>> k8,v8;
  std::unique_ptr<CacheBuffer<float>> kscale,vscale;
  std::unique_ptr<CacheBuffer<int>> quantization_error;
  // opt-in reuse of the packed-query scratch. never escapes as an output;
  // stream order protects reuse
  std::unique_ptr<CacheBuffer<uint16_t>> query_workspace;
  bool reuse_workspace=false;
  // which kernel the last attend actually ran (for validation)
  std::string last_attention_path;
  size_t query_workspace_bytes=0;
  std::unique_ptr<CacheBuffer<int>> dlengths,dtable,dqueries;
  size_t storage_bytes=0, metadata_bytes=0;
  // decode-graph replay: while capturing, append/attend only enqueue kernels;
  // host lengths, page table and device metadata advance outside the graph
  // (advance_host + captured DecodeAdvance). queries_are_ones: dqueries holds all-1 counts
  bool capturing=false, queries_are_ones=false;

  NativeKVCache(int b,int h,int d,int cap,int page,int pages,std::string precision,bool use_pages,
                std::string quantization="none",int group=64)
      : batch(b),heads(h),dim(d),capacity(cap),page_size(page),num_pages(pages),paged(use_pages) {
    if (b<=0 || h<=0 || d<=0 || d>256 || cap<=0 || cap>INT_MAX/4 || page<=0 || page>INT_MAX/4)
      throw std::invalid_argument("invalid cache dimensions (D must be 1..256)");
    format = precision=="float32" ? 0 : attention::PrecisionFormat(precision);
    if(quantization!="none" && quantization!="int8") throw std::invalid_argument("unknown KV quantization");
    if(group<1 || group>INT_MAX-256) throw std::invalid_argument("invalid INT8 group size");
    quantized=quantization=="int8"; group_size=group; groups=(dim+group_size-1)/group_size;
    max_pages = (capacity+page_size-1)/page_size;
    const size_t entries=size_t(batch)*max_pages;
    if (entries>INT_MAX) throw std::invalid_argument("cache page table too large");
    if (!num_pages) num_pages=int(entries);
    if (num_pages<1 || size_t(num_pages)>entries) throw std::invalid_argument("invalid cache page pool size");
    size_t elements=paged ? size_t(num_pages)*page_size : size_t(batch)*capacity;
    if (elements>SIZE_MAX/size_t(heads)/size_t(dim)/(quantized?10:8)) throw std::invalid_argument("cache storage overflow");
    elements*=size_t(heads)*dim;
    storage_bytes=2*elements*(format ? 2 : 4);
    if(quantized) {
      const size_t scales=elements/size_t(dim)*groups;
      storage_bytes=2*(elements+scales*sizeof(float));
      k8=std::make_unique<CacheBuffer<int8_t>>(elements);v8=std::make_unique<CacheBuffer<int8_t>>(elements);
      kscale=std::make_unique<CacheBuffer<float>>(scales);vscale=std::make_unique<CacheBuffer<float>>(scales);
      quantization_error=std::make_unique<CacheBuffer<int>>(1);
    }
    else if (format) { k16=std::make_unique<CacheBuffer<uint16_t>>(elements); v16=std::make_unique<CacheBuffer<uint16_t>>(elements); }
    else { k32=std::make_unique<CacheBuffer<float>>(elements); v32=std::make_unique<CacheBuffer<float>>(elements); }
    lengths.assign(batch,0); table.assign(paged ? entries : 0,-1);
    for (int i=num_pages-1;i>=0;--i) free_pages.push_back(i);
    dlengths=std::make_unique<CacheBuffer<int>>(batch);
    dqueries=std::make_unique<CacheBuffer<int>>(batch);
    if(paged) dtable=std::make_unique<CacheBuffer<int>>(table.size());
    metadata_bytes=(2*size_t(batch)+table.size()+(quantized?1:0))*sizeof(int);
    upload();
  }
  NativeKVCache(const NativeKVCache&)=delete;
  void check_open() const { if (closed) throw std::runtime_error("KV cache is closed"); }
  void upload(bool pages_changed=true) {
    dlengths->upload(lengths);
    if (paged && pages_changed) dtable->upload(table);
  }
  attention::CacheView view(bool values=false) const {
    attention::CacheView x;
    x.data=(format || quantized) ? nullptr : (values ? v32->ptr : k32->ptr);
    x.packed=(format && !quantized) ? (values ? v16->ptr : k16->ptr) : nullptr;
    x.codes=quantized ? (values ? v8->ptr:k8->ptr):nullptr;
    x.scales=quantized ? (values ? vscale->ptr:kscale->ptr):nullptr;
    x.group_size=group_size;x.groups=groups;
    x.format=format; x.heads=heads; x.dim=dim; x.tokens=capacity;
    x.page_size=page_size; x.max_pages=max_pages;
    x.table=paged ? dtable->ptr : nullptr; x.lengths=dlengths->ptr; x.query_lengths=dqueries->ptr;
    return x;
  }
  void validate_append(const std::vector<int>& amounts) const {
    check_open();
    if (amounts.size()!=size_t(batch)) throw std::invalid_argument("one append length per cache slot required");
    size_t needed=0;
    for (int b=0;b<batch;++b) {
      if (amounts[b]<0 || amounts[b]>capacity-lengths[b]) throw std::invalid_argument("KV cache capacity exceeded");
      needed+=(lengths[b]+amounts[b]+page_size-1)/page_size-(lengths[b]+page_size-1)/page_size;
    }
    if (paged && needed>free_pages.size()) throw std::invalid_argument("KV page pool exhausted");
  }
  static bool AllOnes(const std::vector<int>& values) {
    return std::all_of(values.begin(),values.end(),[](int n){return n==1;});
  }
  void append(const AttentionArray& k,const AttentionArray& v,int count,
      std::vector<int64_t> ks,std::vector<int64_t> vs,size_t ko,size_t vo,std::vector<int> amounts) {
    if (capturing) { append_captured(k,v,count,ks,vs,ko,vo,amounts); return; }
    validate_append(amounts);
    if (count<=0) throw std::invalid_argument("append tensor must have positive token dimension");
    for (int n:amounts) if (n>count) throw std::invalid_argument("append length exceeds input tokens");
    const std::array<int,4> shape{batch,heads,count,dim};
    auto key=attention::MakeView(k,shape,ks,ko), value=attention::MakeView(v,shape,vs,vo);
    if (std::all_of(amounts.begin(),amounts.end(),[](int n){return n==0;})) return;
    if(quantized) {
#ifdef __CUDACC__
      dqueries->upload(amounts);queries_are_ones=AllOnes(amounts);quantization_error->upload({0});
      const size_t n=size_t(batch)*heads*count*groups;
      CacheInt8Append<false><<<unsigned(std::min(size_t(65535),(n+127)/128)),128, 0, NeedleStream()>>>(
          key,value,view(),nullptr,nullptr,nullptr,nullptr,batch,count,dqueries->ptr,quantization_error->ptr);
      CheckCuda(cudaGetLastError());
      int invalid=0;CheckCuda(cudaMemcpy(&invalid,quantization_error->ptr,sizeof(int),cudaMemcpyDeviceToHost));
      if(invalid) throw std::invalid_argument("INT8 requires finite inputs and reconstruction");
#else
      for(int b=0;b<batch;++b) for(int h=0;h<heads;++h) for(int t=0;t<amounts[b];++t) for(int g=0;g<groups;++g) {
        const int first=g*group_size,stop=std::min(dim,first+group_size);
        if(!CacheQuantizeGroup(key,b,h,t,first,stop,nullptr,nullptr,0,0) ||
           !CacheQuantizeGroup(value,b,h,t,first,stop,nullptr,nullptr,0,0))
          throw std::invalid_argument("INT8 requires finite inputs and reconstruction");
      }
#endif
    }
    // commit metadata only after every bounds/capacity/view check passes
    bool pages_changed=false;
    for (int b=0;b<batch;++b) {
      if (paged) for (int i=(lengths[b]+page_size-1)/page_size;
          i<(lengths[b]+amounts[b]+page_size-1)/page_size;++i) {
        table[size_t(b)*max_pages+i]=free_pages.back(); free_pages.pop_back();
        pages_changed=true;
      }
      lengths[b]+=amounts[b];
    }
    upload(pages_changed); dqueries->upload(amounts); queries_are_ones=AllOnes(amounts);
    auto dst=view();
#ifdef __CUDACC__
    const size_t n=size_t(batch)*heads*count*dim;
    if(quantized) {
      const size_t ng=size_t(batch)*heads*count*groups;
      CacheInt8Append<true><<<unsigned(std::min(size_t(65535),(ng+127)/128)),128, 0, NeedleStream()>>>(
          key,value,dst,k8->ptr,v8->ptr,kscale->ptr,vscale->ptr,batch,count,dqueries->ptr,nullptr);
    } else
    CacheAppendKernel<<<unsigned(std::min(size_t(65535),(n+255)/256)),256, 0, NeedleStream()>>>(key,value,dst,
        format ? nullptr:k32->ptr,format ? nullptr:v32->ptr,
        format ? k16->ptr:nullptr,format ? v16->ptr:nullptr,batch,count,dim,dqueries->ptr);
    CheckCuda(cudaGetLastError());
#else
    if(quantized) {
      for(int b=0;b<batch;++b) for(int h=0;h<heads;++h) for(int t=0;t<amounts[b];++t) for(int g=0;g<groups;++g) {
        const int first=g*group_size,stop=std::min(dim,first+group_size);
        const size_t target=dst.index(b,h,lengths[b]-amounts[b]+t,first),si=(target/size_t(dim))*groups+g;
        CacheQuantizeGroup(key,b,h,t,first,stop,k8->ptr,kscale->ptr,target,si);
        CacheQuantizeGroup(value,b,h,t,first,stop,v8->ptr,vscale->ptr,target,si);
      }
    } else
    for (int b=0;b<batch;++b) for(int h=0;h<heads;++h) for(int t=0;t<amounts[b];++t) for(int c=0;c<dim;++c) {
      size_t i=dst.index(b,h,lengths[b]-amounts[b]+t,c);
      if (format) { k16->ptr[i]=attention::Pack16(key.get(b,h,t,c),format); v16->ptr[i]=attention::Pack16(value.get(b,h,t,c),format); }
      else { k32->ptr[i]=key.get(b,h,t,c); v32->ptr[i]=value.get(b,h,t,c); }
    }
#endif
  }
  // ---- decode-graph support ----
  void set_capture(bool enabled) {
    check_open();
    if (enabled && quantized) throw std::invalid_argument("decode-graph replay does not support INT8 caches");
    capturing=enabled;
  }
  // make dqueries hold one query per row (one eager upload, only if it changed)
  void prepare_graph() {
    check_open();
    if (quantized) throw std::invalid_argument("decode-graph replay does not support INT8 caches");
    if (!queries_are_ones) { dqueries->upload(std::vector<int>(batch,1)); queries_are_ones=true; }
  }
  // host half of a replayed step: same validation/bookkeeping as an eager append,
  // minus device lengths (the graph's DecodeAdvance bumps those). new pages reach
  // the device before replay reads them: this upload and the graph launch share the legacy stream
  void advance_host(std::vector<int> amounts) {
    if (capturing) throw std::runtime_error("advance_host during capture");
    validate_append(amounts);
    if (!AllOnes(amounts)) throw std::invalid_argument("decode-graph replay appends one token per row");
    bool pages_changed=false;
    for (int b=0;b<batch;++b) {
      if (paged) for (int i=(lengths[b]+page_size-1)/page_size;
          i<(lengths[b]+amounts[b]+page_size-1)/page_size;++i) {
        table[size_t(b)*max_pages+i]=free_pages.back(); free_pages.pop_back();
        pages_changed=true;
      }
      lengths[b]+=amounts[b];
    }
    if (paged && pages_changed) dtable->upload(table);
    prepare_graph();
  }
  void append_captured(const AttentionArray& k,const AttentionArray& v,int count,
      const std::vector<int64_t>& ks,const std::vector<int64_t>& vs,size_t ko,size_t vo,
      const std::vector<int>& amounts) {
    check_open();
    if (quantized) throw std::invalid_argument("decode-graph replay does not support INT8 caches");
    if (count!=1 || amounts.size()!=size_t(batch) || !AllOnes(amounts) || !queries_are_ones)
      throw std::invalid_argument("decode-graph capture appends one token per row");
    const std::array<int,4> shape{batch,heads,count,dim};
    auto key=attention::MakeView(k,shape,ks,ko), value=attention::MakeView(v,shape,vs,vo);
#ifdef __CUDACC__
    const size_t n=size_t(batch)*heads*count*dim;
    CacheAppendKernel<<<unsigned(std::min(size_t(65535),(n+255)/256)),256, 0, NeedleStream()>>>(key,value,view(),
        format ? nullptr:k32->ptr,format ? nullptr:v32->ptr,
        format ? k16->ptr:nullptr,format ? v16->ptr:nullptr,batch,count,dim,dqueries->ptr);
    CheckCuda(cudaGetLastError());
#else
    (void)key; (void)value;
    throw std::runtime_error("decode-graph capture requires CUDA");
#endif
  }
  void reset(std::vector<int> slots) {
    check_open(); std::vector<bool> seen(batch,false);
    for (int b:slots) {
      if(b<0 || b>=batch || seen[b]) throw std::invalid_argument("reset slots must be unique valid indices");
      seen[b]=true;
    }
    for(int b:slots) {
      if(paged) for(int i=0;i<(lengths[b]+page_size-1)/page_size;++i) {
        int& page=table[size_t(b)*max_pages+i];free_pages.push_back(page);page=-1;
      }
      lengths[b]=0;
    }
    upload();
  }
  void close() {
    k32.reset();v32.reset();k16.reset();v16.reset();dlengths.reset();dqueries.reset();dtable.reset();
    k8.reset();v8.reset();kscale.reset();vscale.reset();quantization_error.reset();
    query_workspace.reset();query_workspace_bytes=0;
    closed=true;
  }
  void set_workspace_reuse(bool enabled) {
    check_open();
    reuse_workspace=enabled;
    if (!enabled) { query_workspace.reset();query_workspace_bytes=0; }
  }
  void validate_kernel(std::string kernel) const {
    check_open();
    // simt-decode: single-query kernel when its preconditions hold, else simt.
    // simt-decode-rows: row-group kernel when D is a PAD, same fallback;
    // rows2 = same kernel with row loads issued together (bitwise equal).
    // simt-prefill: tiled prompt kernel for D <= 128 and unquantized, else simt.
    // last_attention_path records which one ran
    if(kernel=="simt" || kernel=="simt-decode" || kernel=="simt-decode-rows" || kernel=="simt-decode-rows2"
       || kernel=="simt-prefill") return;
    if(quantized) throw std::invalid_argument("INT8 cache currently requires SIMT attention");
#ifdef __CUDACC__
    if(format==0 || dim>128) throw std::invalid_argument("Tensor Core cache attention needs 16-bit precision and D <= 128");
    int device;CheckCuda(cudaGetDevice(&device));cudaDeviceProp prop;CheckCuda(cudaGetDeviceProperties(&prop,device));
    if(kernel=="wmma") {
      if(prop.major<(format==2?8:7)) throw std::invalid_argument("GPU does not support requested WMMA precision");
#ifndef NEEDLE_CUDA_BF16_WMMA
      if(format==2) throw std::invalid_argument("BF16 WMMA requires SM80+ build");
#endif
      return;
    }
    if(kernel=="sm100") {
#ifdef NEEDLE_CUDA_SM100
      if(prop.major==10 && prop.minor==0) return;
#endif
      throw std::invalid_argument("sm100 cache attention requires B200 and SM100a build");
    }
#endif
    throw std::invalid_argument("unsupported cache attention kernel/device");
  }
  void attend(const AttentionArray& q,AttentionArray* out,AttentionArray* lse,
      AttentionArray* partial,AttentionArray* statistics,int hq,int tq,
      std::vector<int64_t> qs,size_t qo,std::vector<int> queries,bool causal,float scale,
      std::string kernel,int splits) {
    validate_kernel(kernel);
    if(queries.size()!=size_t(batch) || splits<1 || splits>128) throw std::invalid_argument("invalid query lengths/split count");
    if(capturing) {
      // advance_host already validated lengths; dqueries already holds the ones
      if(tq!=1 || !AllOnes(queries) || !queries_are_ones)
        throw std::invalid_argument("decode-graph capture requires one query per row");
    } else
    for(int b=0;b<batch;++b) if(queries[b]<0 || queries[b]>tq || (causal && queries[b]>lengths[b]))
      throw std::invalid_argument("invalid cached query length");
    // params keep the padded query extent; each view has the actual lengths
    auto p=attention::MakeParams({batch,hq,heads,tq,std::max(capacity,tq),dim},causal,scale);p.splits=splits;
    auto qv=attention::MakeView(q,attention::QShape(p),qs,qo);
    const size_t rows=attention::QRows(p);
    attention::CheckSize(*out,rows*dim);attention::CheckSize(*lse,rows);
    attention::CheckSize(*partial,rows*dim*splits);attention::CheckSize(*statistics,rows*splits);
    if(splits==1 && (out->ptr!=partial->ptr || lse->ptr!=statistics->ptr))
      throw std::invalid_argument("single split must alias final output and statistics");
    if(!capturing) { dqueries->upload(queries); queries_are_ones=AllOnes(queries); }
    std::unique_ptr<CacheBuffer<uint16_t>> temporary_packed;
    CacheBuffer<uint16_t>* packed=nullptr;
    if(format) {
      // captured steps can't point at the shared workspace (a later eager call may
      // replace it), so they pack into a block from the graph's own pool
      if (reuse_workspace && !capturing) {
        if (!query_workspace || query_workspace->size < rows*dim) {
          query_workspace=std::make_unique<CacheBuffer<uint16_t>>(rows*dim);
          query_workspace_bytes=rows*dim*sizeof(uint16_t);
        }
        packed=query_workspace.get();
      } else {
        temporary_packed=std::make_unique<CacheBuffer<uint16_t>>(rows*dim);
        packed=temporary_packed.get();
      }
#ifdef __CUDACC__
      CachePackQuery<<<unsigned(std::min(size_t(65535),(rows*dim+255)/256)),256, 0, NeedleStream()>>>(qv,packed->ptr,p,format);
      CheckCuda(cudaGetLastError());
#else
      for(int b=0;b<batch;++b) for(int h=0;h<hq;++h) for(int t=0;t<tq;++t) for(int c=0;c<dim;++c)
        packed->ptr[((size_t(b)*hq+h)*tq+t)*dim+c]=attention::Pack16(qv.get(b,h,t,c),format);
#endif
      qv=attention::PackedView(packed->ptr,attention::QShape(p),format);
    }
#ifdef __CUDACC__
    const bool single=p.tq==1 && !quantized && dim<=256, grouped=DecodeRowsEligible(p.tq,quantized,dim);
    const bool row_kernel=kernel=="simt-decode-rows" || kernel=="simt-decode-rows2";
    const bool decode=kernel=="simt-decode" || row_kernel;
    const bool tiled=kernel=="simt-prefill" && PrefillTilesEligible(quantized,dim);
    if(kernel=="wmma") DispatchAttentionWMMA(qv,view(),view(true),partial->ptr,statistics->ptr,p);
    else if(kernel=="sm100") DispatchAttentionSM100(qv,view(),view(true),partial->ptr,statistics->ptr,p);
    else if(tiled) DispatchPrefillTiles(qv,view(),view(true),partial->ptr,statistics->ptr,p);
    else if(row_kernel && grouped)
      DispatchDecodeRows(qv,view(),view(true),partial->ptr,statistics->ptr,p,kernel=="simt-decode-rows2");
    else if(decode && single)
      DispatchDecodeQuery(qv,view(),view(true),partial->ptr,statistics->ptr,p);
    else DispatchAttention<false>(qv,view(),view(true),{},nullptr,nullptr,partial->ptr,statistics->ptr,nullptr,nullptr,p);
    last_attention_path=kernel=="simt-prefill" ? (tiled ? "simt-prefill" : "simt-prefill-fallback") : !decode ? kernel :
        row_kernel && grouped ? kernel : single ? "simt-decode" : "simt-decode-fallback";
    if(splits>1) {
      if((rows+3)/4>INT_MAX) throw std::invalid_argument("merge grid too large");
      CacheMergeKernel<<<unsigned((rows+3)/4),dim3(32,4), 0, NeedleStream()>>>(partial->ptr,statistics->ptr,out->ptr,lse->ptr,rows,dim,splits);
      CheckCuda(cudaGetLastError());
    }
#else
    AttentionForwardCPU(qv,view(),view(true),partial->ptr,statistics->ptr,p);
    last_attention_path="cpu";
    if(splits>1) for(size_t row=0;row<rows;++row) {
      float maximum=-std::numeric_limits<float>::infinity(),denominator=0;
      for(int s=0;s<splits;++s) maximum=std::max(maximum,statistics->ptr[size_t(s)*rows+row]);
      if(std::isfinite(maximum)) for(int s=0;s<splits;++s) denominator+=std::exp(statistics->ptr[size_t(s)*rows+row]-maximum);
      for(int c=0;c<dim;++c) {
        float sum=0;
        if(denominator>0) for(int s=0;s<splits;++s) sum+=std::exp(statistics->ptr[size_t(s)*rows+row]-maximum)*partial->ptr[(size_t(s)*rows+row)*dim+c];
        out->ptr[row*dim+c]=denominator>0?sum/denominator:0;
      }
      lse->ptr[row]=denominator>0?maximum+std::log(denominator):-std::numeric_limits<float>::infinity();
    }
#endif
    // splits==1 aliases final output/stats, so no merge launch needed
  }
};

#ifdef __CUDACC__
// first node of a replayed decode step: position = length before the step,
// then every layer's device length grows by the one appended token
constexpr int kMaxGraphLayers=64;
struct DecodeAdvanceArgs { int* lengths[kMaxGraphLayers]; int layers; int batch; };
__global__ void DecodeAdvanceKernel(DecodeAdvanceArgs args,float* positions) {
  const int b=blockIdx.x*blockDim.x+threadIdx.x;
  if (b>=args.batch) return;
  positions[b]=float(args.lengths[0][b]);
  for (int l=0;l<args.layers;++l) args.lengths[l][b]+=1;
}
void DecodeAdvance(std::vector<NativeKVCache*> caches,AttentionArray* positions) {
  if (caches.empty() || caches.size()>size_t(kMaxGraphLayers)) throw std::invalid_argument("decode_advance needs 1..64 caches");
  DecodeAdvanceArgs args{};
  args.layers=int(caches.size()); args.batch=caches[0]->batch;
  for (int l=0;l<args.layers;++l) {
    NativeKVCache* c=caches[l];
    if (!c) throw std::invalid_argument("decode_advance cache is None");
    c->check_open();
    if (c->quantized || c->batch!=args.batch || c->lengths!=caches[0]->lengths)
      throw std::invalid_argument("decode_advance caches must share batch and lengths and not be INT8");
    args.lengths[l]=c->dlengths->ptr;
  }
  if (positions->size!=size_t(args.batch)) throw std::invalid_argument("decode_advance positions must have one entry per row");
  DecodeAdvanceKernel<<<unsigned((args.batch+127)/128),128, 0, NeedleStream()>>>(args,positions->ptr);
  CheckCuda(cudaGetLastError());
}
#endif

void BindKVCache(pybind11::module_& m) {
  namespace py = pybind11;
  py::class_<NativeKVCache>(m,"NativeKVCache")
      .def(py::init<int,int,int,int,int,int,std::string,bool>())
      .def(py::init<int,int,int,int,int,int,std::string,bool,std::string,int>())
      .def("append",&NativeKVCache::append).def("attend",&NativeKVCache::attend)
      .def("validate_append",&NativeKVCache::validate_append).def("validate_kernel",&NativeKVCache::validate_kernel)
      .def("reset",&NativeKVCache::reset).def("close",&NativeKVCache::close)
      .def("set_workspace_reuse",&NativeKVCache::set_workspace_reuse)
      .def("set_capture",&NativeKVCache::set_capture).def("prepare_graph",&NativeKVCache::prepare_graph)
      .def("advance_host",&NativeKVCache::advance_host)
      .def_readonly("capturing",&NativeKVCache::capturing)
      .def_readonly("query_workspace_bytes",&NativeKVCache::query_workspace_bytes)
      .def_readonly("last_attention_path",&NativeKVCache::last_attention_path)
      .def_readonly("lengths",&NativeKVCache::lengths).def_readonly("page_table",&NativeKVCache::table)
      .def_readonly("free_pages",&NativeKVCache::free_pages).def_readonly("storage_bytes",&NativeKVCache::storage_bytes)
      .def_readonly("metadata_bytes",&NativeKVCache::metadata_bytes);
#ifdef __CUDACC__
  m.def("decode_advance",&DecodeAdvance);
#endif
}
