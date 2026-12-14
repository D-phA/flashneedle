// ---------------------------------------------------------------------------
// persistent kv cache (inference only), same python contract as NativeKVCache in kv_cache.h.
// contiguous or paged layout, split-kv decode
// ---------------------------------------------------------------------------
struct MetalKVCache {
  int batch, heads, dim, capacity, page_size, max_pages = 0, num_pages;
  int format = 0, group_size = 64, groups = 0;
  bool paged, quantized = false, closed = false;
  std::vector<int> lengths, table, free_pages;
  // fp32 in keys/values; fp16/bf16 reuse them as uint16; int8 stores codes + per-group fp32 scales
  id<MTLBuffer> keys = nil, values = nil, kscale = nil, vscale = nil, dummy = nil;
  size_t storage_bytes = 0, metadata_bytes = 0, query_workspace_bytes = 0;
  // path the last attend took ("metal"), read by needle.KVCache.last_attention_path
  std::string last_attention_path;

  MetalKVCache(int b, int h, int d, int cap, int page, int pages, std::string precision,
               bool use_pages, std::string quantization = "none", int group = 64)
      : batch(b), heads(h), dim(d), capacity(cap), page_size(page), num_pages(pages), paged(use_pages) {
    if (b <= 0 || h <= 0 || d <= 0 || d > 256 || cap <= 0 || cap > INT_MAX / 4 || page <= 0 || page > INT_MAX / 4)
      throw std::invalid_argument("invalid cache dimensions (D must be 1..256)");
    format = precision == "float32" ? 0 : attention::PrecisionFormat(precision);
    if (quantization != "none" && quantization != "int8") throw std::invalid_argument("unknown KV quantization");
    if (group < 1 || group > INT_MAX - 256) throw std::invalid_argument("invalid INT8 group size");
    quantized = quantization == "int8";
    group_size = group;
    groups = (dim + group_size - 1) / group_size;
    max_pages = (capacity + page_size - 1) / page_size;
    const size_t entries = size_t(batch) * max_pages;
    if (entries > INT_MAX) throw std::invalid_argument("cache page table too large");
    if (!num_pages) num_pages = int(entries);
    if (num_pages < 1 || size_t(num_pages) > entries) throw std::invalid_argument("invalid cache page pool size");
    const size_t elements = (paged ? size_t(num_pages) * page_size : size_t(batch) * capacity) * heads * dim;
    CheckedU32(elements, "KV cache size");
    const size_t element_bytes = quantized ? 1 : (format ? 2 : 4);
    id<MTLDevice> device = Context::Get().device();
    auto make = [&](size_t bytes) {
      id<MTLBuffer> buffer = [device newBufferWithLength:std::max(bytes, size_t(4)) options:MTLResourceStorageModeShared];
      if (!buffer) throw std::bad_alloc();
      return buffer;
    };
    keys = make(elements * element_bytes);
    values = make(elements * element_bytes);
    dummy = make(4);
    storage_bytes = 2 * elements * (format ? 2 : 4);
    if (quantized) {
      const size_t scales = elements / size_t(dim) * groups;
      kscale = make(scales * sizeof(float));
      vscale = make(scales * sizeof(float));
      storage_bytes = 2 * (elements + scales * sizeof(float));
    }
    lengths.assign(batch, 0);
    table.assign(paged ? entries : 0, -1);
    for (int i = num_pages - 1; i >= 0; --i) free_pages.push_back(i);
    metadata_bytes = (2 * size_t(batch) + table.size() + (quantized ? 1 : 0)) * sizeof(int);
  }

  size_t index(int b, int h, int t, int c) const {
    if (paged) {
      const size_t page = size_t(table[size_t(b) * max_pages + t / page_size]);
      return ((page * heads + h) * page_size + t % page_size) * size_t(dim) + c;
    }
    return ((size_t(b) * heads + h) * capacity + t) * size_t(dim) + c;
  }

  void check_open() const { if (closed) throw std::runtime_error("KV cache is closed"); }

  // small metadata uploads, copied now so later host edits are safe
  static id<MTLBuffer> Ints(const std::vector<int>& v) {
    static const int zero = 0;
    const void* data = v.empty() ? static_cast<const void*>(&zero) : static_cast<const void*>(v.data());
    return [Context::Get().device() newBufferWithBytes:data length:std::max(v.size(), size_t(1)) * sizeof(int)
                                               options:MTLResourceStorageModeShared];
  }

  CacheParams Base() const {
    CacheParams p{};
    p.batch = batch; p.heads = heads; p.dim = dim; p.capacity = capacity; p.page_size = page_size;
    p.max_pages = max_pages; p.paged = paged;
    p.format = quantized ? 3 : format;
    p.group_size = group_size; p.groups = groups;
    return p;
  }

  void validate_append(const std::vector<int>& amounts) const {
    check_open();
    if (amounts.size() != size_t(batch)) throw std::invalid_argument("one append length per cache slot required");
    size_t needed = 0;
    for (int b = 0; b < batch; ++b) {
      if (amounts[b] < 0 || amounts[b] > capacity - lengths[b]) throw std::invalid_argument("KV cache capacity exceeded");
      needed += (lengths[b] + amounts[b] + page_size - 1) / page_size - (lengths[b] + page_size - 1) / page_size;
    }
    if (paged && needed > free_pages.size()) throw std::invalid_argument("KV page pool exhausted");
  }

  void append(const MetalArray& k, const MetalArray& v, int count, std::vector<int64_t> ks,
              std::vector<int64_t> vs, size_t ko, size_t vo, std::vector<int> amounts) {
    validate_append(amounts);
    if (count <= 0) throw std::invalid_argument("append tensor must have positive token dimension");
    for (int n : amounts) if (n > count) throw std::invalid_argument("append length exceeds input tokens");
    const std::array<int, 4> shape{batch, heads, count, dim};
    const auto key = attention::MakeView(k, shape, ks, ko);
    const auto value = attention::MakeView(v, shape, vs, vo);
    if (std::all_of(amounts.begin(), amounts.end(), [](int n) { return n == 0; })) return;
    if (format || quantized) {
      // 16-bit/int8 quantize on the host (cpu reference rounding); wait so inputs are final
      // and no kernel is reading the cache
      Context::Get().Synchronize();
      if (quantized)
        for (int b = 0; b < batch; ++b) for (int h = 0; h < heads; ++h) for (int t = 0; t < amounts[b]; ++t)
          for (int g = 0; g < groups; ++g) {
            const int first = g * group_size, stop = std::min(dim, first + group_size);
            if (!CacheQuantizeGroup(key, b, h, t, first, stop, nullptr, nullptr, 0, 0) ||
                !CacheQuantizeGroup(value, b, h, t, first, stop, nullptr, nullptr, 0, 0))
              throw std::invalid_argument("INT8 requires finite inputs and reconstruction");
          }
    }
    // commit metadata only after all checks pass (same order as cuda)
    for (int b = 0; b < batch; ++b) {
      if (paged)
        for (int i = (lengths[b] + page_size - 1) / page_size; i < (lengths[b] + amounts[b] + page_size - 1) / page_size; ++i) {
          table[size_t(b) * max_pages + i] = free_pages.back();
          free_pages.pop_back();
        }
      lengths[b] += amounts[b];
    }
    if (quantized) {
      int8_t* k8 = static_cast<int8_t*>(keys.contents);
      int8_t* v8 = static_cast<int8_t*>(values.contents);
      float* kss = static_cast<float*>(kscale.contents);
      float* vss = static_cast<float*>(vscale.contents);
      for (int b = 0; b < batch; ++b) for (int h = 0; h < heads; ++h) for (int t = 0; t < amounts[b]; ++t)
        for (int g = 0; g < groups; ++g) {
          const int first = g * group_size, stop = std::min(dim, first + group_size);
          const size_t target = index(b, h, lengths[b] - amounts[b] + t, first);
          const size_t si = (target / size_t(dim)) * groups + g;
          CacheQuantizeGroup(key, b, h, t, first, stop, k8, kss, target, si);
          CacheQuantizeGroup(value, b, h, t, first, stop, v8, vss, target, si);
        }
      return;
    }
    if (format) {
      uint16_t* k16 = static_cast<uint16_t*>(keys.contents);
      uint16_t* v16 = static_cast<uint16_t*>(values.contents);
      for (int b = 0; b < batch; ++b) for (int h = 0; h < heads; ++h) for (int t = 0; t < amounts[b]; ++t)
        for (int c = 0; c < dim; ++c) {
          const size_t i = index(b, h, lengths[b] - amounts[b] + t, c);
          k16[i] = attention::Pack16(key.get(b, h, t, c), format);
          v16[i] = attention::Pack16(value.get(b, h, t, c), format);
        }
      return;
    }
    CacheParams p = Base();
    p.count = count; p.ko = CheckedU32(ko, "offset"); p.vo = CheckedU32(vo, "offset");
    for (int i = 0; i < 4; ++i) { p.ks[i] = CheckedU32(size_t(ks[i]), "stride"); p.vs[i] = CheckedU32(size_t(vs[i]), "stride"); }
    const size_t n = size_t(batch) * heads * count * dim;
    Launch("cache_append").Buffer(k).Buffer(v).Raw(keys).Raw(values).Raw(Ints(lengths)).Raw(Ints(amounts))
        .Raw(Ints(table)).Bytes(p).Threads(CheckedU32(n, "append size"));
  }

  void reset(std::vector<int> slots) {
    check_open();
    std::vector<bool> seen(batch, false);
    for (int b : slots) {
      if (b < 0 || b >= batch || seen[b]) throw std::invalid_argument("reset slots must be unique valid indices");
      seen[b] = true;
    }
    for (int b : slots) {
      if (paged)
        for (int i = 0; i < (lengths[b] + page_size - 1) / page_size; ++i) {
          int& page = table[size_t(b) * max_pages + i];
          free_pages.push_back(page);
          page = -1;
        }
      lengths[b] = 0;
    }
  }

  void close() { keys = nil; values = nil; kscale = nil; vscale = nil; closed = true; }
  void set_workspace_reuse(bool) { check_open(); }  // no persistent scratch on Metal
  void validate_kernel(std::string kernel) const {
    check_open();
    // cuda's decode/prefill variants; on metal they all run the same simt cache kernel
    if (kernel == "simt" || kernel == "simt-decode" || kernel == "simt-decode-rows" ||
        kernel == "simt-decode-rows2" || kernel == "simt-prefill")
      return;
    if (quantized) throw std::invalid_argument("INT8 cache currently requires SIMT attention");
    throw std::invalid_argument("unsupported cache attention kernel/device (Tensor Core kernels require CUDA)");
  }

  void attend(const MetalArray& q, MetalArray* out, MetalArray* lse, MetalArray* partial,
              MetalArray* statistics, int hq, int tq, std::vector<int64_t> qs, size_t qo,
              std::vector<int> queries, bool causal, float scale, std::string kernel, int splits) {
    validate_kernel(kernel);
    if (queries.size() != size_t(batch) || splits < 1 || splits > 128)
      throw std::invalid_argument("invalid query lengths/split count");
    for (int b = 0; b < batch; ++b)
      if (queries[b] < 0 || queries[b] > tq || (causal && queries[b] > lengths[b]))
        throw std::invalid_argument("invalid cached query length");
    const auto params = attention::MakeParams({batch, hq, heads, tq, std::max(capacity, tq), dim}, causal, scale);
    attention::MakeView(q, attention::QShape(params), qs, qo);
    const size_t rows = attention::QRows(params);
    attention::CheckSize(*out, rows * dim);
    attention::CheckSize(*lse, rows);
    attention::CheckSize(*partial, rows * dim * splits);
    attention::CheckSize(*statistics, rows * splits);
    if (splits == 1 && (out->buffer != partial->buffer || lse->buffer != statistics->buffer))
      throw std::invalid_argument("single split must alias final output and statistics");
    CacheParams p = Base();
    p.hq = hq; p.tq = tq; p.causal = causal; p.scale = scale; p.splits = splits;
    p.qformat = uint32_t(format);  // with int8 this only picks the query rounding
    p.qo = CheckedU32(qo, "offset");
    for (int i = 0; i < 4; ++i) p.qs[i] = CheckedU32(size_t(qs[i]), "stride");
    const std::string name = std::string("cache_attend_") + DimBucket(dim);
    const bool f32 = !format && !quantized;
    id<MTLBuffer> scales_k = quantized ? kscale : dummy, scales_v = quantized ? vscale : dummy;
    Launch(name.c_str()).Buffer(q).Raw(f32 ? keys : dummy).Raw(f32 ? values : dummy).Raw(Ints(lengths))
        .Raw(Ints(queries)).Raw(Ints(table)).Buffer(*partial).Buffer(*statistics).Bytes(p)
        .Raw(format && !quantized ? keys : dummy).Raw(format && !quantized ? values : dummy)
        .Raw(quantized ? keys : dummy).Raw(quantized ? values : dummy).Raw(scales_k).Raw(scales_v)
        .Groups(MTLSizeMake((tq + 31) / 32, hq, size_t(batch) * splits), 128);
    last_attention_path = "metal";
    if (splits > 1) {
      const uint32_t r = CheckedU32(rows, "rows"), dd = uint32_t(dim), ss = uint32_t(splits);
      Launch("cache_merge").Buffer(*partial).Buffer(*statistics).Buffer(*out).Buffer(*lse)
          .Bytes(r).Bytes(dd).Bytes(ss).Threads(CheckedU32(rows * dim, "merge size"));
    }
  }
};
