// param structs, command-buffer scheduling, arrays and launches for the metal backend

namespace py = pybind11;
typedef float scalar_t;
constexpr size_t ELEM_SIZE = sizeof(scalar_t);
constexpr int MAX_DIMS = 8;
constexpr NSUInteger kThreads = 256;
// commit after this many dispatches so the gpu starts early
constexpr int kDispatchesPerCommit = 128;
// commit even sooner while < kQueuedBuffers buffers are in flight, so a short decode step
// (~70 dispatches) overlaps host encoding with gpu work. scheduling only, same kernel order.
constexpr int kDispatchesPerEarlyCommit = 8;
constexpr size_t kQueuedBuffers = 2;

// ---------------------------------------------------------------------------
// param structs, byte-compatible with the msl structs in kMetalSource
// ---------------------------------------------------------------------------
struct Layout {
  uint32_t ndim, offset;
  int32_t shape[MAX_DIMS], strides[MAX_DIMS];
};
struct GemmParams {
  uint32_t batch, m, k, n, ao, bo, at, bt, al, bl, ast, bst;
};
struct ReduceParams {
  Layout view;
  uint32_t rows, count, maximum, block_per_row;
};
struct BinaryParams {
  Layout a, b;
  uint32_t code;
};
struct AttnParams {
  uint32_t batch, hq, hkv, tq, tk, d, causal;
  float scale;
  uint32_t qo, ko, vo, go;
  uint32_t qs[4], ks[4], vs[4], gs[4];
};

struct CacheParams {
  uint32_t batch, heads, dim, capacity, page_size, max_pages, paged;
  uint32_t hq, tq, causal;
  float scale;
  uint32_t splits, count, qo, ko, vo;
  uint32_t qs[4], ks[4], vs[4];
  uint32_t format, qformat, group_size, groups;
};
struct PackParams {
  uint32_t format, batch, heads, tokens, dim, offset;
  uint32_t strides[4];
};
struct LayerNormParams {
  Layout view;
  uint32_t rows, dim, wo, bo, ws, bs;
  float eps;
};

// int8 kv groups, same rules as kv_cache.h: scale = absmax/127 (floored at smallest normal,
// 1 for all-zero groups), codes round-to-nearest-even, clamped to [-127, 127]
inline bool CacheFinite(float x) { return x <= 3.4028234663852886e38f && x >= -3.4028234663852886e38f; }
inline int CacheInt8Code(float value, float scale) {
  const float ratio = value / scale, lower = std::floor(ratio);
  int code = int(lower);
  const float fraction = ratio - lower;
  if (fraction > 0.5f || (fraction == 0.5f && code % 2 != 0)) ++code;
  return code < -127 ? -127 : (code > 127 ? 127 : code);
}
inline bool CacheQuantizeGroup(const attention::View& x, int b, int h, int t, int first, int stop,
                               int8_t* codes, float* scales, size_t target, size_t scale_index) {
  float maximum = 0;
  for (int c = first; c < stop; ++c) {
    const float value = x.get(b, h, t, c);
    if (!CacheFinite(value)) return false;
    maximum = std::fmax(maximum, std::fabs(value));
  }
  const float scale = maximum == 0 ? 1.0f : std::fmax(float(double(maximum) / 127.0), 1.1754943508222875e-38f);
  for (int c = first; c < stop; ++c) {
    const int code = CacheInt8Code(x.get(b, h, t, c), scale);
    if (!CacheFinite(float(code) * scale)) return false;
    if (codes) codes[target + size_t(c - first)] = int8_t(code);
  }
  if (scales) scales[scale_index] = scale;
  return true;
}

uint32_t CheckedU32(size_t value, const char* what) {
  if (value > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument(std::string(what) + " exceeds the Metal backend's 32-bit index range");
  return static_cast<uint32_t>(value);
}

// ---------------------------------------------------------------------------
// device context: device, queue, library, pipeline cache, open encoder
// ---------------------------------------------------------------------------
class Context {
 public:
  static Context& Get() {
    // leaked on purpose, avoids teardown-order issues at interpreter exit
    static Context* context = new Context();
    return *context;
  }

  id<MTLDevice> device() const { return device_; }

  id<MTLComputeCommandEncoder> Encoder() {
    if (!encoder_) {
      buffer_ = [queue_ commandBuffer];
      encoder_ = [buffer_ computeCommandEncoder];
    }
    return encoder_;
  }

  id<MTLComputePipelineState> Pipeline(const char* name) {
    auto found = pipelines_.find(name);
    if (found != pipelines_.end()) return found->second;
    id<MTLFunction> function = [library_ newFunctionWithName:@(name)];
    if (!function) throw std::runtime_error(std::string("missing Metal kernel ") + name);
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline =
        [device_ newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) throw std::runtime_error(std::string("Metal pipeline ") + name + ": " +
                                            error.localizedDescription.UTF8String);
    // reduction + attention kernels assume 32-lane simdgroups
    if (pipeline.threadExecutionWidth != 32)
      throw std::runtime_error("FlashNeedle Metal kernels require a SIMD width of 32");
    pipelines_[name] = pipeline;
    return pipeline;
  }

  // count a dispatch; commit (no wait) when enough is queued or the gpu is about to go idle
  void Dispatched() {
    ++pending_;
    if (pending_ >= kDispatchesPerCommit || (pending_ >= kDispatchesPerEarlyCommit && GpuStarving())) Commit();
  }

  // serial of the open (or next) command buffer; serials only grow and run in queue order
  uint64_t OpenSerial() const { return serial_; }

  // wait until every command buffer up to `serial` is done (0 = nothing to wait for)
  void WaitFor(uint64_t serial) {
    if (serial > completed_) Synchronize();
  }

  // commit the open command buffer, no wait
  void Commit() {
    if (!encoder_) return;
    [encoder_ endEncoding];
    [buffer_ commit];
    inflight_.push_back(buffer_);
    encoder_ = nil;
    buffer_ = nil;
    pending_ = 0;
    ++serial_;
    if (inflight_.size() > 64) PruneCompleted();
  }

  // commit everything and wait for the gpu
  void Synchronize() {
    Commit();
    std::vector<id<MTLCommandBuffer>> buffers;
    buffers.swap(inflight_);
    for (id<MTLCommandBuffer> buffer : buffers) {
      [buffer waitUntilCompleted];
      if (buffer.status == MTLCommandBufferStatusError)
        throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                 buffer.error.localizedDescription.UTF8String);
    }
    completed_ = serial_ - 1;
  }

 private:
  Context() {
    @autoreleasepool {
      device_ = MTLCreateSystemDefaultDevice();
      if (!device_) throw std::runtime_error("no Metal device is available");
      queue_ = [device_ newCommandQueue];
      MTLCompileOptions* options = [MTLCompileOptions new];
      // precise math: fast math breaks -inf masks, nan propagation and tolerances
      if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
      }
      // pin the msl version; an old deployment target (e.g. conda's) would pick one without atomic_float
      if (@available(macOS 15.0, *)) {
        options.languageVersion = MTLLanguageVersion3_2;
      } else if (@available(macOS 14.0, *)) {
        options.languageVersion = MTLLanguageVersion3_1;
      } else if (@available(macOS 13.0, *)) {
        options.languageVersion = MTLLanguageVersion3_0;
      }
      NSError* error = nil;
      library_ = [device_ newLibraryWithSource:@(kMetalSource) options:options error:&error];
      if (!library_) throw std::runtime_error(std::string("MSL compilation failed: ") +
                                              error.localizedDescription.UTF8String);
    }
  }

  // true if < kQueuedBuffers committed buffers are unfinished (queue completes in order,
  // so checking the kQueuedBuffers-th newest is enough)
  bool GpuStarving() const {
    return inflight_.size() < kQueuedBuffers ||
           inflight_[inflight_.size() - kQueuedBuffers].status >= MTLCommandBufferStatusCompleted;
  }

  void PruneCompleted() {
    std::vector<id<MTLCommandBuffer>> keep;
    for (id<MTLCommandBuffer> buffer : inflight_) {
      if (buffer.status == MTLCommandBufferStatusError)
        throw std::runtime_error(std::string("Metal command buffer failed: ") +
                                 buffer.error.localizedDescription.UTF8String);
      if (buffer.status != MTLCommandBufferStatusCompleted) keep.push_back(buffer);
    }
    inflight_.swap(keep);
  }

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines_;
  id<MTLCommandBuffer> buffer_ = nil;
  id<MTLComputeCommandEncoder> encoder_ = nil;
  std::vector<id<MTLCommandBuffer>> inflight_;
  int pending_ = 0;
  uint64_t serial_ = 1;     // serial of the open (or next) command buffer
  uint64_t completed_ = 0;  // every command buffer up to this serial has finished
};

// ---------------------------------------------------------------------------
// array: flat fp32 MTLBuffer in shared storage
// ---------------------------------------------------------------------------
struct MetalArray {
  explicit MetalArray(size_t n) : size(n) {
    CheckedU32(n, "array size");
    buffer = [Context::Get().device() newBufferWithLength:std::max(n, size_t(1)) * ELEM_SIZE
                                                  options:MTLResourceStorageModeShared];
    if (!buffer) throw std::bad_alloc();
    ptr = static_cast<scalar_t*>(buffer.contents);
  }
  size_t ptr_as_int() const { return reinterpret_cast<size_t>(ptr); }

  id<MTLBuffer> buffer;
  scalar_t* ptr;
  size_t size;
  // last command buffer that wrote this array (0 = never), so host reads only wait when needed
  uint64_t gpu_write = 0;
};

// binds args in order and records one dispatch
class Launch {
 public:
  explicit Launch(const char* kernel)
      : context_(Context::Get()), encoder_(context_.Encoder()), pipeline_(context_.Pipeline(kernel)) {
    [encoder_ setComputePipelineState:pipeline_];
  }
  // const binds are inputs; anything bound via a mutable ref (`*out`) counts as written
  Launch& Buffer(const MetalArray& array) {
    [encoder_ setBuffer:array.buffer offset:0 atIndex:index_++];
    return *this;
  }
  Launch& Buffer(MetalArray& array) {
    array.gpu_write = context_.OpenSerial();
    [encoder_ setBuffer:array.buffer offset:0 atIndex:index_++];
    return *this;
  }
  Launch& Raw(id<MTLBuffer> buffer) {
    [encoder_ setBuffer:buffer offset:0 atIndex:index_++];
    return *this;
  }
  template <typename T>
  Launch& Bytes(const T& value) {
    [encoder_ setBytes:&value length:sizeof(T) atIndex:index_++];
    return *this;
  }
  // one thread per element (apple gpus allow non-uniform threadgroups)
  void Threads(size_t count) {
    const NSUInteger width = std::min(kThreads, pipeline_.maxTotalThreadsPerThreadgroup);
    [encoder_ dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    context_.Dispatched();
  }
  void Groups(MTLSize grid, NSUInteger threads) {
    if (pipeline_.maxTotalThreadsPerThreadgroup < threads)
      throw std::runtime_error("Metal kernel cannot run the required threadgroup size");
    [encoder_ dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    context_.Dispatched();
  }

 private:
  Context& context_;
  id<MTLComputeCommandEncoder> encoder_;
  id<MTLComputePipelineState> pipeline_;
  NSUInteger index_ = 0;
};

Layout MakeLayout(const std::vector<int32_t>& shape, const std::vector<int32_t>& strides,
                  size_t offset) {
  if (shape.size() > MAX_DIMS || shape.size() != strides.size())
    throw std::invalid_argument("Metal views support at most 8 dimensions");
  Layout layout{};
  layout.ndim = static_cast<uint32_t>(shape.size());
  layout.offset = CheckedU32(offset, "view offset");
  size_t count = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    layout.shape[i] = shape[i];
    layout.strides[i] = strides[i];
    count *= size_t(std::max(shape[i], 0));
  }
  CheckedU32(count, "view size");
  return layout;
}

size_t Count(const std::vector<int32_t>& shape) {
  size_t count = 1;
  for (int32_t n : shape) count *= size_t(std::max(n, 0));
  return count;
}
