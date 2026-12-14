// device allocator + metadata upload runtime, included inside needle::cuda before CudaArray
// avoids per-op cudaMalloc/cudaFree + pageable H2D copies (both stall the host on the device).
//   allocator: caching (default) | direct (plain cudaMalloc/cudaFree) | caching-poison
//   upload:    async   (default) | sync   (pageable cudaMemcpy)
// contract: every kernel + copy runs on one stream, so a freed block can be reused right away
// (later use is stream-ordered after all earlier readers).
// memory is uninitialized in every mode; caching-poison fills blocks w/ 0xFF (fp32 NaN) to catch stale reads.
// NeedleStream() is the legacy default stream except during a decode-graph capture.
// graph-private pools: blocks allocated during a capture stay in that graph's pool while it
// lives (a replay never writes someone else's memory), then move to the shared pool.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct DeviceBlock {
  void* ptr = nullptr;
  size_t bytes = 0;      // capacity actually reserved
  bool pooled = false;   // back to the pool on release, else cudaFree
  unsigned pool = 0;     // 0 = shared pool, else the capturing graph's pool
};

// legacy default stream unless a decode-graph capture is active
inline cudaStream_t& NeedleStreamSlot() { static cudaStream_t stream = 0; return stream; }
inline cudaStream_t NeedleStream() { return NeedleStreamSlot(); }

struct RuntimeStats {
  size_t device_mallocs = 0, device_frees = 0, pool_hits = 0, pool_misses = 0;
  size_t sync_uploads = 0, async_uploads = 0, pinned_allocations = 0, staging_waits = 0;
  size_t live_bytes = 0, peak_live_bytes = 0, pooled_free_bytes = 0, peak_reserved_bytes = 0;
  size_t graph_captures = 0, graph_pool_free_bytes = 0;
};

class DeviceRuntime {
 public:
  enum class Allocator { Direct, Caching, CachingPoison };
  enum class UploadMode { Sync, Async };

  static DeviceRuntime& Get() {
    // leaked on purpose: python may free arrays after static destructors run
    static DeviceRuntime* runtime = new DeviceRuntime();
    return *runtime;
  }

  DeviceBlock Allocate(size_t requested) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t want = std::max(requested, size_t(1));
    DeviceBlock block;
    if (allocator_ == Allocator::Direct) {
      block.bytes = want;
      block.ptr = MallocOrFlush(want);
    } else if (capture_pool_) {
      // during capture: take from the graph's own pool. no flush (can't sync mid-capture)
      block.bytes = RoundBytes(want);
      block.pooled = true;
      block.pool = capture_pool_;
      auto& pool = graph_pools_.at(capture_pool_);
      auto it = pool.find(block.bytes);
      if (it != pool.end() && !it->second.empty()) {
        block.ptr = it->second.back();
        it->second.pop_back();
        stats_.graph_pool_free_bytes -= block.bytes;
        ++stats_.pool_hits;
      } else {
        void* ptr = nullptr;
        const cudaError_t err = cudaMalloc(&ptr, block.bytes);
        if (err != cudaSuccess) cudaGetLastError();
        Check(err);
        block.ptr = ptr;
        ++stats_.device_mallocs;
        ++stats_.pool_misses;
      }
      if (allocator_ == Allocator::CachingPoison)
        Check(cudaMemsetAsync(block.ptr, 0xFF, block.bytes, NeedleStream()));
    } else {
      block.bytes = RoundBytes(want);
      block.pooled = true;
      auto it = free_.find(block.bytes);
      if (it != free_.end() && !it->second.empty()) {
        block.ptr = it->second.back();
        it->second.pop_back();
        stats_.pooled_free_bytes -= block.bytes;
        ++stats_.pool_hits;
      } else {
        block.ptr = MallocOrFlush(block.bytes);
        ++stats_.pool_misses;
      }
      if (allocator_ == Allocator::CachingPoison)
        Check(cudaMemsetAsync(block.ptr, 0xFF, block.bytes, NeedleStream()));
    }
    stats_.live_bytes += block.bytes;
    stats_.peak_live_bytes = std::max(stats_.peak_live_bytes, stats_.live_bytes);
    stats_.peak_reserved_bytes = std::max(stats_.peak_reserved_bytes,
                                          stats_.live_bytes + stats_.pooled_free_bytes);
    return block;
  }

  // never throws: called from destructors
  void Release(const DeviceBlock& block) noexcept {
    if (!block.ptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.live_bytes -= std::min(stats_.live_bytes, block.bytes);
    if (block.pool) {
      // graph's block stays in its pool while the graph lives; a replay may write it
      auto graph = graph_pools_.find(block.pool);
      if (graph != graph_pools_.end()) {
        try {
          graph->second[block.bytes].push_back(block.ptr);
          stats_.graph_pool_free_bytes += block.bytes;
          return;
        } catch (...) {
          // can't record it: leak rather than hand a replayed block to another owner
          return;
        }
      }
      // graph is gone, so it's ordinary pooled memory now
    }
    if (block.pooled && allocator_ != Allocator::Direct) {
      try {
        free_[block.bytes].push_back(block.ptr);
        stats_.pooled_free_bytes += block.bytes;
        return;
      } catch (...) {}  // free list alloc failed: fall back to cudaFree
    }
    cudaFree(block.ptr);
    ++stats_.device_frees;
  }

  // H2D copy of small host data (metadata, inputs). async mode stages through pinned memory,
  // so the caller's buffer is reusable right away and the copy stays stream-ordered.
  void Upload(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
    std::lock_guard<std::mutex> lock(mutex_);
    // a captured copy would re-read a recycled staging buffer on every replay
    if (capture_pool_) throw std::runtime_error("host-to-device upload during decode-graph capture");
    if (upload_ == UploadMode::Sync) {
      Check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
      ++stats_.sync_uploads;
      return;
    }
    Staging staging = AcquireStaging(bytes);
    std::memcpy(staging.host, src, bytes);
    Check(cudaMemcpyAsync(dst, staging.host, bytes, cudaMemcpyHostToDevice, 0));
    Check(cudaEventRecord(staging.done, 0));
    pending_.push_back(staging);
    ++stats_.async_uploads;
  }

  void SetModes(const std::string& allocator, const std::string& upload) {
    const Allocator a = ParseAllocator(allocator);
    const UploadMode u = ParseUpload(upload);
    std::lock_guard<std::mutex> lock(mutex_);
    if (capture_pool_) throw std::runtime_error("cannot change runtime modes during decode-graph capture");
    allocator_ = a;
    upload_ = u;
    if (allocator_ == Allocator::Direct) ReleaseCachedLocked();
  }

  std::pair<std::string, std::string> Modes() {
    std::lock_guard<std::mutex> lock(mutex_);
    const char* a = allocator_ == Allocator::Direct ? "direct"
                  : allocator_ == Allocator::Caching ? "caching" : "caching-poison";
    return {a, upload_ == UploadMode::Sync ? "sync" : "async"};
  }

  // syncs the device, then frees cached device + idle pinned blocks.
  // graph pools untouched (their graphs may still replay)
  void EmptyCache() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (capture_pool_) throw std::runtime_error("cannot empty the cache during decode-graph capture");
    ReleaseCachedLocked();
  }

  // ---- decode-graph capture ----
  // start capturing NeedleStream() work into a graph w/ a fresh private pool.
  // needs the caching allocator; returns the pool id.
  unsigned BeginCapture() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (capture_pool_) throw std::runtime_error("a decode-graph capture is already active");
    if (allocator_ == Allocator::Direct)
      throw std::runtime_error("decode-graph capture requires NEEDLE_CUDA_ALLOCATOR=caching or caching-poison");
    if (!capture_stream_) {
      // blocking stream: a stray launch on the legacy stream during capture fails loudly
      // (implicit sync) instead of silently running outside the graph
      Check(cudaStreamCreateWithFlags(&capture_stream_, cudaStreamDefault));
    }
    const unsigned id = next_pool_++;
    graph_pools_.emplace(id, PoolMap{});
    // relaxed mode: cudaMalloc + attribute queries stay legal on this thread
    const cudaError_t err = cudaStreamBeginCapture(capture_stream_, cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
      cudaGetLastError();
      graph_pools_.erase(id);
      Check(err);
    }
    capture_pool_ = id;
    NeedleStreamSlot() = capture_stream_;
    return id;
  }

  // end the capture and return the graph; throws (after cleanup) if the capture was
  // invalidated, then the caller destroys the pool
  cudaGraph_t EndCapture() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!capture_pool_) throw std::runtime_error("no decode-graph capture is active");
    cudaGraph_t graph = nullptr;
    const cudaError_t err = cudaStreamEndCapture(capture_stream_, &graph);
    NeedleStreamSlot() = 0;
    capture_pool_ = 0;
    if (err != cudaSuccess) {
      cudaGetLastError();
      if (graph) cudaGraphDestroy(graph);
      Check(err);
    }
    ++stats_.graph_captures;
    return graph;
  }

  bool Capturing() {
    std::lock_guard<std::mutex> lock(mutex_);
    return capture_pool_ != 0;
  }

  // destroyed graph: free blocks go to the shared pool now, tensor-owned ones when released.
  // safe since replays and later reuse are on the same stream
  void DestroyGraphPool(unsigned id) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = graph_pools_.find(id);
    if (it == graph_pools_.end()) return;
    for (auto& entry : it->second)
      for (void* ptr : entry.second) {
        stats_.graph_pool_free_bytes -= std::min(stats_.graph_pool_free_bytes, entry.first);
        try {
          if (allocator_ == Allocator::Direct) throw 0;
          free_[entry.first].push_back(ptr);
          stats_.pooled_free_bytes += entry.first;
        } catch (...) { cudaFree(ptr); ++stats_.device_frees; }
      }
    graph_pools_.erase(it);
  }

  RuntimeStats Stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
  }

  // clears counters + peaks; live/pooled byte totals stay
  void ResetCounters() {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t live = stats_.live_bytes, pooled = stats_.pooled_free_bytes;
    const size_t graph_free = stats_.graph_pool_free_bytes;
    stats_ = RuntimeStats{};
    stats_.graph_pool_free_bytes = graph_free;
    stats_.live_bytes = stats_.peak_live_bytes = live;
    stats_.pooled_free_bytes = pooled;
    stats_.peak_reserved_bytes = live + pooled;
  }

  static Allocator ParseAllocator(const std::string& s) {
    if (s == "direct") return Allocator::Direct;
    if (s == "caching") return Allocator::Caching;
    if (s == "caching-poison") return Allocator::CachingPoison;
    throw std::invalid_argument("NEEDLE_CUDA_ALLOCATOR must be direct, caching or caching-poison");
  }
  static UploadMode ParseUpload(const std::string& s) {
    if (s == "sync") return UploadMode::Sync;
    if (s == "async") return UploadMode::Async;
    throw std::invalid_argument("NEEDLE_CUDA_UPLOAD must be sync or async");
  }

  // size classes: 512 B steps below 1 MiB, 2 MiB steps above. only same-class reuse,
  // which bounds the waste per block
  static size_t RoundBytes(size_t bytes) {
    constexpr size_t small = 512, large = size_t(2) << 20, limit = size_t(1) << 20;
    const size_t step = bytes < limit ? small : large;
    if (bytes > SIZE_MAX - step) throw std::invalid_argument("device allocation exceeds size_t");
    return (bytes + step - 1) / step * step;
  }

 private:
  struct Staging { void* host = nullptr; size_t bytes = 0; cudaEvent_t done = nullptr; };
  using PoolMap = std::unordered_map<size_t, std::vector<void*>>;
  static constexpr size_t kMaxPending = 4096;

  static void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  void* MallocOrFlush(size_t bytes) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err == cudaErrorMemoryAllocation && stats_.pooled_free_bytes) {
      cudaGetLastError();  // clear the alloc error before retrying
      ReleaseCachedLocked();
      err = cudaMalloc(&ptr, bytes);
    }
    // clear the error slot so a later launch check doesn't report this failure
    if (err != cudaSuccess) cudaGetLastError();
    Check(err);
    ++stats_.device_mallocs;
    return ptr;
  }

  void ReleaseCachedLocked() {
    // pending kernels may still be using pooled blocks (as their new owners' storage),
    // so sync first to make cudaFree's ordering explicit
    Check(cudaDeviceSynchronize());
    for (auto& entry : free_)
      for (void* ptr : entry.second) { cudaFree(ptr); ++stats_.device_frees; }
    free_.clear();
    stats_.pooled_free_bytes = 0;
    for (Staging& s : pending_) idle_staging_.push_back(s);
    pending_.clear();
    for (Staging& s : idle_staging_) { cudaFreeHost(s.host); cudaEventDestroy(s.done); }
    idle_staging_.clear();
  }

  Staging AcquireStaging(size_t bytes) {
    // recycle finished copies in submission order, non-blocking
    size_t done = 0;
    while (done < pending_.size()) {
      const cudaError_t status = cudaEventQuery(pending_[done].done);
      if (status == cudaErrorNotReady) break;
      Check(status);
      ++done;
    }
    if (pending_.size() >= kMaxPending && done == 0) {
      Check(cudaEventSynchronize(pending_.front().done));  // bound pinned memory
      ++stats_.staging_waits;
      done = 1;
    }
    idle_staging_.insert(idle_staging_.end(), pending_.begin(), pending_.begin() + done);
    pending_.erase(pending_.begin(), pending_.begin() + done);
    size_t best = idle_staging_.size();
    for (size_t i = 0; i < idle_staging_.size(); ++i)
      if (idle_staging_[i].bytes >= bytes &&
          (best == idle_staging_.size() || idle_staging_[i].bytes < idle_staging_[best].bytes)) best = i;
    if (best != idle_staging_.size()) {
      Staging s = idle_staging_[best];
      idle_staging_.erase(idle_staging_.begin() + best);
      return s;
    }
    Staging s;
    s.bytes = std::max(RoundBytes(bytes), size_t(4096));
    Check(cudaHostAlloc(&s.host, s.bytes, cudaHostAllocDefault));
    const cudaError_t event = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming);
    if (event != cudaSuccess) { cudaFreeHost(s.host); Check(event); }
    ++stats_.pinned_allocations;
    return s;
  }

  DeviceRuntime() {
    const char* a = std::getenv("NEEDLE_CUDA_ALLOCATOR");
    const char* u = std::getenv("NEEDLE_CUDA_UPLOAD");
    // caching/async by default; direct/sync as the escape hatch
    allocator_ = ParseAllocator(a && *a ? a : "caching");
    upload_ = ParseUpload(u && *u ? u : "async");
  }

  std::mutex mutex_;
  Allocator allocator_ = Allocator::Caching;
  UploadMode upload_ = UploadMode::Async;
  std::unordered_map<size_t, std::vector<void*>> free_;
  std::vector<Staging> pending_, idle_staging_;
  RuntimeStats stats_;
  // decode-graph state
  std::unordered_map<unsigned, PoolMap> graph_pools_;
  unsigned capture_pool_ = 0, next_pool_ = 1;
  cudaStream_t capture_stream_ = nullptr;
};

inline DeviceBlock DeviceAllocate(size_t bytes) { return DeviceRuntime::Get().Allocate(bytes); }
inline void DeviceRelease(const DeviceBlock& block) noexcept { DeviceRuntime::Get().Release(block); }
inline void DeviceUpload(void* dst, const void* src, size_t bytes) {
  DeviceRuntime::Get().Upload(dst, src, bytes);
}
