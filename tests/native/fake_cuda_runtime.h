// fake CUDA runtime for src/cuda_runtime.cuh: records calls so the allocator/upload logic
// runs without a GPU (host logic only, no device ordering or timing)
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <algorithm>

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2, cudaErrorNotReady = 600,
                   cudaErrorStreamCaptureInvalidated = 901 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
struct FakeEvent { bool complete = false; };
typedef FakeEvent* cudaEvent_t;
const unsigned cudaHostAllocDefault = 0, cudaEventDisableTiming = 2;
// streams, capture and graphs
struct FakeStream { int id = 0; };
typedef FakeStream* cudaStream_t;
struct FakeGraph { int nodes = 0; };
typedef FakeGraph* cudaGraph_t;
const unsigned cudaStreamDefault = 0;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1,
                             cudaStreamCaptureModeRelaxed = 2 };

struct FakeCuda {
  int mallocs = 0, frees = 0, syncs = 0, memcpys = 0, async_memcpys = 0, memsets = 0;
  int host_allocs = 0, host_frees = 0, event_waits = 0;
  size_t device_capacity = SIZE_MAX, device_used = 0;
  bool events_complete_immediately = false;
  std::set<void*> live;                 // Device blocks currently cudaMalloc'ed.
  std::set<cudaEvent_t> events;
  unsigned char last_memset = 0;
  // stream of the last async memset/copy, capture state, injected failure
  cudaStream_t last_stream = nullptr, capturing = nullptr;
  int streams_created = 0, captures = 0, graphs_live = 0;
  bool invalidate_capture = false;
  cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeGlobal;
};
inline FakeCuda& Fake() { static FakeCuda f; return f; }
static thread_local cudaError_t fake_last_error = cudaSuccess;

inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "ok" : "fake cuda error"; }
inline cudaError_t cudaGetLastError() { cudaError_t e = fake_last_error; fake_last_error = cudaSuccess; return e; }
inline cudaError_t cudaMalloc(void** p, size_t bytes) {
  FakeCuda& f = Fake();
  if (f.device_used + bytes > f.device_capacity) { fake_last_error = cudaErrorMemoryAllocation; return cudaErrorMemoryAllocation; }
  *p = std::malloc(bytes + sizeof(size_t));
  *static_cast<size_t*>(*p) = bytes;
  *p = static_cast<size_t*>(*p) + 1;
  f.device_used += bytes; f.live.insert(*p); ++f.mallocs; return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
  FakeCuda& f = Fake();
  if (!f.live.erase(p)) throw std::logic_error("fake cudaFree of unknown pointer");
  size_t* base = static_cast<size_t*>(p) - 1;
  f.device_used -= *base; std::free(base); ++f.frees; return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); ++Fake().memcpys; return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t st) { std::memcpy(d, s, n); Fake().last_stream = st; ++Fake().async_memcpys; return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t st) { std::memset(d, v, n); Fake().last_stream = st; Fake().last_memset = (unsigned char)v; ++Fake().memsets; return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { ++Fake().syncs; for (auto e : Fake().events) e->complete = true; return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { *p = std::malloc(n); ++Fake().host_allocs; return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); ++Fake().host_frees; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = new FakeEvent(); Fake().events.insert(*e); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { Fake().events.erase(e); delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) { e->complete = Fake().events_complete_immediately; return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t e) { return e->complete ? cudaSuccess : cudaErrorNotReady; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { e->complete = true; ++Fake().event_waits; return cudaSuccess; }
inline void FakeCompleteAllEvents() { for (auto e : Fake().events) e->complete = true; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* st, unsigned) { *st = new FakeStream{++Fake().streams_created}; return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t st, cudaStreamCaptureMode mode) {
  if (Fake().capturing) return cudaErrorStreamCaptureInvalidated;
  Fake().capturing = st; Fake().capture_mode = mode; return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t st, cudaGraph_t* graph) {
  FakeCuda& f = Fake();
  if (f.capturing != st) return cudaErrorStreamCaptureInvalidated;
  f.capturing = nullptr;
  if (f.invalidate_capture) { *graph = nullptr; return cudaErrorStreamCaptureInvalidated; }
  *graph = new FakeGraph(); ++f.captures; ++f.graphs_live; return cudaSuccess;
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; --Fake().graphs_live; return cudaSuccess; }
