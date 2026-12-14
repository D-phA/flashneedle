// host-only checks of the allocator/upload logic in src/cuda_runtime.cuh
#include "fake_cuda_runtime.h"
#include <cstdio>
#include "../../src/cuda_runtime.cuh"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

int main(int argc, char** argv) {
  // Environment mode: report what the environment selected, or the error.
  if (argc == 2 && std::string(argv[1]) == "--modes") {
    try { auto m = DeviceRuntime::Get().Modes(); std::printf("%s/%s\n", m.first.c_str(), m.second.c_str()); }
    catch (const std::invalid_argument& e) { std::printf("invalid: %s\n", e.what()); }
    return 0;
  }
  DeviceRuntime& rt = DeviceRuntime::Get();
  FakeCuda& f = Fake();

  // empty env defaults to caching/async; checks below start from direct/sync
  CHECK(rt.Modes().first == "caching" && rt.Modes().second == "async");
  rt.SetModes("direct", "sync");
  CHECK(rt.Modes().first == "direct" && rt.Modes().second == "sync");
  { DeviceBlock b = rt.Allocate(100); CHECK(b.bytes == 100 && !b.pooled); rt.Release(b); }
  CHECK(f.mallocs == 1 && f.frees == 1);
  { DeviceBlock b = rt.Allocate(0); CHECK(b.bytes == 1 && b.ptr); rt.Release(b); }

  // Size classes.
  CHECK(DeviceRuntime::RoundBytes(1) == 512 && DeviceRuntime::RoundBytes(512) == 512);
  CHECK(DeviceRuntime::RoundBytes(513) == 1024);
  CHECK(DeviceRuntime::RoundBytes((1u << 20) - 1) == (1u << 20));
  CHECK(DeviceRuntime::RoundBytes((1u << 20) + 1) == (2u << 20));
  CHECK(DeviceRuntime::RoundBytes(5u << 20) == (6u << 20));
  bool threw = false;
  try { DeviceRuntime::RoundBytes(SIZE_MAX); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw);

  // Mode parsing rejects unknown values without changing modes.
  threw = false;
  try { rt.SetModes("cached", "sync"); } catch (const std::invalid_argument&) { threw = true; }
  CHECK(threw && rt.Modes().first == "direct");

  // Caching: steady-state reuse makes no further device calls.
  rt.SetModes("caching", "sync");
  rt.ResetCounters();
  const int mallocs = f.mallocs, frees = f.frees;
  void* first;
  { DeviceBlock a = rt.Allocate(4000); first = a.ptr; CHECK(a.pooled && a.bytes == 4096); rt.Release(a); }
  for (int i = 0; i < 100; ++i) { DeviceBlock a = rt.Allocate(3900); CHECK(a.ptr == first); rt.Release(a); }
  CHECK(f.mallocs == mallocs + 1 && f.frees == frees);
  RuntimeStats s = rt.Stats();
  CHECK(s.pool_hits == 100 && s.pool_misses == 1 && s.device_mallocs == 1 && s.device_frees == 0);
  CHECK(s.live_bytes == 0 && s.pooled_free_bytes == 4096 && s.peak_live_bytes == 4096);

  // Two live blocks of one class are distinct; a different class does not reuse them.
  { DeviceBlock a = rt.Allocate(4096), b = rt.Allocate(4096), c = rt.Allocate(8192);
    CHECK(a.ptr != b.ptr && c.ptr != a.ptr && c.ptr != b.ptr);
    CHECK(rt.Stats().live_bytes == 4096 * 2 + 8192);
    rt.Release(a); rt.Release(b); rt.Release(c); }
  CHECK(rt.Stats().pooled_free_bytes == 4096 * 2 + 8192 && rt.Stats().peak_reserved_bytes == 4096 * 2 + 8192);

  // A direct block released while caching is freed, never pooled under a wrong size.
  rt.SetModes("direct", "sync");
  CHECK(f.live.empty());                   // Leaving caching mode returns the pool.
  DeviceBlock direct = rt.Allocate(700);
  rt.SetModes("caching", "sync");
  int before = f.frees; rt.Release(direct); CHECK(f.frees == before + 1);
  CHECK(rt.Stats().pooled_free_bytes == 0);

  // A pooled block released after switching to direct is freed.
  DeviceBlock pooled = rt.Allocate(700);
  rt.SetModes("direct", "sync");
  before = f.frees; rt.Release(pooled); CHECK(f.frees == before + 1 && f.live.empty());

  // Poison mode fills every handed-out block, fresh or reused.
  rt.SetModes("caching-poison", "sync");
  int memsets = f.memsets;
  { DeviceBlock a = rt.Allocate(64); CHECK(static_cast<unsigned char*>(a.ptr)[63] == 0xFF); rt.Release(a); }
  { DeviceBlock a = rt.Allocate(64); CHECK(f.memsets == memsets + 2 && f.last_memset == 0xFF); rt.Release(a); }

  // Out of memory: cached blocks are returned and the request retried once.
  rt.SetModes("caching", "sync");
  { DeviceBlock a = rt.Allocate(1 << 20); CHECK(a.bytes == (2u << 20)); rt.Release(a); }
  // 3 MiB free plus the 2 MiB pooled block: the 4 MiB class fits only after flushing.
  f.device_capacity = f.device_used + (3u << 20);
  { DeviceBlock big = rt.Allocate(3 << 20); CHECK(big.ptr && rt.Stats().pooled_free_bytes == 0); rt.Release(big); }
  rt.EmptyCache();
  f.device_capacity = 1024;
  threw = false;
  try { rt.Allocate(4096); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw && cudaGetLastError() == cudaSuccess);
  f.device_capacity = SIZE_MAX;

  // Sync uploads use cudaMemcpy; async uploads stage through pinned memory.
  int src[4] = {1, 2, 3, 4}, dst[4] = {0, 0, 0, 0};
  rt.SetModes("caching", "sync");
  int memcpys = f.memcpys;
  rt.Upload(dst, src, sizeof(src)); CHECK(f.memcpys == memcpys + 1 && dst[3] == 4);
  rt.SetModes("caching", "async");
  rt.ResetCounters();
  src[0] = 9; rt.Upload(dst, src, sizeof(src));
  CHECK(dst[0] == 9 && f.async_memcpys == 1 && rt.Stats().pinned_allocations == 1);
  // A staging buffer is not reused while its copy may be pending.
  rt.Upload(dst, src, sizeof(src));
  CHECK(rt.Stats().pinned_allocations == 2);
  // Completed copies are recycled without new pinned allocations.
  FakeCompleteAllEvents();
  for (int i = 0; i < 10; ++i) { FakeCompleteAllEvents(); rt.Upload(dst, src, sizeof(src)); }
  CHECK(rt.Stats().pinned_allocations == 2 && rt.Stats().async_uploads == 12);
  // Pending staging is bounded: the oldest copy is waited on, not leaked.
  for (int i = 0; i < 4200; ++i) rt.Upload(dst, src, sizeof(src));
  CHECK(rt.Stats().staging_waits > 0 && rt.Stats().pinned_allocations <= 4097);
  rt.Upload(dst, src, 0);                  // Zero-byte upload is a no-op.

  // EmptyCache synchronizes and returns pooled device and pinned host memory.
  int syncs = f.syncs;
  rt.EmptyCache();
  CHECK(f.syncs == syncs + 1 && f.live.empty() && f.host_allocs == f.host_frees && f.events.empty());
  rt.SetModes("direct", "sync");

  // ---- decode-graph pools ----------------------------------------------------
  CHECK(NeedleStream() == nullptr);
  threw = false;                                   // The direct allocator cannot capture.
  try { rt.BeginCapture(); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw && !rt.Capturing() && NeedleStream() == nullptr);
  rt.SetModes("caching", "async");
  rt.ResetCounters();
  DeviceBlock shared = rt.Allocate(4096);          // Shared pool, alive through the capture.
  DeviceBlock spare = rt.Allocate(4096); rt.Release(spare);   // A free shared block of the class.
  const size_t shared_free = rt.Stats().pooled_free_bytes;
  const unsigned pool = rt.BeginCapture();
  CHECK(pool != 0 && rt.Capturing() && NeedleStream() != nullptr && f.capturing == NeedleStream());
  CHECK(f.capture_mode == cudaStreamCaptureModeRelaxed);
  int graph_mallocs = f.mallocs;
  DeviceBlock g1 = rt.Allocate(4000);              // Not the free shared block: the graph's own.
  CHECK(g1.pool == pool && g1.ptr != spare.ptr && f.mallocs == graph_mallocs + 1);
  CHECK(rt.Stats().pooled_free_bytes == shared_free);
  void* g1_ptr = g1.ptr;
  rt.Release(g1);                                  // Back to the graph's pool...
  CHECK(rt.Stats().graph_pool_free_bytes == 4096 && rt.Stats().pooled_free_bytes == shared_free);
  DeviceBlock g2 = rt.Allocate(4096);              // ...and reused within the capture.
  CHECK(g2.ptr == g1_ptr && g2.pool == pool && f.mallocs == graph_mallocs + 1);
  DeviceBlock g3 = rt.Allocate(100);
  threw = false;                                   // No host uploads, mode changes or flushes.
  try { rt.Upload(dst, src, sizeof(src)); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw);
  threw = false;
  try { rt.SetModes("caching", "sync"); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw && rt.Modes().second == "async");
  threw = false;
  try { rt.EmptyCache(); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw);
  threw = false;
  try { rt.BeginCapture(); } catch (const std::runtime_error&) { threw = true; }
  CHECK(threw);
  cudaGraph_t graph = rt.EndCapture();
  CHECK(graph && !rt.Capturing() && NeedleStream() == nullptr && rt.Stats().graph_captures == 1);
  rt.Release(g3);                                  // Freed after capture: stays the graph's.
  rt.Release(g2);
  CHECK(rt.Stats().graph_pool_free_bytes == 4096 + 512 && rt.Stats().pooled_free_bytes == shared_free);
  { DeviceBlock after = rt.Allocate(4096);         // Eager work never receives a graph block.
    CHECK(after.pool == 0 && after.ptr != g1_ptr); rt.Release(after); }
  DeviceBlock outlives;                            // A capture-time block still owned at destroy.
  { const unsigned second = rt.BeginCapture(); outlives = rt.Allocate(2048); CHECK(outlives.pool == second);
    cudaGraph_t g = rt.EndCapture(); cudaGraphDestroy(g); rt.DestroyGraphPool(second); }
  rt.DestroyGraphPool(pool);                       // Free graph blocks join the shared pool.
  cudaGraphDestroy(graph);
  CHECK(rt.Stats().graph_pool_free_bytes == 0 && rt.Stats().pooled_free_bytes == shared_free + 4096 + 512);
  { DeviceBlock reuse = rt.Allocate(4096); CHECK(reuse.ptr == g1_ptr || reuse.ptr == spare.ptr); rt.Release(reuse); }
  before = static_cast<int>(rt.Stats().pooled_free_bytes);
  rt.Release(outlives);                            // Its graph is gone: ordinary pooled memory.
  CHECK(rt.Stats().pooled_free_bytes == size_t(before) + 2048);
  rt.Release(shared);
  // Poison mode fills capture-time blocks on the capture stream.
  rt.SetModes("caching-poison", "async");
  { const unsigned third = rt.BeginCapture(); DeviceBlock p = rt.Allocate(64);
    CHECK(f.last_stream == NeedleStream() && f.last_stream != nullptr && f.last_memset == 0xFF);
    rt.Release(p); cudaGraph_t g = rt.EndCapture(); cudaGraphDestroy(g); rt.DestroyGraphPool(third); }
  // An invalidated capture throws and leaves no capture active.
  rt.SetModes("caching", "async");
  { const unsigned fourth = rt.BeginCapture(); f.invalidate_capture = true;
    threw = false;
    try { rt.EndCapture(); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw && !rt.Capturing() && NeedleStream() == nullptr);
    f.invalidate_capture = false; rt.DestroyGraphPool(fourth); }
  CHECK(f.graphs_live == 0);
  rt.EmptyCache();
  CHECK(f.live.empty());
  rt.SetModes("direct", "sync");

  // Separate calls: GCC checks each branch of a conditional format string.
  if (failures) { std::printf("runtime allocator tests FAILED (%d)\n", failures); return 1; }
  std::printf("runtime allocator tests passed\n");
  return 0;
}
