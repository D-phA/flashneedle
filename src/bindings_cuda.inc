// python bindings of the project's kernels, included inside the cuda module's init function
  // skinny gemm (NEEDLE_CUDA_MATMUL=skinny); plan exposed so tests can check the python mirror
  m.def("matmul_skinny", MatmulSkinny);
  m.def("matmul_skinny_plan", [](size_t batch, size_t k, size_t n, int multiprocessors) {
    const SkinnyPlan plan = SkinnyPlanFor(batch, k, n, multiprocessors);
    return std::make_pair(plan.chunk, plan.splits);
  });
  // skinny2 (also wide's M <= 8 path): more loads in flight, single-launch reduce
  m.def("matmul_skinny2", MatmulSkinny2);
  m.def("matmul_skinny2_plan", [](size_t batch, size_t k, size_t n, int multiprocessors) {
    const SkinnyPlan plan = Skinny2PlanFor(batch, k, n, multiprocessors);
    return std::make_pair(plan.chunk, plan.splits);
  });
  // wide (default): 128x128 prompt gemm tiles; rule + arch gate exposed for their mirrors
  m.def("matmul_wide", MatmulWide);
  m.def("matmul_stream", MatmulStream);
  m.def("matmul_grouped3", MatmulGrouped3);
  m.def("matmul_wide_worthwhile", [](size_t batch, size_t m, size_t n, int multiprocessors, int rate_x20) {
    return WideWorthwhile(batch, m, n, multiprocessors, rate_x20);
  }, py::arg("batch"), py::arg("m"), py::arg("n"), py::arg("multiprocessors"), py::arg("rate_x20") = 40);
  m.def("matmul_wide_rate", WideRateX20);
  m.def("matmul_wide_device_rate", WideDeviceRate);
  m.def("matmul_wide_lanes_eligible", WideLanesEligible);
  m.def("matmul_wide_device_eligible", WideDeviceEligible);
  // bias/relu/residual fused into the gemm store (NEEDLE_LINEAR_EPILOGUE); bias, residual can be None
  m.def("matmul_epilogue", MatmulEpilogue);

  m.def("layer_norm_inference", LayerNormInferenceT<false>);
  m.def("layer_norm_shared", LayerNormSharedT<false>);
  // row layernorm (default): same contracts, one CTA per row
  m.def("layer_norm_inference_row", LayerNormInferenceT<true>);
  m.def("layer_norm_shared_row", LayerNormSharedT<true>);
  m.def("layer_norm_row_plan", [](int dim) {
    const LayerNormRowPlan plan = LayerNormRowPlanFor(dim);
    return std::make_pair(plan.threads, plan.vpt);
  });
#ifdef NEEDLE_CUDA_SM100
  m.attr("__sm100_enabled__") = true;
#else
  m.attr("__sm100_enabled__") = false;
#endif
  m.def("compute_capability", []() {
    int device; CheckCuda(cudaGetDevice(&device));
    cudaDeviceProp p; CheckCuda(cudaGetDeviceProperties(&p, device));
    return std::make_pair(p.major, p.minor);
  });
  m.def("multiprocessor_count", []() {
    static int count = [] {
      int device; CheckCuda(cudaGetDevice(&device));
      int value = 0; CheckCuda(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
      return value;
    }();
    return count;
  });
  m.attr("__custom_matmul__") = true;
  m.attr("__gemm_library__") = "FlashNeedle CUDA FP32 tiled";

  // runtime controls; NEEDLE_CUDA_ALLOCATOR / NEEDLE_CUDA_UPLOAD override the caching/async defaults
  m.def("set_runtime", [](const std::string& allocator, const std::string& upload) {
    DeviceRuntime::Get().SetModes(allocator, upload);
  }, py::arg("allocator"), py::arg("upload"));
  m.def("runtime_modes", []() { return DeviceRuntime::Get().Modes(); });
  m.def("runtime_empty_cache", []() { DeviceRuntime::Get().EmptyCache(); });
  m.def("runtime_reset_counters", []() { DeviceRuntime::Get().ResetCounters(); });
  m.def("runtime_stats", []() {
    const RuntimeStats s = DeviceRuntime::Get().Stats();
    py::dict d;
    d["device_mallocs"] = s.device_mallocs; d["device_frees"] = s.device_frees;
    d["pool_hits"] = s.pool_hits; d["pool_misses"] = s.pool_misses;
    d["sync_uploads"] = s.sync_uploads; d["async_uploads"] = s.async_uploads;
    d["pinned_allocations"] = s.pinned_allocations; d["staging_waits"] = s.staging_waits;
    d["live_bytes"] = s.live_bytes; d["peak_live_bytes"] = s.peak_live_bytes;
    d["pooled_free_bytes"] = s.pooled_free_bytes; d["peak_reserved_bytes"] = s.peak_reserved_bytes;
    d["graph_captures"] = s.graph_captures; d["graph_pool_free_bytes"] = s.graph_pool_free_bytes;
    return d;
  });
  // decode-step graph replay (NEEDLE_DECODE_GRAPH=replay, default)
  m.def("runtime_capturing", []() { return DeviceRuntime::Get().Capturing(); });
  m.def("graph_copy", [](const CudaArray& src, size_t src_offset, CudaArray* dst, size_t count) {
    if (src_offset > src.size || count > src.size - src_offset || count > dst->size)
      throw std::invalid_argument("graph_copy out of bounds");
    if (count) CheckCuda(cudaMemcpyAsync(dst->ptr, src.ptr + src_offset, count * ELEM_SIZE,
                                         cudaMemcpyDeviceToDevice, NeedleStream()));
  });
  py::class_<CapturedGraph>(m, "CapturedGraph")
      .def(py::init<>())
      .def("begin", &CapturedGraph::Begin)
      .def("end", &CapturedGraph::End)
      .def("abort", &CapturedGraph::Abort)
      .def("launch", &CapturedGraph::Launch)
      .def("release", &CapturedGraph::Release)
      .def_property_readonly("captured", &CapturedGraph::Captured)
      .def_property_readonly("nodes", &CapturedGraph::Nodes)
      .def_property_readonly("pool", &CapturedGraph::Pool);
  m.def("runtime_round_bytes", [](size_t bytes) { return DeviceRuntime::RoundBytes(bytes); });

  py::class_<PackedAttention, std::shared_ptr<PackedAttention>>(m, "PackedAttention")
      .def_readonly("nbytes", &PackedAttention::nbytes)
      .def_readonly("kernel", &PackedAttention::kernel);
  BindKVCache(m);
  m.def("packed_attention_forward", PackedAttentionForward);
  m.def("packed_attention_backward", PackedAttentionBackward);
  m.def("flash_attention_forward", FlashAttentionForward);
  m.def("flash_attention_backward", FlashAttentionBackward);
