// one captured decode step + its private memory pool
class CapturedGraph {
 public:
  CapturedGraph() = default;
  CapturedGraph(const CapturedGraph&) = delete;
  CapturedGraph& operator=(const CapturedGraph&) = delete;
  ~CapturedGraph() { Release(); }

  void Begin() {
    if (exec_ || pool_) throw std::runtime_error("decode graph is already captured");
    pool_ = DeviceRuntime::Get().BeginCapture();
  }
  void End() {
    if (!pool_) throw std::runtime_error("decode graph capture was not started");
    cudaGraph_t graph = nullptr;
    try {
      graph = DeviceRuntime::Get().EndCapture();
    } catch (...) {
      Release();
      throw;
    }
    graph_ = graph;
    size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess) { cudaGetLastError(); count = 0; }
    nodes_ = count;
    cudaGraphExec_t exec = nullptr;
    const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
    if (err != cudaSuccess) {
      cudaGetLastError();
      Release();
      CheckCuda(err);
    }
    exec_ = exec;
  }
  // capture failed on the python side: end it and free everything it made
  void Abort() noexcept {
    if (pool_ && !exec_ && DeviceRuntime::Get().Capturing()) {
      try {
        cudaGraph_t graph = DeviceRuntime::Get().EndCapture();
        if (graph) cudaGraphDestroy(graph);
      } catch (...) {}
    }
    Release();
  }
  // legacy stream, so replay stays ordered with every eager launch/copy
  void Launch() {
    if (!exec_) throw std::runtime_error("decode graph is not captured");
    CheckCuda(cudaGraphLaunch(exec_, 0));
  }
  void Release() noexcept {
    if (exec_) { cudaGraphExecDestroy(exec_); exec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    if (pool_) { DeviceRuntime::Get().DestroyGraphPool(pool_); pool_ = 0; }
    nodes_ = 0;
  }
  bool Captured() const { return exec_ != nullptr; }
  size_t Nodes() const { return nodes_; }
  unsigned Pool() const { return pool_; }

 private:
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
  unsigned pool_ = 0;
  size_t nodes_ = 0;
};
