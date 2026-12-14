"""Replay a Transformer decode step from a captured CUDA graph.

NEEDLE_DECODE_GRAPH=replay: `Transformer.forward_cached` captures one decode step
(1 new token per row) per config, then replays it instead of dispatching each op
from python. `off` = eager. failed capture changes nothing; warns once, that config
stays eager.

one replayed step:
1. host validates + advances each layer's lengths/page table like an eager append
   (`advance_host`); newly assigned pages uploaded first
2. new token copied into the graph's fixed input buffer
3. graph runs: first node writes positions (old lengths) and bumps device lengths,
   then the same kernels as eager in the same order -> bit-identical output
4. output copied into a fresh tensor so earlier outputs stay valid

graph only touches its private pool or things held here (weights, KV storage,
fixed buffers). runs eager instead for: non-cuda, >1 token or uneven appends,
num_splits=0, occupancy splits, int8, non-`KVCache` layer caches (subclass may do
host work mid-step), direct allocator. `TransformerCache.last_decode_path` says which ran.
"""
import os
import warnings

import numpy as np

from .autograd import Tensor
from .backend_ndarray import NDArray
from .kv_cache import KVCache

MODES = ("off", "replay")
# switches read during the step; graph only valid for the values it captured, so they're in the key
KEY_ENVIRONMENT = ("NEEDLE_CUDA_MATMUL", "NEEDLE_LAYER_NORM", "NEEDLE_LAYER_NORM_KERNEL",
                   "NEEDLE_CACHE_DECODE", "NEEDLE_CACHE_SPLITS", "NEEDLE_CACHE_WORKSPACE",
                   "NEEDLE_CUDA_STRIDED", "NEEDLE_LINEAR_EPILOGUE", "NEEDLE_CUDA_QKV",
                   "NEEDLE_CUDA_SKINNY_CTAS")
MAX_LAYERS = 64


FAILED = object()   # capture failed for this config -> run eager


def mode():
    value = os.environ.get("NEEDLE_DECODE_GRAPH", "replay")
    if value not in MODES:
        raise ValueError("NEEDLE_DECODE_GRAPH must be off or replay")
    return value


def _parameter_slots(model):
    """(owner dict, attr, Parameter, array) per Parameter attribute"""
    from .nn.nn_basic import Parameter
    slots = []
    for module in [model] + model._children():
        for name, value in vars(module).items():
            if isinstance(value, Parameter):
                slots.append((module.__dict__, name, value, value.cached_data))
    return slots


def eligible(model, cache, x, lengths, splits):
    """can this step replay? else forward_cached runs it eager"""
    device = x.device
    if getattr(device, "name", None) != "cuda" or cache.broken:
        return False
    if not hasattr(device.mod, "CapturedGraph"):
        raise RuntimeError("NEEDLE_DECODE_GRAPH=replay: rebuild the CUDA backend for decode graphs")
    b, t, _ = x.shape
    if t != 1 or any(n != 1 for n in lengths) or splits < 1:
        return False
    if os.environ.get("NEEDLE_CACHE_SPLITS", "requested") != "requested":
        return False
    if len(cache.layers) > MAX_LAYERS:
        return False
    # exact KVCache only: wrappers/subclasses may do host work mid-step
    if any(type(layer) is not KVCache or layer.quantization for layer in cache.layers):
        return False
    return device.mod.runtime_modes()[0] != "direct"


def graph_key(x, kernels, splits):
    return (tuple(x.shape), tuple(kernels), int(splits),
            tuple(os.environ.get(name) for name in KEY_ENVIRONMENT),
            x.device.mod.runtime_modes()[0])


def capture_or_fail(model, cache, shape, kernels, splits):
    """captured graph, or FAILED if capture raised (cache untouched, eager can run)"""
    try:
        return DecodeGraph(model, cache, shape, kernels, splits)
    except Exception as error:   # not BaseException: ctrl-c still propagates
        cache.decode_graph_error = f"{type(error).__name__}: {error}"
        warnings.warn(f"decode-step graph capture failed; running eagerly ({cache.decode_graph_error})",
                      RuntimeWarning, stacklevel=3)
        return FAILED


class DecodeGraph:
    """one captured decode step for (model, cache, config)"""

    def __init__(self, model, cache, shape, kernels, splits):
        self.model, self.cache = model, cache
        self.device = device = model.position_embedding.weight.device
        self.mod = device.mod
        b, t, f = shape
        self.shape = shape
        self.natives = [layer._native for layer in cache.layers]
        self.slots = _parameter_slots(model)
        self.arrays = [p.realize_cached_data() for p in model.parameters()]  # keeps weights alive
        # fixed buffers, allocated pre-capture so they live in the shared pool
        self.input = NDArray.make(shape, device=device)
        self.positions = NDArray.make((b, t), device=device)
        self.valid = Tensor(np.ones((b, t, 1), dtype=np.float32), device=device, requires_grad=False)
        self.output = None
        self.graph = self.mod.CapturedGraph()
        self.capture_count = 0
        self._capture(kernels, splits)

    def _capture(self, kernels, splits):
        b = self.shape[0]
        for native in self.natives:
            native.prepare_graph()          # eager: dqueries holds one query per row
        broken = self.cache.broken
        for native in self.natives:
            native.set_capture(True)
        try:
            self.graph.begin()
            try:
                self.mod.decode_advance(self.natives, self.positions._handle)
                x = Tensor.make_const(self.input, requires_grad=False)
                ids = Tensor.make_const(self.positions, requires_grad=False)
                out = self.model._forward_cached_body(
                    x, self.cache, [1] * b, ids, self.valid, kernels, splits)
                # compact (offset 0, row-major) so one flat copy reads it per replay
                self.output = out.realize_cached_data().compact()
                del out, x, ids
                self.graph.end()
            except BaseException:
                self.graph.abort()
                self.output = None
                raise
        finally:
            for native in self.natives:
                native.set_capture(False)
            # capture runs nothing, so cache state is unchanged
            self.cache.broken = broken
        self.capture_count += 1

    @property
    def nodes(self):
        return self.graph.nodes

    def current(self):
        """False if a weight got replaced since capture (graph would read the stale one)"""
        return all(owner.get(name) is param and param.cached_data is array
                   for owner, name, param, array in self.slots)

    def run(self, x):
        """replay one step for x [B, 1, C]; returns a fresh output tensor"""
        if not self.graph.captured:
            raise RuntimeError("decode graph was released")
        if tuple(x.shape) != self.shape:
            raise ValueError("decode graph input shape changed")
        # forward_cached already validated every layer, can't fail here
        amounts = [1] * self.shape[0]
        for native in self.natives:
            native.advance_host(amounts)
        source = x.realize_cached_data().compact()
        self.mod.graph_copy(source._handle, 0, self.input._handle, self.input.size)
        self.graph.launch()
        out = NDArray.make(self.output.shape, device=self.device)
        self.mod.graph_copy(self.output._handle, 0, out._handle, self.output.size)
        return Tensor.make_const(out, requires_grad=False)

    def release(self):
        self.graph.release()
        self.output = None
