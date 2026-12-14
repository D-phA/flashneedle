"""Persistent KV cache for inference, contiguous or paged layout.

Mutations run eagerly and need no_grad(). No eviction, prefix sharing,
persistence, or thread safety.
"""

import math
import numbers
import os
import numpy as np

from .autograd import Tensor, is_grad_enabled
from .backend_selection import BACKEND
from .backend_ndarray import NDArray, cpu


def _integer(value, name, minimum=0):
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class KVCache:
    """One layer's K/V buffers, fixed batch slots.

    append(): fp32 K/V [B,Hkv,Tnew,D]; each slot grows by append_lengths.
    attend(): fp32 Q [B,Hq,Tq,D] -> fp32 O, same padded shape.
    query_lengths = valid query rows (padded rows -> 0); causal queries are the
    last query_lengths tokens of each slot's prefix.
    fp16/bf16: K/V rounded once on append, Q re-packed every attend.
    int8: per token/head group int8 + fp32 scale, quantized straight from fp32;
    precision then only rounds Q. dequant happens in the attention loads.
    """

    def __init__(
        self,
        batch_size,
        num_kv_heads,
        head_dim,
        max_seq_len,
        *,
        device=None,
        precision="float32",
        layout="contiguous",
        page_size=16,
        num_pages=None,
        quantization=None,
        group_size=64,
    ):
        if BACKEND != "nd":
            raise NotImplementedError("KVCache requires NEEDLE_BACKEND=nd")
        self.device = cpu() if device is None else device
        if self.device.name not in {"cpu", "cuda", "metal"} or not self.device.enabled():
            raise ValueError("KVCache requires an enabled native cpu, cuda or metal backend")
        if precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError("unknown cache precision")
        if layout not in {"contiguous", "paged"}:
            raise ValueError("cache layout must be contiguous or paged")
        if quantization not in {None, "int8"}:
            raise ValueError("quantization must be None or 'int8'")
        self.group_size = _integer(group_size, "group_size", 1)
        if self.group_size > 2**31-1-256:
            raise ValueError("group_size exceeds native range")
        self.quantization = quantization
        self.batch_size = _integer(batch_size, "batch_size", 1)
        self.num_kv_heads = _integer(num_kv_heads, "num_kv_heads", 1)
        self.head_dim = _integer(head_dim, "head_dim", 1)
        self.max_seq_len = _integer(max_seq_len, "max_seq_len", 1)
        self.page_size = _integer(page_size, "page_size", 1)
        pages = 0 if num_pages is None else _integer(num_pages, "num_pages", 1)
        if layout == "contiguous" and num_pages is not None:
            raise ValueError("num_pages only applies to paged caches")
        self.precision, self.layout = precision, layout
        # reuse: keep attention scratch across calls (no realloc)
        self.workspace_mode = os.environ.get("NEEDLE_CACHE_WORKSPACE", "reuse")
        if self.workspace_mode not in {"per_call", "reuse"}:
            raise ValueError("NEEDLE_CACHE_WORKSPACE must be per_call or reuse")
        self._split_workspace = None
        self._split_workspace_key = None
        self._native = self.device.NativeKVCache(
            self.batch_size,
            self.num_kv_heads,
            self.head_dim,
            self.max_seq_len,
            self.page_size,
            pages,
            precision,
            layout == "paged",
            "none" if quantization is None else quantization,
            self.group_size,
        )
        self.closed = False
        if self.workspace_mode == "reuse":
            if not hasattr(self._native, "set_workspace_reuse"):
                raise RuntimeError("rebuild backend for reusable cache workspace")
            self._native.set_workspace_reuse(True)
        self.last_num_splits = 1
        self.last_workspace_bytes = 0

    def _open(self):
        if self.closed:
            raise RuntimeError("KV cache is closed")

    def _inference(self):
        self._open()
        if is_grad_enabled():
            raise RuntimeError(
                "KV cache operations require needle.no_grad(); cached attention has no backward"
            )

    def _array(self, tensor, heads=None):
        if not isinstance(tensor, Tensor) or tensor.device != self.device:
            raise ValueError("cache inputs must be Needle tensors on the cache device")
        array = tensor.realize_cached_data()
        if (
            len(array.shape) != 4
            or array.shape[0] != self.batch_size
            or array.shape[3] != self.head_dim
        ):
            raise ValueError("cache input must have shape [B,H,T,D] matching the cache")
        if (
            array.shape[1] < 1
            or array.shape[2] < 1
            or (heads is not None and array.shape[1] != heads)
        ):
            raise ValueError("invalid cache input head/token dimensions")
        if str(array.dtype) != "float32" or any(s < 0 for s in array.strides):
            raise ValueError("cache inputs require FP32 and nonnegative strides")
        return array

    def _lengths(self, values, default):
        result = [default] * self.batch_size if values is None else list(values)
        if len(result) != self.batch_size:
            raise ValueError("one length per cache slot required")
        return [_integer(x, "length") for x in result]

    @property
    def lengths(self):
        self._open()
        return tuple(self._native.lengths)

    @property
    def page_table(self):
        self._open()
        if self.layout != "paged":
            return None
        width = (self.max_seq_len + self.page_size - 1) // self.page_size
        return np.asarray(self._native.page_table, dtype=np.int32).reshape(
            self.batch_size, width
        )

    @property
    def free_page_count(self):
        self._open()
        return len(self._native.free_pages) if self.layout == "paged" else None

    @property
    def storage_bytes(self):
        return 0 if self.closed else self._native.storage_bytes

    @property
    def metadata_bytes(self):
        return 0 if self.closed else self._native.metadata_bytes

    @property
    def reserved_workspace_bytes(self):
        """retained scratch bytes (not KV storage, not per-call outputs)"""
        if self.closed:
            return 0
        partial_bytes = (0 if self._split_workspace is None else
                         4 * sum(x.size for x in self._split_workspace))
        return partial_bytes + getattr(self._native, "query_workspace_bytes", 0)

    def validate_append(self, lengths):
        self._open()
        self._native.validate_append(self._lengths(lengths, 0))

    def validate_kernel(self, kernel):
        self._open()
        self._native.validate_kernel(kernel)

    def append(self, k, v, *, append_lengths=None):
        self._inference()
        k, v = self._array(k, self.num_kv_heads), self._array(v, self.num_kv_heads)
        if k.shape != v.shape:
            raise ValueError("K and V shapes must match")
        amounts = self._lengths(append_lengths, k.shape[2])
        self._native.append(
            k._handle,
            v._handle,
            k.shape[2],
            k.strides,
            v.strides,
            k._offset,
            v._offset,
            amounts,
        )
        return self

    def attend(
        self,
        q,
        *,
        query_lengths=None,
        causal=True,
        scale=None,
        kernel="simt",
        num_splits=1,
        return_lse=False,
    ):
        self._inference()
        q = self._array(q)
        if q.shape[1] % self.num_kv_heads:
            raise ValueError("query heads must be divisible by KV heads")
        queries = self._lengths(query_lengths, q.shape[2])
        splits = _integer(num_splits, "num_splits")
        if splits == 0:
            # simple heuristic (not autotuned): ~1 split per 256 keys, decode only
            splits = (
                min(32, max(1, (max(self.lengths) + 255) // 256))
                if q.shape[2] <= 4
                else 1
            )
        if splits > 128:
            raise ValueError("num_splits must be <= 128 (0 selects heuristic)")
        # kernel switches, read per call
        # decode: rows2 = row-group kernel w/ batched row loads (bit-identical to rows),
        #   rows, single (also covers head dims rows can't), baseline = plain simt
        # prefill (Tq > 1): tiled, or baseline simt; 1-query calls always use decode kernels
        # splits: occupancy = opt-in sm-based split count (see occupancy_splits)
        decode_mode = os.environ.get("NEEDLE_CACHE_DECODE", "rows2")
        prefill_mode = os.environ.get("NEEDLE_CACHE_PREFILL", "tiled")
        if prefill_mode not in {"baseline", "tiled"}:
            raise ValueError("NEEDLE_CACHE_PREFILL must be tiled (default) or baseline")
        if decode_mode not in {"baseline", "single", "rows", "rows2"}:
            raise ValueError("NEEDLE_CACHE_DECODE must be rows2 (default), rows, single or baseline")
        split_policy = os.environ.get("NEEDLE_CACHE_SPLITS", "requested")
        if split_policy not in {"requested", "occupancy"}:
            raise ValueError("NEEDLE_CACHE_SPLITS must be requested or occupancy")
        if prefill_mode == "tiled" and kernel == "simt" and q.shape[2] > 1:
            kernel = "simt-prefill"
        elif decode_mode != "baseline" and kernel == "simt":
            kernel = {"single": "simt-decode", "rows": "simt-decode-rows",
                      "rows2": "simt-decode-rows2"}[decode_mode]
        if split_policy == "occupancy" and q.shape[2] == 1:
            splits = occupancy_splits(
                q.shape[0] * q.shape[1], max(self.lengths),
                getattr(self.device, "mod", None))
        scale = 1 / math.sqrt(self.head_dim) if scale is None else float(scale)
        if not math.isfinite(scale) or abs(scale) > np.finfo(np.float32).max:
            raise ValueError("scale must be finite and representable in FP32")
        self.validate_kernel(kernel)
        out = NDArray.make(q.shape, device=self.device)
        lse = NDArray.make(q.shape[:-1], device=self.device)
        if splits == 1:
            partial, stats = out, lse
        elif self.workspace_mode == "reuse" and not getattr(self._native, "capturing", False):
            # skipped while capturing: the graph uses its own pool, and a later shape
            # would swap this shared buffer out from under it
            key = (splits, q.shape)
            if self._split_workspace_key != key:
                # one cached shape bounds memory; O/LSE always fresh so old outputs stay valid
                self._split_workspace = (
                    NDArray.make((splits,) + q.shape, device=self.device),
                    NDArray.make((splits,) + q.shape[:-1], device=self.device))
                self._split_workspace_key = key
            partial, stats = self._split_workspace
        else:
            partial = NDArray.make((splits,) + q.shape, device=self.device)
            stats = NDArray.make((splits,) + q.shape[:-1], device=self.device)
        self._native.attend(
            q._handle,
            out._handle,
            lse._handle,
            partial._handle,
            stats._handle,
            q.shape[1],
            q.shape[2],
            q.strides,
            q._offset,
            queries,
            bool(causal),
            scale,
            kernel,
            splits,
        )
        self.last_num_splits = splits
        self.last_attention_path = getattr(self._native, "last_attention_path", kernel)
        self.last_workspace_bytes = (
            0 if splits == 1 else 4 * (partial.size + stats.size)
        )
        output = Tensor.make_const(out, requires_grad=False)
        return (
            (output, Tensor.make_const(lse, requires_grad=False))
            if return_lse
            else output
        )

    def reset(self, slots=None):
        self._inference()
        slots = range(self.batch_size) if slots is None else slots
        self._native.reset([_integer(b, "slot") for b in slots])

    def close(self):
        if not self.closed:
            self._native.close()
            self._split_workspace = None
            self._split_workspace_key = None
            self.closed = True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *exc):
        self.close()


def occupancy_splits(query_rows, max_keys, module=None, *, waves=2, min_keys=256):
    """Split count for 1-query decode (opt-in, NEEDLE_CACHE_SPLITS=occupancy).

    enough (row, split) CTAs for ``waves`` x SM count, but >= ``min_keys`` keys
    per split, clamped to 1..128. no cuda module -> assume 148 SMs (B200) so cpu
    tests hit the same math.
    """
    sms = 148
    if module is not None and hasattr(module, "multiprocessor_count"):
        sms = int(module.multiprocessor_count())
    rows = max(1, int(query_rows))
    wanted = -(-waves * sms // rows)
    by_length = max(1, -(-int(max_keys) // min_keys))
    return max(1, min(128, wanted, by_length))


class TransformerCache:
    """One KVCache per Transformer layer; owned by a single model instance."""

    def __init__(self, model, caches):
        self.model = model
        self.layers = tuple(caches)
        self.broken = False
        # config key -> captured decode step, or decode_graph.FAILED (runs eagerly)
        self.decode_graphs = {}
        self.decode_graph_error = None
        self.last_decode_path = None

    @property
    def lengths(self):
        if self.broken:
            raise RuntimeError(
                "cached forward failed; reset the entire Transformer cache"
            )
        lengths = self.layers[0].lengths
        if any(layer.lengths != lengths for layer in self.layers[1:]):
            raise RuntimeError(
                "Transformer cache layer lengths disagree; reset the cache"
            )
        return lengths

    @property
    def storage_bytes(self):
        return sum(layer.storage_bytes for layer in self.layers)

    def reset(self, slots=None):
        if self.broken and slots is not None:
            raise RuntimeError("failed Transformer cache requires a full reset")
        slots = None if slots is None else list(slots)
        for layer in self.layers:
            layer.reset(slots)
        self.broken = False

    def drop_decode_graphs(self):
        """free captured decode graphs; next replayed step re-captures"""
        graphs, self.decode_graphs = self.decode_graphs, {}
        for graph in graphs.values():
            if hasattr(graph, "release"):   # not a failed-capture marker
                graph.release()

    def close(self):
        self.drop_decode_graphs()
        for layer in self.layers:
            layer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
