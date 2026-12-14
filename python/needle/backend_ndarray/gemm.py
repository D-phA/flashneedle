"""which gemm kernel a product runs on. mixed into needle's NDArray."""
import os
from math import prod


SKINNY_CTAS = ("2", "3", "4", "5", "6")


def skinny_ctas() -> int:
    """NEEDLE_CUDA_SKINNY_CTAS: CTAs per SM the skinny decode GEMM's split plan (2-8 rows)
    aims at, 2 (default) to 6. native side reads the var itself, this just validates it early.
    """
    value = os.environ.get("NEEDLE_CUDA_SKINNY_CTAS") or "2"
    if value not in SKINNY_CTAS:
        raise ValueError("NEEDLE_CUDA_SKINNY_CTAS must be 2 (default) to 6")
    return int(value)


class ViewGemm:
    def batched_matmul(self, other):
        """Batched GEMM over matrix views. Batch shapes must match exactly."""
        # cuda dispatch
        if self.device != other.device:
            raise ValueError("batched_matmul requires one device")
        if self.ndim < 2 or other.ndim < 2 or self.shape[:-2] != other.shape[:-2]:
            raise ValueError("batched_matmul requires equal batch dimensions")
        m, k = self.shape[-2:]
        if k != other.shape[-2]:
            raise ValueError("batched_matmul inner dimensions must match")
        n = other.shape[-1]
        mode = "custom"
        if self.device.name == "cuda":
            # wide (default): skinny2 kernels for M <= 8, 128x128 tiles above that where they
            # measured faster (128-lane SMs, sm_80), else the pipeline GEMM.
            # skinny2: pipeline GEMM above 8 rows. custom: view-aware tiled kernel.
            # stream (opt-in): streaming decode kernel at M <= 8, wide's path above.
            mode = os.environ.get("NEEDLE_CUDA_MATMUL", "wide")
            if mode not in {"custom", "legacy", "decode8", "decode16", "decode32", "register", "pipeline", "skinny", "skinny2", "wide", "wide-forced", "stream"}:
                raise ValueError("NEEDLE_CUDA_MATMUL must be wide (default), skinny2, custom, legacy, or one of the opt-in kernels decode8/decode16/decode32/register/pipeline/skinny/wide-forced/stream")
            skinny_ctas()   # validate early; native split plan reads it again
            if not getattr(self.device.mod, "__custom_matmul__", False):
                raise RuntimeError("stale CUDA backend: rebuild for custom matmul")
        out = self.make(self.shape[:-2] + (m, n), device=self.device)
        if k == 0:
            if out.size:
                out.fill(0)
            return out
        if out.size:
            if self.device.name == "cuda" and mode == "legacy":
                self.device.batched_matmul(self.compact()._handle, other.compact()._handle,
                    out._handle, prod(self.shape[:-2]), m, k, n)
                return out
            a, ad = self._gemm_operand()
            b, bd = other._gemm_operand()
            arguments = (a._handle, b._handle, out._handle,
                         prod(self.shape[:-2]), m, k, n,
                         a._offset, b._offset, *ad, *bd)
            if self.device.name == "cuda" and mode == "skinny":
                # skinny GEMM for M <= 8, pipeline otherwise
                if not hasattr(self.device, "matmul_skinny"):
                    raise RuntimeError("rebuild CUDA backend for the skinny decode GEMM")
                self.device.matmul_skinny(*arguments)
            elif self.device.name == "cuda" and mode == "skinny2":
                # skinny revision: more loads in flight, single-launch reduction
                if not hasattr(self.device, "matmul_skinny2"):
                    raise RuntimeError("rebuild CUDA backend for the skinny2 decode GEMM")
                self.device.matmul_skinny2(*arguments)
            elif self.device.name == "cuda" and mode in {"wide", "wide-forced"}:
                # skinny2 for M <= 8, 128x128 fp32 tiles above where they pay (128-lane SMs, sm_80).
                # wide-forced: tiles wherever the layout allows, any GPU.
                if not hasattr(self.device, "matmul_wide"):
                    raise RuntimeError("rebuild CUDA backend for the wide prompt GEMM")
                self.device.matmul_wide(*arguments, mode == "wide-forced")
            elif self.device.name == "cuda" and mode == "stream":
                # skinny2-style kernel at every M <= 8, B loads before A, rows reduced together;
                # wide's GEMMs above 8 rows.
                if not hasattr(self.device, "matmul_stream"):
                    raise RuntimeError("rebuild CUDA backend for the stream decode GEMM")
                self.device.matmul_stream(*arguments)
            elif self.device.name == "cuda" and mode in {"register", "pipeline"}:
                if not hasattr(self.device, "matmul_register"):
                    raise RuntimeError("rebuild CUDA backend for the register/pipeline GEMMs")
                self.device.matmul_register(*arguments, mode == "pipeline")
            elif self.device.name == "cuda" and mode.startswith("decode"):
                if not hasattr(self.device, "matmul_decode"):
                    raise RuntimeError("rebuild CUDA backend for the decode GEMMs")
                self.device.matmul_decode(*arguments, int(mode[6:]))
            else:
                self.device.matmul_view(*arguments)
        return out

    def _gemm_operand(self):
        """Describe regular row/column-major matrices with a constant batch stride."""
        rows, cols = self.shape[-2:]
        sr, sc = self.strides[-2:]
        if sc == 1 and sr >= max(cols, 1):
            transpose, leading = False, sr
        elif sr == 1 and sc >= max(rows, 1):
            transpose, leading = True, sc
        else:
            return self.compact()._gemm_operand()
        active = [(n, s) for n, s in zip(self.shape[:-2], self.strides[:-2]) if n > 1]
        batch_stride = active[-1][1] if active else 0
        expected = batch_stride
        for size, stride in reversed(active):
            if stride != expected or stride < 0:
                return self.compact()._gemm_operand()
            expected *= size
        return self, (transpose, leading, batch_stride)
