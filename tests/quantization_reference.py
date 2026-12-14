"""NumPy oracle for the token-local INT8 KV format (test helper, not a backend)."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Int8Groups:
    codes: np.ndarray
    scales: np.ndarray
    group_size: int

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scales.nbytes

    def reconstruct(self):
        result = np.empty(self.codes.shape, dtype=np.float32)
        for group, start in enumerate(range(0, result.shape[-1], self.group_size)):
            stop = min(start + self.group_size, result.shape[-1])
            with np.errstate(over="ignore"):
                result[..., start:stop] = (self.codes[..., start:stop].astype(np.float32)
                                          * self.scales[..., group, None])
        if not np.isfinite(result).all():
            raise ValueError("INT8 reconstruction must remain finite in FP32")
        return result


def quantize_int8(values, group_size=64):
    """Independent last-axis groups; no group crosses a token or page boundary.

    Codes are [-127,127], scale is FP32 absmax/127, zero groups use scale 1.
    Nonzero scales are floored at the smallest positive normal FP32 value.
    Divide in FP32 and round to nearest, ties to even; store tails without padding.
    """
    if isinstance(group_size, (bool, np.bool_)) or not isinstance(group_size, (int, np.integer)) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] < 1 or not np.isfinite(values).all():
        raise ValueError("quantization requires finite FP32 values and a nonempty last axis")
    codes = np.empty(values.shape, dtype=np.int8)
    groups = (values.shape[-1] + group_size - 1) // group_size
    scales = np.empty(values.shape[:-1] + (groups,), dtype=np.float32)
    for group, start in enumerate(range(0, values.shape[-1], group_size)):
        stop = min(start + group_size, values.shape[-1])
        x = values[..., start:stop]
        maximum = np.max(np.abs(x), axis=-1)
        scale = np.where(maximum == 0, 1.0,
                         np.maximum(maximum.astype(np.float64) / 127,
                                    np.finfo(np.float32).tiny)).astype(np.float32)
        scales[..., group] = scale
        codes[..., start:stop] = np.clip(np.rint(x / scale[..., None]), -127, 127).astype(np.int8)
    result = Int8Groups(codes, scales, int(group_size))
    result.reconstruct()  # Reject ranges whose rounded reconstruction overflows.
    return result
