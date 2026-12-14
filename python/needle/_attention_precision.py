"""numpy reference for attention's packed fp16/bf16 q/k/v storage.

rest of needle stays fp32. packed arrays hang off the lse value, not the Op,
so repeated/lazy calls don't share state.
"""

import numpy as np


class PackedInputs:
    kernel = "simt"

    def __init__(self, arrays, precision):
        self.precision = precision
        self.arrays = []
        for x in arrays:
            x = np.asarray(x, dtype=np.float32)
            if precision == "float16":
                value = x.astype(np.float16)
            else:
                # bf16 = top 16 bits of fp32, round-to-nearest-even; NaN forces a
                # mantissa bit (0x40) so rounding can't turn it into inf
                bits = x.view(np.uint32)
                rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
                value = (rounded >> 16).astype(np.uint16)
                value = np.where(np.isnan(x), (bits >> 16) | 0x40, value).astype(
                    np.uint16
                )
            self.arrays.append(value)
        self.nbytes = sum(x.nbytes for x in self.arrays)

    def unpack(self):
        if self.precision == "float16":
            return tuple(x.astype(np.float32) for x in self.arrays)
        return tuple((x.astype(np.uint32) << 16).view(np.float32) for x in self.arrays)
