R"MSL(
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// param structs (mirrored in ndarray_backend_metal.mm)
// ---------------------------------------------------------------------------
#define MAX_DIMS 8

// strided view: logical row-major element i is at offset + sum_d index_d(i) * strides[d]
// (strides can be negative for flip)
struct Layout {
  uint ndim;
  uint offset;
  int shape[MAX_DIMS];
  int strides[MAX_DIMS];
};

// C[z] = op(A[z]) * op(B[z]); A(i,p) = a[ao + z*ast + (at ? p*al + i : i*al + p)], same for B
struct GemmParams {
  uint batch, m, k, n;
  uint ao, bo;
  uint at, bt;
  uint al, bl;
  uint ast, bst;
};

struct ReduceParams {
  Layout view;         // reduced axis is the last axis of the view
  uint rows, count;    // rows = #outputs, count = reduced axis length
  uint maximum;        // 1 = NaN-propagating max, 0 = sum
  uint block_per_row;  // 1 = one threadgroup per row, 0 = one simdgroup per row
};

struct BinaryParams {
  Layout a, b;  // both views share a.shape
  uint code;    // 0 add, 1 mul, 2 div, 3 maximum, 4 eq, 5 ge (ndarray.py codes)
};

struct AttnParams {
  uint batch, hq, hkv, tq, tk, d;
  uint causal;
  float scale;
  uint qo, ko, vo, go;   // go: offset of the output-gradient view (backward only)
  uint qs[4], ks[4], vs[4], gs[4];
};

// fp16 (format 1) / bf16 (format 2), round-to-nearest-even. integer ports of Pack16/Unpack16
// from attention_precision.h so rounding matches cpu/cuda bit for bit
static inline ushort pack16(float value, uint format) {
  const uint bits = as_type<uint>(value);
  if (format == 2) {
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 0x40u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  }
  const uint sign = (bits >> 16) & 0x8000u;
  const uint exponent = (bits >> 23) & 255u, fraction = bits & 0x7fffffu;
  if (exponent == 255u) return ushort(sign | 0x7c00u | (fraction ? 0x200u : 0u));
  const int e = int(exponent) - 127;
  if (e > 15) return ushort(sign | 0x7c00u);
  if (e < -25) return ushort(sign);
  const uint significand = fraction | 0x800000u;
  const int shift = e < -14 ? -e - 1 : 13;
  const uint rounded = (significand + ((1u << (shift - 1)) - 1u) + ((significand >> shift) & 1u)) >> shift;
  return ushort(sign | (e < -14 ? rounded : (uint(e + 14) << 10) + rounded));
}

static inline float unpack16(ushort h, uint format) {
  const uint bits = uint(h);
  if (format == 2) return as_type<float>(bits << 16);
  const uint sign = (bits & 0x8000u) << 16;
  const int exponent = int((bits >> 10) & 31u);
  uint fraction = bits & 1023u;
  if (exponent == 31) return as_type<float>(sign | 0x7f800000u | (fraction << 13));
  if (exponent) return as_type<float>(sign | (uint(exponent + 112) << 23) | (fraction << 13));
  if (!fraction) return as_type<float>(sign);
  int e = -14;
  while (!(fraction & 1024u)) { fraction <<= 1; --e; }
  return as_type<float>(sign | (uint(e + 127) << 23) | ((fraction & 1023u) << 13));
}

static inline float round16(float value, uint format) {
  return format ? unpack16(pack16(value, format), format) : value;
}

static inline float reduce_combine(float a, float b, bool maximum) {
  if (!maximum) return a + b;
  return (isnan(a) || isnan(b)) ? NAN : max(a, b);
}

// butterfly reduce over 32 lanes, every lane gets the result
static inline float simd_reduce(float v, bool maximum) {
  for (ushort delta = 16; delta > 0; delta >>= 1)
    v = reduce_combine(v, simd_shuffle_xor(v, delta), maximum);
  return v;
}

constant constexpr uint REDUCE_THREADS = 256;
)MSL"
