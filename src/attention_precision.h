// original format conversions + packed attention view helpers.
// ieee binary16 / bfloat16, round-to-nearest ties-to-even, no saturation
#pragma once
#include <cstring>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define AP_HD __host__ __device__
#else
#define AP_HD
#endif

namespace needle { namespace attention {

AP_HD inline uint32_t FloatBits(float value) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(value);
#else
  uint32_t bits; std::memcpy(&bits, &value, sizeof(bits)); return bits;
#endif
}
AP_HD inline float BitsFloat(uint32_t bits) {
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float value; std::memcpy(&value, &bits, sizeof(value)); return value;
#endif
}

// format: 1 = fp16, 2 = bf16, 0 = the existing fp32 path
AP_HD inline uint16_t Pack16(float value, int format) {
#ifdef __CUDA_ARCH__
  if (format == 1) return __half_as_ushort(__float2half_rn(value));
  return __bfloat16_as_ushort(__float2bfloat16_rn(value));
#else
  uint32_t bits = FloatBits(value);
  if (format == 2) {
    if ((bits & 0x7fffffff) > 0x7f800000) return (bits >> 16) | 0x40;
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
  }
  const uint16_t sign = (bits >> 16) & 0x8000;
  const uint32_t exponent = (bits >> 23) & 255, fraction = bits & 0x7fffff;
  if (exponent == 255) return sign | 0x7c00 | (fraction ? 0x200 : 0);
  const int e = int(exponent) - 127;
  if (e > 15) return sign | 0x7c00;
  if (e < -25) return sign;
  const uint32_t significand = fraction | 0x800000;
  const int shift = e < -14 ? -e - 1 : 13;
  const uint32_t rounded = (significand + ((1u << (shift-1))-1) + ((significand >> shift)&1)) >> shift;
  return sign | (e < -14 ? rounded : ((e+14) << 10) + rounded);
#endif
}

AP_HD inline float Unpack16(uint16_t bits, int format) {
#ifdef __CUDA_ARCH__
  if (format == 1) return __half2float(__ushort_as_half(bits));
  return __bfloat162float(__ushort_as_bfloat16(bits));
#else
  if (format == 2) return BitsFloat(uint32_t(bits) << 16);
  const uint32_t sign = uint32_t(bits & 0x8000) << 16;
  const int exponent = (bits >> 10) & 31;
  uint32_t fraction = bits & 1023;
  if (exponent == 31) return BitsFloat(sign | 0x7f800000 | (fraction << 13));
  if (exponent) return BitsFloat(sign | ((exponent+112) << 23) | (fraction << 13));
  if (!fraction) return BitsFloat(sign);
  int e = -14;
  while (!(fraction & 1024)) { fraction <<= 1; --e; }
  return BitsFloat(sign | ((e+127) << 23) | ((fraction & 1023) << 13));
#endif
}

inline int PrecisionFormat(const std::string& precision) {
  if (precision == "float16") return 1;
  if (precision == "bfloat16") return 2;
  throw std::invalid_argument("packed attention precision must be float16 or bfloat16");
}
}}  // namespace needle::attention
#undef AP_HD
