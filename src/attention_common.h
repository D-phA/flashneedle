// original flashneedle code: attention params + views shared by the backends
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include "attention_precision.h"
#include <vector>

#ifdef __CUDACC__
#define ATTENTION_HD __host__ __device__
#else
#define ATTENTION_HD
#endif

namespace needle { namespace attention {

struct Params {
  int batch, hq, hkv, tq, tk, d;
  bool causal;
  float scale;
  int splits = 1;
};

inline Params MakeParams(const std::vector<int64_t>& dims, bool causal, float scale) {
  if (dims.size() != 6 || !std::isfinite(scale))
    throw std::invalid_argument("invalid attention dimensions or scale");
  size_t count = 1;
  for (auto n : dims) {
    if (n <= 0 || n > std::numeric_limits<int>::max() ||
        count > std::numeric_limits<size_t>::max() / size_t(n))
      throw std::invalid_argument("attention dimensions exceed supported range");
    count *= size_t(n);
  }
  Params p{int(dims[0]), int(dims[1]), int(dims[2]), int(dims[3]),
           int(dims[4]), int(dims[5]), causal, scale};
  if (p.hq % p.hkv || (causal && p.tq > p.tk))
    throw std::invalid_argument("invalid attention head grouping or causal lengths");
  return p;
}

struct View {
  const float* data;
  size_t offset, s0, s1, s2, s3;
  const uint16_t* packed = nullptr;
  int format = 0;
  ATTENTION_HD int kv_length(int, int fallback) const { return fallback; }
  ATTENTION_HD int query_length(int, int fallback) const { return fallback; }
  ATTENTION_HD size_t index(int b, int h, int t, int d) const {
    return offset + size_t(b)*s0 + size_t(h)*s1 + size_t(t)*s2 + size_t(d)*s3;
  }
  ATTENTION_HD float get(int b, int h, int t, int d) const {
    const size_t i = index(b,h,t,d);
    return format ? Unpack16(packed[i], format) : data[i];
  }
  template <int FORMAT>
  ATTENTION_HD float get_typed(int b, int h, int t, int d) const {
    const size_t i = index(b,h,t,d);
    if constexpr (FORMAT == 0) return data[i];
    else return Unpack16(packed[i], FORMAT);
  }
};

// persistent inference view: page lookup fused into tile loads (never gather the
// whole cache into a temp). metadata lives on the device
struct CacheView {
  const float* data = nullptr;
  const uint16_t* packed = nullptr;
  // int8 cache extension.
  // query precision is independent of storage; scale each operand during load
  const int8_t* codes = nullptr;
  const float* scales = nullptr;
  int group_size = 64, groups = 0;
  int format = 0, heads = 0, dim = 0, tokens = 0, page_size = 0, max_pages = 0;
  const int* table = nullptr;
  const int* lengths = nullptr;
  const int* query_lengths = nullptr;
  ATTENTION_HD int kv_length(int b, int) const { return lengths[b]; }
  ATTENTION_HD int query_length(int b, int) const { return query_lengths[b]; }
  ATTENTION_HD size_t index(int b, int h, int t, int d) const {
    if (table) {
      const size_t page = table[size_t(b)*max_pages+t/page_size];
      return ((page*heads+h)*page_size+t%page_size)*size_t(dim)+d;
    }
    return ((size_t(b)*heads+h)*tokens+t)*size_t(dim)+d;
  }
  ATTENTION_HD float get(int b, int h, int t, int d) const {
    const size_t i = index(b,h,t,d);
    if (codes) return float(codes[i])*scales[(i/size_t(dim))*groups+d/group_size];
    return format ? Unpack16(packed[i],format) : data[i];
  }
  template<int FORMAT>
  ATTENTION_HD float get_typed(int b, int h, int t, int d) const {
    const size_t i = index(b,h,t,d);
    if (codes) return float(codes[i])*scales[(i/size_t(dim))*groups+d/group_size];
    if constexpr (FORMAT == 0) return data[i];
    else return Unpack16(packed[i],FORMAT);
  }
};

template <typename Array>
View MakeView(const Array& x, std::array<int, 4> shape,
              const std::vector<int64_t>& strides, size_t offset) {
  if (strides.size() != 4 || offset >= x.size)
    throw std::invalid_argument("attention view offset/strides outside allocation");
  size_t last = offset;
  for (int i = 0; i < 4; ++i) {
    if (strides[i] < 0) throw std::invalid_argument("negative attention strides are unsupported");
    size_t step = size_t(strides[i]);
    if (step && size_t(shape[i] - 1) > (x.size - 1 - last) / step)
      throw std::invalid_argument("attention view exceeds allocation");
    last += size_t(shape[i] - 1) * step;
  }
  return {x.ptr, offset, size_t(strides[0]), size_t(strides[1]),
          size_t(strides[2]), size_t(strides[3])};
}

inline View PackedView(const uint16_t* data, std::array<int, 4> shape, int format) {
  return {nullptr, 0, size_t(shape[1])*shape[2]*shape[3], size_t(shape[2])*shape[3],
          size_t(shape[3]), 1, data, format};
}

inline std::array<int, 4> QShape(const Params& p) { return {p.batch, p.hq, p.tq, p.d}; }
inline std::array<int, 4> KVShape(const Params& p) { return {p.batch, p.hkv, p.tk, p.d}; }
ATTENTION_HD inline size_t QRows(const Params& p) { return size_t(p.batch) * p.hq * p.tq; }
ATTENTION_HD inline size_t KVRows(const Params& p) { return size_t(p.batch) * p.hkv * p.tk; }

template <typename Array>
void CheckSize(const Array& x, size_t expected) {
  if (x.size != expected) throw std::invalid_argument("attention output/workspace size mismatch");
}

}}  // namespace needle::attention
#undef ATTENTION_HD
