R"MSL(
// ---------------------------------------------------------------------------
// fp16/bf16 attention storage (packed_attention_*): q/k/v rounded once to compact 16-bit,
// math/outputs/grads stay fp32
// ---------------------------------------------------------------------------
struct PackParams {
  uint format, batch, heads, tokens, dim, offset;
  uint strides[4];
};

// strided [B,H,T,D] fp32 view -> compact 16-bit, plus the rounded values as compact fp32
// (what the fp32 kernels read)
kernel void pack16_view(device const float* X [[buffer(0)]],
                        device ushort* P [[buffer(1)]],
                        device float* R [[buffer(2)]],
                        constant PackParams& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
  const uint c = i % p.dim;
  uint x = i / p.dim;
  const uint t = x % p.tokens;
  x /= p.tokens;
  const uint h = x % p.heads, b = x / p.heads;
  const float v = X[p.offset + ulong(b) * p.strides[0] + ulong(h) * p.strides[1] +
                    ulong(t) * p.strides[2] + ulong(c) * p.strides[3]];
  const ushort packed = pack16(v, p.format);
  P[i] = packed;
  R[i] = unpack16(packed, p.format);
}

// pack16_view without the fp32 copy (the matrix kernel reads 16-bit directly)
kernel void pack16_view_packed(device const float* X [[buffer(0)]],
                               device ushort* P [[buffer(1)]],
                               constant PackParams& p [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
  const uint c = i % p.dim;
  uint x = i / p.dim;
  const uint t = x % p.tokens;
  x /= p.tokens;
  const uint h = x % p.heads, b = x / p.heads;
  P[i] = pack16(X[p.offset + ulong(b) * p.strides[0] + ulong(h) * p.strides[1] +
                  ulong(t) * p.strides[2] + ulong(c) * p.strides[3]], p.format);
}

kernel void unpack16_compact(device const ushort* P [[buffer(0)]],
                             device float* R [[buffer(1)]],
                             constant uint& format [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
  R[i] = unpack16(P[i], format);
}
)MSL"
