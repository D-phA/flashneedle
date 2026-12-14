// fused inference layernorm (no grad), same signature/checks as cuda
void LayerNormInference(const MetalArray& x, const MetalArray& weight, const MetalArray& bias, MetalArray* out,
                        std::vector<int32_t> shape, std::vector<int32_t> strides, size_t offset, size_t wo,
                        size_t bo, size_t ws, size_t bs, float eps) {
  if (shape.empty() || shape.size() > MAX_DIMS || shape.size() != strides.size() || shape.back() < 1 ||
      shape.back() > 8192 || !std::isfinite(eps) || eps <= 0)
    throw std::invalid_argument("fused LayerNorm requires D=1..8192 and positive finite epsilon");
  size_t elements = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] <= 0 || strides[i] < 0) throw std::invalid_argument("invalid LayerNorm shape/stride");
    elements *= size_t(shape[i]);
  }
  if (out->size != elements) throw std::invalid_argument("LayerNorm output size mismatch");
  if (offset >= x.size) throw std::invalid_argument("invalid LayerNorm view");
  size_t remaining = x.size - offset - 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    const size_t extent = size_t(shape[i] - 1) * size_t(strides[i]);
    if (extent > remaining) throw std::invalid_argument("LayerNorm view exceeds allocation");
    remaining -= extent;
  }
  const size_t dim = size_t(shape.back()), rows = elements / dim;
  if (wo >= weight.size || bo >= bias.size || (dim - 1) * ws > weight.size - wo - 1 || (dim - 1) * bs > bias.size - bo - 1)
    throw std::invalid_argument("LayerNorm affine view exceeds allocation");
  if (out->buffer == x.buffer || out->buffer == weight.buffer || out->buffer == bias.buffer)
    throw std::invalid_argument("LayerNorm output must not alias inputs");
  LayerNormParams lp{MakeLayout(shape, strides, offset), CheckedU32(rows, "rows"), uint32_t(dim),
                     CheckedU32(wo, "offset"), CheckedU32(bo, "offset"), CheckedU32(ws, "stride"),
                     CheckedU32(bs, "stride"), eps};
  Launch("layer_norm_inference").Buffer(x).Buffer(weight).Buffer(bias).Buffer(*out).Bytes(lp)
      .Groups(MTLSizeMake((rows + 3) / 4, 1, 1), 128);
}
