"""tiled fp32 numpy flash attention (bounded tiles); never a cuda host fallback.

algorithm reference only, not the dense oracle the tests check against.
"""
import numpy as np


def forward(q, k, v, causal, scale, query_tile=16, key_tile=32):
    b, hq, tq, d = q.shape
    hkv, tk = k.shape[1:3]
    group = hq // hkv
    out = np.empty_like(q)
    lse = np.empty(q.shape[:-1], dtype=np.float32)
    for batch in range(b):
        for head in range(hq):
            kh, vh = k[batch, head // group], v[batch, head // group]
            for start in range(0, tq, query_tile):
                end = min(start + query_tile, tq)
                qt = q[batch, head, start:end]
                maximum = np.full((end - start, 1), -np.inf, dtype=np.float32)
                normalizer = np.zeros_like(maximum)
                acc = np.zeros_like(qt)
                limit = tk - tq + end if causal else tk
                for ks in range(0, limit, key_tile):
                    ke = min(ks + key_tile, limit)
                    score = (qt @ kh[ks:ke].T) * np.float32(scale)
                    if causal:
                        valid = np.arange(ks, ke)[None, :] <= (
                            np.arange(start, end)[:, None] + tk - tq)
                        score = np.where(valid, score, -np.inf)
                    new_max = np.maximum(maximum, score.max(axis=1, keepdims=True))
                    alpha = np.exp(maximum - new_max)
                    weight = np.exp(score - new_max)
                    acc = alpha * acc + weight @ vh[ks:ke]
                    normalizer = alpha * normalizer + weight.sum(axis=1, keepdims=True)
                    maximum = new_max
                out[batch, head, start:end] = acc / normalizer
                lse[batch, head, start:end] = (maximum + np.log(normalizer))[:, 0]
    return out, lse


def backward(q, k, v, out, lse, dout, causal, scale, query_tile=16, key_tile=32):
    b, hq, tq, d = q.shape
    hkv, tk = k.shape[1:3]
    group = hq // hkv
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    for batch in range(b):
        for head in range(hq):
            kvhead = head // group
            kh, vh = k[batch, kvhead], v[batch, kvhead]
            for start in range(0, tq, query_tile):
                end = min(start + query_tile, tq)
                qt, gt = q[batch, head, start:end], dout[batch, head, start:end]
                delta = (gt * out[batch, head, start:end]).sum(axis=1, keepdims=True)
                limit = tk - tq + end if causal else tk
                for ks in range(0, limit, key_tile):
                    ke = min(ks + key_tile, limit)
                    score = (qt @ kh[ks:ke].T) * np.float32(scale)
                    if causal:
                        valid = np.arange(ks, ke)[None, :] <= (
                            np.arange(start, end)[:, None] + tk - tq)
                        score = np.where(valid, score, -np.inf)
                    p = np.exp(score - lse[batch, head, start:end, None])
                    ds = p * (gt @ vh[ks:ke].T - delta) * np.float32(scale)
                    dq[batch, head, start:end] += ds @ kh[ks:ke]
                    dk[batch, kvhead, ks:ke] += ds.T @ qt
                    dv[batch, kvhead, ks:ke] += p.T @ gt
    return dq, dk, dv
