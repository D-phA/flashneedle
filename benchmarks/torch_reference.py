"""PyTorch comparators for the benchmarks (never imported by needle).

Mirrors our layernorm / relu / learned-position architecture, not torch.nn.Transformer defaults.
"""
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right


def configure():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


def attention(q, k, v, precision="float16", backend="math", causal=True):
    """fp32 in -> round q/k/v to precision -> sdpa -> fp32 out.

math: fp32 sdpa on the rounded values (same contract as our simt kernel).
flash: native 16-bit sdpa output then cast, so one extra rounding (labeled separately).
"""
    if backend not in {"math", "flash"}:
        raise ValueError("explicit math or flash attention backend required")
    if backend == "flash" and precision == "float32":
        raise ValueError("flash comparator requires explicit float16/bfloat16")
    dtype = getattr(torch, precision)
    q,k,v = (x.to(dtype) for x in (q,k,v))
    return attention_packed(q,k,v,backend,causal)


def attention_packed(q, k, v, backend="math", causal=True):
    if backend not in {"math", "flash"}:
        raise ValueError("explicit math or flash attention backend required")
    if backend == "math":
        q,k,v = (x.float() for x in (q,k,v))
    tq,tk = q.shape[-2],k.shape[-2]
    mask=None
    is_causal=causal and tq==tk
    # sdpa's non-square is_causal is upper-left; our cache queries align to the end of the
    # prefix (a single query sees all kv)
    if causal and tq!=tk and tq!=1:
        # lower-right bias keeps forced flash working; a bool mask wouldn't
        mask=causal_lower_right(tq,tk)
    choice=SDPBackend.MATH if backend=="math" else SDPBackend.FLASH_ATTENTION
    with sdpa_kernel(choice):
        return F.scaled_dot_product_attention(
            q,k,v,attn_mask=mask,is_causal=is_causal,dropout_p=0.0,
            enable_gqa=q.shape[1]!=k.shape[1]).float()


class TorchTransformer:
    """Uniform-length, contiguous-cache evaluator with copied identical weights."""
    def __init__(self, model, batch, capacity, precision, device, backend="math"):
        configure()
        self.precision,self.device,self.backend=precision,device,backend
        self.capacity,self.batch,self.length=capacity,batch,0
        self.dtype=getattr(torch,precision)
        copy=lambda x: torch.tensor(x.numpy(),dtype=torch.float32,device=device)
        self.positions=copy(model.position_embedding.weight)
        self.layers=[]
        for layer in model.layers.modules:
            a=layer.attention
            norm=lambda n: (copy(n.weight),copy(n.bias),n.eps)
            linear=lambda l: (copy(l.weight),None if l.bias is None else copy(l.bias))
            self.layers.append({
                "norms":[norm(n) for n in (a.prenorm_q,a.prenorm_k,a.prenorm_v)],
                "projections":[linear(l) for l in (a.q_projection,a.k_projection,a.v_projection)],
                "out":linear(a.out_projection),"norm":norm(layer.norm),
                "up":linear(layer.linear1),"down":linear(layer.linear2),
                "heads":a.num_head,"dim":a.dim_head,
                "kv":[torch.empty((batch,a.num_head,capacity,a.dim_head),dtype=self.dtype,device=device)
                      for _ in range(2)]})

    @property
    def storage_bytes(self):
        return sum(x.numel()*x.element_size() for layer in self.layers for x in layer["kv"])

    def reset(self):
        self.length=0

    @staticmethod
    def norm(x, params):
        w,b,eps=params
        return F.layer_norm(x,(x.shape[-1],),w.reshape(-1),b.reshape(-1),eps)

    @staticmethod
    def linear(x, params):
        w,b=params
        y=x@w
        return y if b is None else y+b

    def forward_cached(self, x):
        b,t,_=x.shape
        if b!=self.batch or t<1 or self.length+t>self.capacity:
            raise ValueError("reference supports uniform valid contiguous-cache requests")
        end=self.length+t
        ids=torch.arange(self.length,end,device=self.device)
        x=x+self.positions[ids][None,:,:]
        for layer in self.layers:
            q,k,v=[self.linear(self.norm(x,n),p).reshape(
                       b,t,layer["heads"],layer["dim"]).transpose(1,2).to(self.dtype)
                   for n,p in zip(layer["norms"],layer["projections"])]
            kc,vc=layer["kv"]
            kc[:,:,self.length:end,:]=k
            vc[:,:,self.length:end,:]=v
            y=attention_packed(q,kc[:,:,:end,:],vc[:,:,:end,:],self.backend)
            y=y.transpose(1,2).reshape(b,t,layer["heads"]*layer["dim"])
            x=x+self.linear(y,layer["out"])
            y=self.norm(x,layer["norm"])
            y=F.relu(self.linear(y,layer["up"]))
            x=x+self.linear(y,layer["down"])
        self.length=end
        return x
