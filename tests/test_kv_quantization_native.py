"""Native INT8 KV cache vs an independent NumPy encoding and dense attention.

Tight tolerances compare the same quantized values; approximation quality is measured elsewhere.
"""
import numpy as np
import pytest
import needle as ndl
from needle import nn
from needle.backend_ndarray import NDArray
from quantization_reference import quantize_int8
from test_kv_cache import cache_device, tensor, reference, rounded


def expected(q,k,v,lengths,queries,precision,group,causal=True):
    return reference(rounded(q,precision).astype('float32'),
                     quantize_int8(k,group).reconstruct(),
                     quantize_int8(v,group).reconstruct(),
                     lengths,queries,'float32',causal)


def check_pair(got,want):
    for a,b in zip(got,want):
        np.testing.assert_allclose(a.numpy(),b,rtol=5e-5,atol=5e-5)


@pytest.mark.parametrize('layout',['contiguous','paged'])
@pytest.mark.parametrize('precision',['float32','float16','bfloat16'])
@pytest.mark.parametrize('d,group',[(1,64),(7,3),(65,64),(128,64),(256,17),(17,1),(17,512)])
@pytest.mark.parametrize('causal',[True,False])
def test_int8_native_ragged_split_oracle(cache_device,layout,precision,d,group,causal,monkeypatch):
    monkeypatch.setenv('NEEDLE_CACHE_WORKSPACE','reuse')
    rng=np.random.default_rng(311+d)
    k,v=[rng.normal(size=(2,2,19,d)).astype('float32') for _ in range(2)]
    q=rng.normal(size=(2,4,5,d)).astype('float32')
    cache=ndl.KVCache(2,2,d,23,device=cache_device,precision=precision,layout=layout,
                      page_size=7,quantization='int8',group_size=group)
    slots=8*7 if layout=='paged' else 2*23
    assert cache.storage_bytes==2*slots*2*(d+4*((d+group-1)//group))
    assert cache.metadata_bytes==(4+(8 if layout=='paged' else 0)+1)*4
    saved=[]
    with ndl.no_grad(),cache:
        for start,stop,amounts in [(0,3,[3,3]),(3,19,[16,9])]:
            cache.append(tensor(k[:,:,start:stop],cache_device),tensor(v[:,:,start:stop],cache_device),append_lengths=amounts)
        want=expected(q,k,v,[19,12],[5,3],precision,group,causal)
        for splits in [1,4,32]:
            got=cache.attend(tensor(q,cache_device),query_lengths=[5,3],num_splits=splits,causal=causal,return_lse=True)
            check_pair(got,want);saved.append((got,[a.numpy().copy() for a in got]))
        # Recycle a slot, leaving the other slot's codes/scales/pages intact.
        cache.reset([0]);cache.append(tensor(k[:,:,:3],cache_device),tensor(v[:,:,:3],cache_device),append_lengths=[3,0])
        check_pair(cache.attend(tensor(q,cache_device),query_lengths=[2,0],num_splits=4,causal=causal,return_lse=True),
                   expected(q,k,v,[3,12],[2,0],precision,group,causal))
        for got,copy in saved:
            for a,b in zip(got,copy): np.testing.assert_array_equal(a.numpy(),b)
    assert cache.storage_bytes==cache.metadata_bytes==cache.reserved_workspace_bytes==0


@pytest.mark.parametrize('layout',['contiguous','paged'])
def test_int8_native_rounding_zero_subnormal_and_views(cache_device,layout):
    tiny=np.nextafter(np.float32(0),np.float32(1))
    rows=np.array([[-127,-2.5,-1.5,-.5,.5,1.5,2.5,127,0],
                   [tiny,-tiny,0,0,0,0,0,0,tiny],
                   [0,0,0,0,0,0,0,0,0]],dtype='float32')[:,None,None,:]
    backing=np.zeros((3,1,3,20),dtype='float32');backing[:,:,1:2,1:19:2]=rows
    raw=NDArray(backing,device=cache_device)
    v=ndl.Tensor.make_const(raw[:,:,1:2,1:19:2],requires_grad=False)
    cache=ndl.KVCache(3,1,9,4,device=cache_device,layout=layout,page_size=3,quantization='int8',group_size=8)
    with ndl.no_grad(),cache:
        cache.append(v,v)
        # One cached token makes attention return its reconstructed V exactly.
        got=cache.attend(tensor(np.zeros_like(rows),cache_device)).numpy()
        np.testing.assert_array_equal(got,quantize_int8(rows,8).reconstruct())


@pytest.mark.parametrize('layout',['contiguous','paged'])
@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf,np.finfo(np.float32).max])
def test_int8_native_failure_is_atomic(cache_device,layout,bad):
    cache=ndl.KVCache(2,1,65,9,device=cache_device,layout=layout,page_size=3,quantization='int8')
    good=np.ones((2,1,3,65),dtype='float32')
    with ndl.no_grad(),cache:
        cache.append(tensor(good,cache_device),tensor(good,cache_device))
        old=(cache.lengths,None if cache.page_table is None else cache.page_table.copy(),cache.free_page_count)
        q=tensor(good[:,:,:1],cache_device);before=cache.attend(q).numpy().copy()
        invalid=good.copy();invalid[1,0,1,64]=bad
        # FLT_MAX may or may not overflow after scaling; use the oracle verdict.
        try: quantize_int8(invalid)
        except ValueError:
            with pytest.raises(ValueError,match='finite'):
                cache.append(tensor(good,cache_device),tensor(invalid,cache_device))
            assert cache.lengths==old[0] and cache.free_page_count==old[2]
            if old[1] is not None: np.testing.assert_array_equal(cache.page_table,old[1])
            np.testing.assert_array_equal(cache.attend(q).numpy(),before)
        else:
            cache.append(tensor(good,cache_device),tensor(invalid,cache_device))
            cache.reset();cache.append(tensor(good,cache_device),tensor(good,cache_device))
        # Invalid padded tokens are outside the append contract and ignored.
        invalid[:]=np.nan;invalid[0,:,:1]=1
        cache.append(tensor(invalid,cache_device),tensor(invalid,cache_device),append_lengths=[1,0])
        assert cache.lengths==(4,3)


@pytest.mark.parametrize('bad',[0,-1,1.5,True,2**31])
def test_int8_native_bad_group(cache_device,bad):
    with pytest.raises(ValueError,match='group_size'):
        ndl.KVCache(1,1,64,4,device=cache_device,quantization='int8',group_size=bad)


def test_int8_native_kernel_and_lifecycle_guards(cache_device):
    cache=ndl.KVCache(1,1,64,4,device=cache_device,quantization='int8',precision='float16')
    x=tensor(np.ones((1,1,1,64)),cache_device)
    with pytest.raises(RuntimeError,match='no_grad'): cache.append(x,x)
    for kernel in ['wmma','sm100']:
        with pytest.raises(ValueError,match='SIMT'): cache.validate_kernel(kernel)
    cache.close()
    with ndl.no_grad(),pytest.raises(RuntimeError,match='closed'):cache.append(x,x)


class OracleLayerCache:
    """Test-only full dequantization, independently encoded in NumPy."""
    def __init__(self,cache,precision,group): self.cache,self.precision,self.group=cache,precision,group
    def __getattr__(self,name): return getattr(self.cache,name)
    def append(self,k,v,**kw):
        k,v=[tensor(quantize_int8(a.numpy(),self.group).reconstruct(),self.device) for a in [k,v]]
        return self.cache.append(k,v,**kw)
    def attend(self,q,**kw):
        return self.cache.attend(tensor(rounded(q.numpy(),self.precision),self.device),**kw)


@pytest.mark.parametrize('layout',['contiguous','paged'])
@pytest.mark.parametrize('precision',['float32','float16','bfloat16'])
def test_int8_native_transformer_oracle(cache_device,layout,precision):
    np.random.seed(412)
    model=nn.Transformer(16,32,2,num_head=2,dim_head=8,dropout=0,batch_first=True,
                        device=cache_device,sequence_len=32,attention_backend='flash')
    model.eval()
    actual=model.create_cache(2,layout=layout,page_size=3,quantization='int8',group_size=7,precision=precision)
    oracle=model.create_cache(2,layout=layout,page_size=3,precision='float32')
    oracle.layers=tuple(OracleLayerCache(layer,precision,7) for layer in oracle.layers)
    rng=np.random.default_rng(413)
    with ndl.no_grad(),actual,oracle:
        for amounts in [[5,3],[1,0],[3,2],[1,1]]:
            x=tensor(rng.normal(size=(2,max(amounts),16)),cache_device)
            got=model.forward_cached(x,actual,append_lengths=amounts,num_splits=4)[0].numpy()
            want=model.forward_cached(x,oracle,append_lengths=amounts,num_splits=4)[0].numpy()
            np.testing.assert_allclose(got,want,rtol=2e-4,atol=2e-4)
            assert actual.lengths==oracle.lengths
        actual.reset([0]);oracle.reset([0])
        x=tensor(rng.normal(size=(2,1,16)),cache_device)
        np.testing.assert_allclose(model.forward_cached(x,actual)[0].numpy(),model.forward_cached(x,oracle)[0].numpy(),rtol=2e-4,atol=2e-4)


@pytest.mark.parametrize('layout',['contiguous','paged'])
def test_int8_native_long_prefix(cache_device,layout):
    rng=np.random.default_rng(714)
    k,v=[rng.normal(size=(2,2,1025,65)).astype('float32') for _ in range(2)]
    q=rng.normal(size=(2,8,4,65)).astype('float32')
    with ndl.no_grad(),ndl.KVCache(2,2,65,1030,device=cache_device,layout=layout,
                                  precision='float16',page_size=7,quantization='int8') as cache:
        cache.append(tensor(k,cache_device),tensor(v,cache_device),append_lengths=[1025,997])
        check_pair(cache.attend(tensor(q,cache_device),query_lengths=[4,2],num_splits=32,return_lse=True),
                   expected(q,k,v,[1025,997],[4,2],'float16',64))
