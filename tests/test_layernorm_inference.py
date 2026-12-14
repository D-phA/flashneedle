"""LayerNorm inference and fallback tests."""
import numpy as np
import pytest
import needle as ndl
from needle import nn
from needle.backend_ndarray import NDArray
from test_kv_cache import cache_device, tensor


def oracle(x,w,b,eps=1e-5):
    x=x.astype('float64');centered=x-x.mean(axis=-1,keepdims=True)
    return centered/np.sqrt((centered*centered).mean(axis=-1,keepdims=True)+eps)*w+b


KERNELS=pytest.mark.parametrize('norm_kernel',['warp','row'])  # NEEDLE_LAYER_NORM_KERNEL


@pytest.mark.parametrize('shape',[(1,1),(7,17),(2,3,64),(33,256),(7,257),(3,1024),(5,2049)])
@pytest.mark.parametrize('pattern',['random','constant','small_variance'])
@KERNELS
def test_layernorm_inference_oracle(cache_device,shape,pattern,norm_kernel,monkeypatch):
    monkeypatch.setenv('NEEDLE_LAYER_NORM_KERNEL',norm_kernel)
    rng=np.random.default_rng(736);x=rng.normal(size=shape).astype('float32')
    if pattern=='constant':x.fill(3.25)
    if pattern=='small_variance':x*=np.float32(1e-4)
    w=rng.normal(size=shape[-1]).astype('float32');b=rng.normal(size=shape[-1]).astype('float32')
    layer=nn.LayerNorm1d(shape[-1],device=cache_device);layer.weight=nn.Parameter(tensor(w,cache_device));layer.bias=nn.Parameter(tensor(b,cache_device))
    source=tensor(x,cache_device);expected=oracle(x,w,b)
    with ndl.no_grad():
        monkeypatch.setenv('NEEDLE_LAYER_NORM','baseline');baseline=layer(source).numpy().copy()
        monkeypatch.setenv('NEEDLE_LAYER_NORM','fused');result=layer(source)
    assert not result.requires_grad
    np.testing.assert_allclose(result.numpy(),expected,rtol=5e-5,atol=5e-5)
    np.testing.assert_allclose(result.numpy(),baseline,rtol=5e-5,atol=5e-5)


@pytest.mark.parametrize('layout',['offset_channel_stride','permuted_rows','broadcast'])
@KERNELS
def test_layernorm_inference_views_and_affines(cache_device,layout,norm_kernel,monkeypatch):
    monkeypatch.setenv('NEEDLE_LAYER_NORM_KERNEL',norm_kernel)
    rng=np.random.default_rng(737);raw=NDArray(rng.normal(size=(3,5,34)).astype('float32'),device=cache_device)
    x=raw[:,:,1:34:2]
    if layout=='permuted_rows':x=x.permute((1,0,2))
    if layout=='broadcast':x=x[:1,:1,:].broadcast_to((3,5,17))
    weight=NDArray(rng.normal(size=35).astype('float32'),device=cache_device)[1:35:2]
    bias=NDArray(np.array([.25],dtype='float32'),device=cache_device).broadcast_to((17,))
    layer=nn.LayerNorm1d(17,device=cache_device)
    layer.weight=nn.Parameter(ndl.Tensor.make_const(weight));layer.bias=nn.Parameter(ndl.Tensor.make_const(bias))
    expected=oracle(x.numpy(),weight.numpy(),bias.numpy())
    monkeypatch.setenv('NEEDLE_LAYER_NORM','fused')
    with ndl.no_grad():got=layer(ndl.Tensor.make_const(x))
    np.testing.assert_allclose(got.numpy(),expected,rtol=5e-5,atol=5e-5)


def test_layernorm_inference_keeps_training_gradients(cache_device,monkeypatch):
    rng=np.random.default_rng(738);x=rng.normal(size=(7,17)).astype('float32');w=rng.normal(size=17).astype('float32');b=rng.normal(size=17).astype('float32');up=rng.normal(size=x.shape).astype('float32')
    layer=nn.LayerNorm1d(17,device=cache_device);layer.weight=nn.Parameter(tensor(w,cache_device));layer.bias=nn.Parameter(tensor(b,cache_device))
    source=ndl.Tensor(x,device=cache_device,requires_grad=True)
    monkeypatch.setenv('NEEDLE_LAYER_NORM','fused')
    (layer(source)*tensor(up,cache_device)).sum().backward()
    centered=x.astype('float64')-x.astype('float64').mean(-1,keepdims=True)
    var=(centered*centered).mean(-1,keepdims=True);inv=1/np.sqrt(var+1e-5);dy=up*w
    dx=inv*(dy-dy.mean(-1,keepdims=True)-centered/(var+1e-5)*(dy*centered).mean(-1,keepdims=True))
    np.testing.assert_allclose(source.grad.numpy(),dx,rtol=5e-5,atol=5e-5)
    np.testing.assert_allclose(layer.weight.grad.numpy(),(up*centered*inv).sum(0),rtol=5e-5,atol=5e-5)
    np.testing.assert_allclose(layer.bias.grad.numpy(),up.sum(0),rtol=5e-5,atol=5e-5)


@KERNELS
def test_layernorm_inference_dispatch_and_bad_mode(cache_device,monkeypatch,norm_kernel):
    # Pin the kernel switch so the recorded entry point matches the kernel under test.
    monkeypatch.setenv('NEEDLE_LAYER_NORM_KERNEL',norm_kernel)
    layer=nn.LayerNorm1d(17,device=cache_device);x=tensor(np.ones((3,17)),cache_device)
    monkeypatch.setenv('NEEDLE_LAYER_NORM','invalid')
    with pytest.raises(ValueError,match='NEEDLE_LAYER_NORM'):layer(x)
    monkeypatch.setenv('NEEDLE_LAYER_NORM','fused')
    if cache_device.name=='cuda':
        entry='layer_norm_inference'+('_row' if norm_kernel=='row' else '')
        calls=[];original=getattr(cache_device.mod,entry)
        def record(*args):calls.append(True);return original(*args)
        monkeypatch.setattr(cache_device.mod,entry,record)
        with ndl.no_grad():layer(x)
        assert len(calls)==1
        layer(x)
        assert len(calls)==1  # gradient-enabled execution uses the original ops
    else:
        with ndl.no_grad():np.testing.assert_array_equal(layer(x).numpy(),np.zeros((3,17)))


@KERNELS
def test_layernorm_inference_native_bounds_and_grid(cache_device,norm_kernel):
    if cache_device.name!='cuda':pytest.skip('native CUDA entry point')
    dev=cache_device;x=NDArray(np.ones((262145,1),dtype='float32'),device=dev);w=NDArray(np.ones(1,dtype='float32'),device=dev);b=NDArray(np.array([.25],dtype='float32'),device=dev);out=NDArray.make(x.shape,device=dev)
    entry=getattr(dev,'layer_norm_inference'+('_row' if norm_kernel=='row' else ''))
    entry(x._handle,w._handle,b._handle,out._handle,x.shape,x.strides,0,0,0,1,1,1e-5)
    np.testing.assert_array_equal(out.numpy(),np.full(x.shape,.25,dtype='float32'))
    with pytest.raises(ValueError,match='view'):
        entry(x._handle,w._handle,b._handle,out._handle,x.shape,x.strides,1,0,0,1,1,1e-5)
    with pytest.raises(ValueError,match='alias'):
        entry(x._handle,w._handle,b._handle,x._handle,x.shape,x.strides,0,0,0,1,1,1e-5)


@pytest.mark.parametrize('dim',[17,1024,2048,2049,8192])
@pytest.mark.parametrize('pattern',['random','constant','small_variance'])
@KERNELS
def test_shared_qkv_norm_distinct_affines_and_retained_outputs(cache_device,monkeypatch,dim,pattern,norm_kernel):
    from needle.nn.inference import shared_layer_norm_inference
    monkeypatch.setenv('NEEDLE_LAYER_NORM_KERNEL',norm_kernel)
    rng=np.random.default_rng(1741);raw=rng.normal(size=(3,dim*2+1)).astype('float32')
    if pattern=='constant':raw.fill(3.25)
    if pattern=='small_variance':raw*=np.float32(1e-4)
    arr=NDArray(raw,device=cache_device)[:,1:dim*2+1:2];x=ndl.Tensor.make_const(arr)
    layers=[nn.LayerNorm1d(dim,device=cache_device) for _ in range(3)]
    for layer in layers:
        w=NDArray(rng.normal(size=2*dim+1).astype('float32'),device=cache_device)[1:2*dim+1:2]
        b=NDArray(rng.normal(size=1).astype('float32'),device=cache_device).broadcast_to((dim,))
        layer.weight=nn.Parameter(ndl.Tensor.make_const(w));layer.bias=nn.Parameter(ndl.Tensor.make_const(b))
    monkeypatch.setenv('NEEDLE_LAYER_NORM','shared')
    with ndl.no_grad():
        first=shared_layer_norm_inference(x,layers)
        second=shared_layer_norm_inference(x*2,layers)
        ordinary=[layer(x) for layer in layers]
    for i,value in enumerate(first):
        assert not value.requires_grad
        np.testing.assert_allclose(value.numpy(),oracle(arr.numpy(),layers[i].weight.numpy(),layers[i].bias.numpy()),rtol=5e-5,atol=5e-5)
        np.testing.assert_allclose(value.numpy(),ordinary[i].numpy(),rtol=5e-5,atol=5e-5)
        assert value.realize_cached_data()._handle is not second[i].realize_cached_data()._handle


def test_shared_qkv_norm_eps_fallback_and_training(cache_device,monkeypatch):
    from needle.nn.inference import shared_layer_norm_inference
    rng=np.random.default_rng(1742);a=rng.normal(size=(3,17)).astype('float32')
    layers=[nn.LayerNorm1d(17,eps=eps,device=cache_device) for eps in (1e-5,1e-3,1e-4)]
    monkeypatch.setenv('NEEDLE_LAYER_NORM','shared')
    x=ndl.Tensor(a,device=cache_device,requires_grad=True)
    actual=shared_layer_norm_inference(x,layers)
    sum((value*value).sum() for value in actual).backward()
    dx=x.grad.numpy().copy()
    monkeypatch.setenv('NEEDLE_LAYER_NORM','baseline')
    y=ndl.Tensor(a,device=cache_device,requires_grad=True)
    sum((layer(y)**2).sum() for layer in layers).backward()
    np.testing.assert_allclose(dx,y.grad.numpy(),rtol=5e-5,atol=5e-5)
    with ndl.no_grad():
        monkeypatch.setenv('NEEDLE_LAYER_NORM','shared');got=shared_layer_norm_inference(x,layers)
    for i,value in enumerate(got):
        np.testing.assert_allclose(value.numpy(),oracle(a,np.ones(17),np.zeros(17),layers[i].eps),rtol=5e-5,atol=5e-5)
