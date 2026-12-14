"""PyTorch comparison adapter checks (torch optional, needed only for comparison runs)."""
from pathlib import Path
import sys
import numpy as np
import pytest
torch=pytest.importorskip("torch")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from torch_reference import attention, TorchTransformer, configure
import needle as ndl
from needle import nn
from test_kv_cache import reference


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
                    reason="pytorch's flash sdpa kernel needs sm80+ (a colab t4 is sm75)")
@pytest.mark.parametrize("precision",["float16","bfloat16"])
@pytest.mark.parametrize("tq,tk,causal",[(1,19,True),(3,19,True),(5,5,True),(3,19,False)])
def test_torch_flash_bottom_right_gqa_and_head_tail(precision,tq,tk,causal):
    configure()
    rng=np.random.default_rng(734)
    q,k,v=[rng.normal(size=s).astype("float32") for s in [(2,4,tq,17),(2,2,tk,17),(2,2,tk,17)]]
    expected=reference(q,k,v,[tk]*2,[tq]*2,precision,causal)[0]
    with torch.inference_mode():
        actual=attention(*(torch.tensor(x,device="cuda") for x in (q,k,v)),
                         precision,"flash",causal).cpu().numpy()
    tolerance=.02 if precision=="bfloat16" else .003
    np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize("precision",["float32","float16","bfloat16"])
@pytest.mark.parametrize("tq,tk,causal",[(1,19,True),(3,19,True),(5,5,True),(3,19,False)])
def test_torch_attention_math_bottom_right_gqa(precision,tq,tk,causal):
    torch.set_num_threads(1);configure()
    rng=np.random.default_rng(731)
    q,k,v=[rng.normal(size=s).astype("float32") for s in [(2,4,tq,17),(2,2,tk,17),(2,2,tk,17)]]
    expected=reference(q,k,v,[tk]*2,[tq]*2,precision,causal)[0]
    with torch.inference_mode():
        actual=attention(*(torch.tensor(x) for x in (q,k,v)),precision,"math",causal).numpy()
    np.testing.assert_allclose(actual,expected,rtol=5e-5,atol=5e-5)


@pytest.mark.parametrize("precision",["float32","float16","bfloat16"])
def test_torch_model_copies_distinct_norms_and_resets(precision):
    torch.set_num_threads(1)
    np.random.seed(732)
    model=nn.Transformer(12,23,2,num_head=2,dim_head=8,batch_first=True,sequence_len=13,
                         device=ndl.cpu(),attention_backend="flash",attention_precision=precision)
    model.eval()
    # Distinguish all affine parameters so accidentally sharing them is caught.
    rng=np.random.default_rng(733)
    for layer in model.layers.modules:
        for norm in (layer.attention.prenorm_q,layer.attention.prenorm_k,layer.attention.prenorm_v):
            norm.weight.data=ndl.Tensor(rng.uniform(.5,1.5,size=(12,)).astype("float32"),device=ndl.cpu())
            norm.bias.data=ndl.Tensor(rng.normal(scale=.1,size=(12,)).astype("float32"),device=ndl.cpu())
    adapter=TorchTransformer(model,2,13,precision,"cpu","math")
    state=model.create_cache(2,precision=precision)
    with ndl.no_grad(),torch.inference_mode():
        try:
            for repeat in range(2):
                adapter.reset();state.reset()
                for count in [5,1,3]:
                    x=rng.normal(size=(2,count,12)).astype("float32")
                    expected=model.forward_cached(ndl.Tensor(x,device=ndl.cpu(),requires_grad=False),state,num_splits=4)[0].numpy()
                    actual=adapter.forward_cached(torch.tensor(x)).numpy()
                    tolerance={"float32":2e-4,"float16":.008,"bfloat16":.06}[precision]
                    np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance)
        finally: state.close()
