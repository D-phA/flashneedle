"""FP32 complete-call LayerNorm comparison, original evaluator."""
import argparse,hashlib,json,os,statistics,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'python'),str(ROOT/'tests')]
from kv_cache import source_hashes
from test_layernorm_inference import oracle
import needle as ndl
from needle import nn


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--repeats',type=int,default=31);p.add_argument('--output',type=Path,required=True);p.add_argument('--torch-reference',action='store_true');a=p.parse_args()
    if a.repeats<3 or a.output.exists():p.error('at least 3 repeats; fresh output required')
    dev=getattr(ndl,a.device)();assert dev.enabled();sync=dev.synchronize if a.device=='cuda' else lambda:None
    pinned=source_hashes(ROOT,['src','python','apps']);evaluator=source_hashes(ROOT,['benchmarks','tests']);binary=Path(dev.mod.__file__);bh=hashlib.sha256(binary.read_bytes()).hexdigest()
    torch=None
    if a.torch_reference:
        import torch
        torch.set_num_threads(1)
    result={'device':a.device,'repeats':a.repeats,'implementation_files':pinned,'evaluator_files':evaluator,'backend_sha256':bh,'torch_version':torch.__version__ if torch else None,'all_checks_passed':False,'cases':[],
            'scope':'Allocation-inclusive FP32 LayerNorm call; input/weights resident; no-grad; centered population variance and epsilon1e-5; CUDA synchronization before/after each call.'}
    a.output.parent.mkdir(parents=True,exist_ok=True);old=os.environ.get('NEEDLE_LAYER_NORM')
    try:
        with ndl.no_grad():
            for shape in [(1,256),(4,256),(128,256),(2048,256),(7,17),(17,1024)]:
                rng=np.random.default_rng(902);x=rng.normal(size=shape).astype('float32');w=rng.normal(size=shape[-1]).astype('float32');b=rng.normal(size=shape[-1]).astype('float32');expected=oracle(x,w,b)
                tensor=lambda z:ndl.Tensor(z,device=dev,requires_grad=False)
                layer=nn.LayerNorm1d(shape[-1],device=dev);layer.weight=nn.Parameter(tensor(w));layer.bias=nn.Parameter(tensor(b));inp=tensor(x)
                modes=['baseline','fused']
                if torch:
                    tx,tw,tb=[torch.tensor(z,device=a.device) for z in [x,w,b]];modes+=['torch_fp32']
                def call(mode):
                    if mode=='torch_fp32':return torch.nn.functional.layer_norm(tx,(shape[-1],),tw,tb,1e-5)
                    os.environ['NEEDLE_LAYER_NORM']=mode;return layer(inp)
                errors={};samples={m:[] for m in modes}
                for mode in modes:
                    got=call(mode);observed=got.detach().cpu().numpy() if mode=='torch_fp32' else got.numpy()
                    np.testing.assert_allclose(observed,expected,rtol=5e-5,atol=5e-5);errors[mode]=float(np.max(np.abs(observed-expected)))
                for i in range(a.repeats+3):
                    for mode in modes[::1 if i%2==0 else -1]:
                        sync();start=time.perf_counter();out=call(mode);sync();elapsed=(time.perf_counter()-start)*1000
                        if i>=3:samples[mode].append(elapsed)
                result['cases'].append({'shape':shape,'max_abs_errors':errors,'timings':{m:{'median_ms':statistics.median(v),'samples_ms':v} for m,v in samples.items()}})
                a.output.write_text(json.dumps(result,indent=2)+'\n')
        assert pinned==source_hashes(ROOT,['src','python','apps']) and evaluator==source_hashes(ROOT,['benchmarks','tests']) and bh==hashlib.sha256(binary.read_bytes()).hexdigest()
        result['all_checks_passed']=True
    finally:
        if old is None:os.environ.pop('NEEDLE_LAYER_NORM',None)
        else:os.environ['NEEDLE_LAYER_NORM']=old
        a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'saved':str(a.output),'all_checks_passed':result['all_checks_passed']}))
if __name__=='__main__':main()
