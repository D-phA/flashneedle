"""Matched model comparison and candidate ablations.

Original evaluator; PyTorch remains outside the submitted model implementation.
The historical transformer_decode.py evaluator remains unchanged.
metal: same workloads/flags; cuda-only switches are no-ops there, no counters, no pytorch ref.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda","metal"],default="cuda")
    p.add_argument("--implementation-root",type=Path,default=ROOT)
    p.add_argument("--preset",choices=["smoke","project"],default="smoke")
    p.add_argument("--precision",choices=["float32","float16","bfloat16"],default="float16")
    p.add_argument("--kernel",choices=["simt","wmma","sm100"],default="simt")
    p.add_argument("--prefill-kernel",choices=["simt","wmma","sm100"],
                   help="Attention kernel for the multi-token prefill call only; decode steps keep --kernel")
    p.add_argument("--layout",choices=["contiguous","paged"],default="contiguous")
    p.add_argument("--splits",type=int,default=4)
    p.add_argument("--modes",nargs="+",choices=["custom","legacy","decode8","decode16","decode32","register","pipeline","skinny","skinny2","wide","wide-forced","stream"],default=["custom","legacy"])
    p.add_argument("--workspaces",nargs="+",choices=["per_call","reuse"],default=["per_call"])
    p.add_argument("--layernorms",nargs="+",choices=["baseline","fused","shared","fused-row","shared-row"],default=["baseline"],
                   help="NEEDLE_LAYER_NORM; a -row suffix selects the CTA-per-row kernels (NEEDLE_LAYER_NORM_KERNEL=row)")
    p.add_argument("--attention-variants",nargs="+",choices=["baseline/requested","single/requested","single/occupancy","baseline/occupancy","rows/requested","rows/requested/tiled","rows2/requested/tiled","rows2/occupancy/tiled"],
                   default=["baseline/requested"],help="NEEDLE_CACHE_DECODE / NEEDLE_CACHE_SPLITS [/ NEEDLE_CACHE_PREFILL]; the default measures the pre-promotion parent explicitly")
    p.add_argument("--runtimes",nargs="+",choices=["direct/sync","caching/sync","caching/async","direct/async"],default=["direct/sync"],
                   help="CUDA allocator/upload modes; the default measures the pre-promotion direct/sync parent explicitly")
    p.add_argument("--decode-graphs",nargs="+",choices=["off","replay"],default=["off"],
                   help="NEEDLE_DECODE_GRAPH; replay captures one decode step per configuration ")
    p.add_argument("--strided",nargs="+",choices=["generic","fast"],default=["fast"],
                   help="NEEDLE_CUDA_STRIDED: 32-bit strided indexing (the default) or generic (bit for bit the same results)")
    p.add_argument("--epilogue",nargs="+",choices=["unfused","fused","decode"],default=["unfused"],
                   help="NEEDLE_LINEAR_EPILOGUE: separate bias/ReLU/residual kernels, the GEMM's store, or the store at <= 8 rows only (decode, the library default); bit for bit")
    p.add_argument("--qkv",nargs="+",choices=["separate","grouped","grouped-same","auto"],default=["separate"],
                   help="NEEDLE_CUDA_QKV: three Q/K/V projection launches (this option's default, the parent), one launch with a batch-of-three plan, one launch with each projection's own plan (bit for bit separate), or auto (the library default: grouped at one row, grouped-same at 2-8)")
    p.add_argument("--skinny-ctas",nargs="+",choices=["2","3","4","5","6"],default=["2"],
                   help="NEEDLE_CUDA_SKINNY_CTAS: the CTAs per SM its split plan aims at (2, the library default, is the parent)")
    p.add_argument("--workloads",type=Path)
    p.add_argument("--role",choices=["tuning","validation","all"],default="tuning")
    p.add_argument("--cases",nargs="+")
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--page-size",type=int,default=16)
    p.add_argument("--torch-reference",choices=["math","flash","both"])
    p.add_argument("--repeats",type=int,default=31)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.repeats<3 or not 1<=a.splits<=128 or a.warmup<0 or a.page_size<1: p.error("at least 3 repeats, nonnegative warmup, positive page size and 1..128 splits required")
    if len(set(a.modes))!=len(a.modes) or len(set(a.workspaces))!=len(a.workspaces) or len(set(a.layernorms))!=len(a.layernorms) or len(set(a.runtimes))!=len(a.runtimes) or len(set(a.attention_variants))!=len(a.attention_variants) or len(set(a.strided))!=len(a.strided) or len(set(a.epilogue))!=len(a.epilogue) or len(set(a.qkv))!=len(a.qkv) or len(set(a.skinny_ctas))!=len(a.skinny_ctas): p.error("duplicate modes")
    if a.device!="cuda" and a.runtimes!=["direct/sync"]: p.error("--runtimes applies only to CUDA")
    if a.torch_reference and a.device=="metal": p.error("no PyTorch reference on metal (cuda/cpu only)")
    if a.torch_reference and a.layout!="contiguous": p.error("matched PyTorch model comparison requires contiguous layout")
    if a.torch_reference in {"flash","both"} and (a.device!="cuda" or a.precision=="float32"):
        p.error("flash comparator requires CUDA and explicit 16-bit attention precision")
    implementation=a.implementation_root.resolve()
    sys.path.insert(0,str(implementation/"python"))
    import needle as ndl
    from needle import nn
    from kv_cache import source_hashes
    from foundation import command_output
    if not Path(ndl.__file__).resolve().is_relative_to(implementation/"python"): raise RuntimeError("wrong implementation")
    device=getattr(ndl,a.device)()
    if not device.enabled(): raise RuntimeError("requested backend unavailable")
    sync=device.synchronize if a.device in ("cuda","metal") else lambda:None
    torch=None
    if a.torch_reference:
        import torch
        from torch_reference import TorchTransformer
        if a.device=="cpu": torch.set_num_threads(1)
    shapes=[(2,16,32,2,2,16,8,3)] if a.preset=="smoke" else [
        (1,256,1024,2,4,64,128,8),(4,256,1024,2,4,64,512,8)]
    cases=[None]*len(shapes);workload_manifest=None
    if a.workloads:
        from workload_protocol import load_models,model_shape
        cases,workload_manifest=load_models(a.workloads,a.role,a.cases)
        shapes=[model_shape(case) for case in cases]
        if a.precision!="bfloat16":p.error("model protocol requires --precision bfloat16")
    modes=a.modes if a.device=="cuda" else [a.device]   # the gemm mode switch is cuda-only
    pinned=source_hashes(implementation,["src","python","apps"])
    evaluator=source_hashes(ROOT,["benchmarks","tests"])
    binary=Path(device.mod.__file__); binary_hash=hashlib.sha256(binary.read_bytes()).hexdigest()
    result={"device":a.device,"precision":a.precision,"kernel":a.kernel,"prefill_kernel":a.prefill_kernel,"layout":a.layout,
        "splits":a.splits,"repeats":a.repeats,"layernorm_modes":a.layernorms,"runtime_modes":a.runtimes,"attention_variants":a.attention_variants,"strided_modes":a.strided,"epilogue_modes":a.epilogue,"qkv_modes":a.qkv,"skinny_ctas":a.skinny_ctas,"implementation_files":pinned,"evaluator_files":evaluator,
        "workload_manifest":workload_manifest,"warmup":a.warmup,
        "backend_sha256":binary_hash,"torch_version":torch.__version__ if torch else None,
        "torch_cuda_version":torch.version.cuda if torch else None,"torch_tf32_allowed":False if torch else None,
        "scope":"Resident embeddings to hidden states, uniform-length requests, reset/prefill/decode, all layers and host dispatch.",
        "setup":"Weights, input uploads and cache pools excluded; scratch grows inside calls. Warm retained scratch reported.",
        "reference_contracts":{"math":"FP32 SDPA on explicitly rounded QKV, FP32 output.",
                              "flash":"Forced Flash SDPA; native 16-bit output then cast to FP32, an extra-rounding variant."},
        "gpu":device.device_name() if a.device=="metal" else command_output(["nvidia-smi","--query-gpu=name,compute_cap,driver_version","--format=csv,noheader"]),
        "all_checks_passed":False,"workloads":[]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def set_runtime(runtime):
        if runtime and a.device=="cuda": device.mod.set_runtime(*runtime.split("/"))
    initial_runtime=device.mod.runtime_modes() if a.device=="cuda" else None
    def set_variant(variant):
        decode,policy,*prefill=(variant or "baseline/requested").split("/")
        os.environ["NEEDLE_CACHE_DECODE"]=decode; os.environ["NEEDLE_CACHE_SPLITS"]=policy
        os.environ["NEEDLE_CACHE_PREFILL"]=prefill[0] if prefill else "baseline"
    def set_norm(norm):
        base,_,kernel=norm.partition("-")
        os.environ["NEEDLE_LAYER_NORM"]=base; os.environ["NEEDLE_LAYER_NORM_KERNEL"]=kernel or "warp"
    def set_graph(graph):
        os.environ["NEEDLE_DECODE_GRAPH"]=graph or "off"
    def set_strided(switches):   # (strided mode, epilogue mode, Q/K/V mode, plan target), or None for the parents
        strided,epilogue,qkv,ctas=switches or ("fast","unfused","separate","2")
        os.environ["NEEDLE_CUDA_STRIDED"]=strided; os.environ["NEEDLE_LINEAR_EPILOGUE"]=epilogue
        os.environ["NEEDLE_CUDA_QKV"]=qkv; os.environ["NEEDLE_CUDA_SKINNY_CTAS"]=ctas
    old={key:os.environ.get(key) for key in ["NEEDLE_CUDA_MATMUL","NEEDLE_CACHE_WORKSPACE","NEEDLE_LAYER_NORM","NEEDLE_LAYER_NORM_KERNEL",
                                             "NEEDLE_CACHE_DECODE","NEEDLE_CACHE_SPLITS","NEEDLE_CACHE_PREFILL","NEEDLE_DECODE_GRAPH",
                                             "NEEDLE_CUDA_STRIDED","NEEDLE_LINEAR_EPILOGUE","NEEDLE_CUDA_QKV","NEEDLE_CUDA_SKINNY_CTAS"]}
    try:
        with ndl.no_grad(), (torch.inference_mode() if torch else nullcontext()):
            for case,shape in zip(cases,shapes):
                b,c,mlp,layers,h,d,prompt,steps=shape
                np.random.seed(916)
                model=nn.Transformer(c,mlp,layers,num_head=h,dim_head=d,batch_first=True,
                    sequence_len=prompt+steps,device=device,attention_backend="flash",
                    attention_precision=a.precision,attention_kernel=a.kernel)
                model.eval()
                data=np.random.default_rng(917).normal(size=(b,prompt+steps,c)).astype("float32")
                tensor=lambda x:ndl.Tensor(x,device=device,requires_grad=False)
                prefix=tensor(data[:,:prompt]); tokens=[tensor(data[:,prompt+i:prompt+i+1]) for i in range(steps)]
                states={}; refs={}; functions={}; runtimes={}; variants={}; graphs={}; strideds={}
                try:
                    for workspace in a.workspaces:
                        os.environ["NEEDLE_CACHE_WORKSPACE"]=workspace
                        state=model.create_cache(b,layout=a.layout,precision=a.precision,page_size=case["page_size"] if case else a.page_size)
                        states[workspace]=state
                        for mode in modes:
                            for norm in a.layernorms:
                              for runtime in a.runtimes:
                               for variant in a.attention_variants:
                                for graph in a.decode_graphs:
                                 for strided,epilogue,qkv,ctas in [(s,e,q,c) for s in a.strided for e in a.epilogue for q in a.qkv for c in a.skinny_ctas]:
                                  name=mode+"/"+workspace+("/norm-"+norm if a.layernorms!=["baseline"] else "")+(
                                    "/rt-"+runtime.replace("/","-") if a.runtimes!=["direct/sync"] else "")+(
                                    "/attn-"+variant.replace("/","-") if a.attention_variants!=["baseline/requested"] else "")+(
                                    "/graph-"+graph if a.decode_graphs!=["off"] else "")+(
                                    "/strided-"+strided if a.strided!=["fast"] else "")+(
                                    "/epilogue-"+epilogue if a.epilogue!=["unfused"] else "")+(
                                    "/qkv-"+qkv if a.qkv!=["separate"] else "")+(
                                    "/ctas-"+ctas if a.skinny_ctas!=["2"] else "")
                                  functions[name]=(mode,norm,state.reset,
                                    lambda x,s=state:model.forward_cached(x,s,num_splits=a.splits,
                                        kernel=a.prefill_kernel if a.prefill_kernel and x.shape[1]>1 else None)[0],prefix,tokens)
                                  runtimes[name]=runtime; variants[name]=variant; graphs[name]=graph; strideds[name]=(strided,epilogue,qkv,ctas)
                    if torch:
                        tp=torch.tensor(data[:,:prompt],device=a.device)
                        ts=[torch.tensor(data[:,prompt+i:prompt+i+1],device=a.device) for i in range(steps)]
                        for backend in (["math","flash"] if a.torch_reference=="both" else [a.torch_reference]):
                            ref=TorchTransformer(model,b,prompt+steps,a.precision,a.device,backend)
                            refs[backend]=ref
                            functions["torch_"+backend]=(None,"baseline",ref.reset,ref.forward_cached,tp,ts)
                    os.environ["NEEDLE_CUDA_MATMUL"]="custom"
                    set_norm("baseline"); set_graph(None); set_strided(None)
                    expected=model(tensor(data))[0].numpy()
                    tolerance={"float32":2e-4,"float16":0.008,"bfloat16":0.06}[a.precision]
                    errors={}; reference_misses={}
                    for name,(mode,norm,reset,call,pre,ts) in functions.items():
                        set_norm(norm)
                        if mode and a.device=="cuda": os.environ["NEEDLE_CUDA_MATMUL"]=mode
                        set_runtime(runtimes.get(name)); set_variant(variants.get(name)); set_graph(graphs.get(name)); set_strided(strideds.get(name))
                        reset(); outputs=[call(pre)]+[call(t) for t in ts]
                        pieces=[x.cpu().numpy() if name.startswith("torch_") else x.numpy() for x in outputs]
                        observed=np.concatenate(pieces,axis=1)
                        errors[name]=float(np.max(np.abs(observed-expected)))
                        # Our configurations must meet the tolerance. A PyTorch reference is a timing
                        # comparison: a miss (same tolerance) is counted and recorded, not fatal.
                        # (PyTorch flash rounds its attention output to BF16 and can miss by ~7e-4.)
                        if name.startswith("torch_"):
                            missed=int(np.sum(~np.isclose(observed,expected,rtol=tolerance,atol=tolerance)))
                            if missed: reference_misses[name]=dict(elements=missed,of=int(observed.size))
                        else:
                            np.testing.assert_allclose(observed,expected,rtol=tolerance,atol=tolerance,err_msg=name)
                    outputs=None
                    samples={name:{key:[] for key in ["reset_ms","prefill_ms","decode_total_ms","total_ms"]} for name in functions}
                    step_samples={name:[] for name in functions}
                    order=list(functions)
                    for repeat in range(a.repeats+a.warmup):
                        for name in order[::1 if repeat%2==0 else -1]:
                            mode,norm,reset,call,pre,ts=functions[name]
                            set_norm(norm)
                            if mode and a.device=="cuda": os.environ["NEEDLE_CUDA_MATMUL"]=mode
                            set_runtime(runtimes.get(name)); set_variant(variants.get(name)); set_graph(graphs.get(name)); set_strided(strideds.get(name))
                            output=None
                            sync();start=time.perf_counter()
                            reset();sync();r=time.perf_counter()
                            output=call(pre);sync();f=time.perf_counter()
                            per_step=[];previous=f
                            for token in ts:
                                output=call(token);sync();now=time.perf_counter()
                                per_step.append((now-previous)*1000);previous=now
                            end=time.perf_counter()
                            if repeat>=a.warmup:
                                step_samples[name].append(per_step)
                                for key,seconds in [("reset_ms",r-start),("prefill_ms",f-r),
                                                    ("decode_total_ms",end-f),("total_ms",end-start)]:
                                    samples[name][key].append(seconds*1000)
                    # Untimed mechanism check: device calls/uploads in one warm decode step.
                    counters={}
                    for name,runtime in (runtimes.items() if a.device=="cuda" else []):
                        mode,norm,reset,call,pre,ts=functions[name]
                        set_norm(norm)
                        if mode and a.device=="cuda": os.environ["NEEDLE_CUDA_MATMUL"]=mode
                        set_runtime(runtime); set_variant(variants.get(name)); set_graph(graphs.get(name)); set_strided(strideds.get(name)); reset(); call(pre)
                        for token in ts[:-1]: call(token)
                        sync(); device.mod.runtime_reset_counters()
                        output=call(ts[-1]); sync()
                        state=states[name.split("/")[1]]
                        counters[name]=dict(device.mod.runtime_stats(),
                            decode_path=state.last_decode_path,
                            decode_graph_nodes=[getattr(g,"nodes",None) for g in state.decode_graphs.values()],
                            attention_paths=[getattr(c,"last_attention_path",None) for c in states[name.split("/")[1]].layers],
                            num_splits=[getattr(c,"last_num_splits",None) for c in states[name.split("/")[1]].layers])
                    set_runtime("direct/sync"); set_variant(None); set_graph(None); set_strided(None)
                    result["workloads"].append({"B_C_MLP_layers_H_D_prompt_steps":shape,
                        "runtime_last_step_counters":counters,
                        "case":case,"input_tokens":prompt,"output_tokens":steps+1 if case else None,
                        "decode_forward_steps":steps,"sequence_capacity":prompt+steps,
                        "output_count_convention":"OSL includes the final prefill position" if case else "historical post-prefill forward count",
                        "decode_step_samples_ms":step_samples,
                        "aggregate_decode_tokens_per_second":{name:b*steps/(statistics.median(timing["decode_total_ms"])/1000)
                                                                for name,timing in samples.items()},
                        "kv_storage_bytes":{k:s.storage_bytes for k,s in states.items()},
                        "reserved_workspace_bytes":{k:sum(getattr(c,"reserved_workspace_bytes",0) for c in s.layers) for k,s in states.items()},
                        "torch_kv_storage_bytes":{k:s.storage_bytes for k,s in refs.items()},
                        "integration_max_abs_errors":errors,
                        "reference_tolerance_misses":reference_misses,
                        "timings":{name:{key:{"median_ms":statistics.median(v),"samples_ms":v}
                                         for key,v in timing.items()} for name,timing in samples.items()}})
                    a.output.write_text(json.dumps(result,indent=2)+"\n")
                finally:
                    for state in states.values(): state.close()
        if (pinned!=source_hashes(implementation,["src","python","apps"]) or
            evaluator!=source_hashes(ROOT,["benchmarks","tests"]) or
            binary_hash!=hashlib.sha256(binary.read_bytes()).hexdigest()):
            raise RuntimeError("implementation/evaluator/backend changed during benchmark")
        result["all_checks_passed"]=True
    finally:
        if initial_runtime: device.mod.set_runtime(*initial_runtime)
        for key,value in old.items():
            if value is None: os.environ.pop(key,None)
            else: os.environ[key]=value
        a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"saved":str(a.output),"all_checks_passed":True,"cases":len(result["workloads"])}))


if __name__=="__main__": main()
