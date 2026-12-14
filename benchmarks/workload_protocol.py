"""Load fixed model cases and derive their gemm shapes."""
import hashlib
import json
from pathlib import Path


def load_models(path, role="tuning", ids=None):
    path=Path(path);raw=path.read_bytes();document=json.loads(raw)
    seen=set();selected=[]
    for case in document["cases"]:
        if case["id"] in seen:raise ValueError("duplicate model case")
        seen.add(case["id"])
        for key in ("batch_size","layers","width","mlp_width","head_dimension","query_heads",
                    "kv_heads","input_tokens","output_tokens","page_size"):
            if type(case[key]) is not int or case[key]<1:raise ValueError("invalid model dimension: "+key)
        c,d=case["width"],case["head_dimension"]
        if c%d or case["query_heads"]!=c//d or case["kv_heads"]!=c//d:
            raise ValueError("model heads must equal width/head_dimension for MHA")
        if case["mlp_width"]!=4*c:raise ValueError("model MLP width must be 4x width")
        if case["decode_forward_steps"]!=case["output_tokens"]-1:raise ValueError("OSL includes the first prefill output")
        if case["precision"]!="bfloat16":raise ValueError("protocol requires explicit BF16 attention")
        if case["role"] not in {"tuning","validation"}:raise ValueError("invalid case role")
        if (role=="all" or case["role"]==role) and (not ids or case["id"] in ids):selected.append(case)
    if ids and set(ids)-seen:raise ValueError("unknown case IDs")
    if not selected:raise ValueError("no selected model cases")
    return selected,dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),name=document["name"])


def model_shape(case):
    return tuple(case[k] for k in ("batch_size","width","mlp_width","layers","query_heads",
                                   "head_dimension","input_tokens","decode_forward_steps"))


def gemm_shapes(cases):
    result=[];seen=set()
    for case in cases:
        b,c=case["batch_size"],case["width"]
        for phase,m in [("prefill",b*case["input_tokens"]),("decode",b)]:
            for region,k,n in [("projection",c,c),("mlp_up",c,4*c),("mlp_down",4*c,c)]:
                shape=(1,m,k,n)
                if shape in seen:continue
                seen.add(shape);result.append((f"{phase}_{region}_m{m}_k{k}_n{n}",shape,False,False))
    return result
