"""Phase A3 hardware ceilings and matched compiled precision ablations."""
import argparse
import json
from pathlib import Path
import statistics
from .bench import Case, launch, read_json, write_json, sha256, capture
from dataclasses import asdict


def configure_model(model, variant):
    import torch
    from .model import RMSNorm
    if variant not in ("bf16_residual", "explicit_norm", "combined"):
        raise ValueError(variant)
    if variant in ("bf16_residual", "combined"):
        # Cast embedding outputs before their addition; master weights remain FP32.
        for embedding in (model.token, model.pos):
            embedding.register_forward_hook(lambda m, a, y: y.to(torch.bfloat16))
        # Native RMSNorm with FP32 weight may promote the output; preserve residual dtype.
        for m in model.modules():
            if isinstance(m, RMSNorm):
                m.register_forward_hook(lambda m, a, y: y.to(a[0].dtype))
    if variant in ("explicit_norm", "combined"):
        def norm(self, x):
            z = x.float()
            return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) +
                                    torch.finfo(x.dtype).eps) * self.weight).to(x.dtype)
        import types
        for m in model.modules():
            if isinstance(m, RMSNorm):
                m.forward = types.MethodType(norm, m)


def shapes(tokens, width, vocab):
    for name, i, o in (("qkv", width, 3*width), ("proj", width,width),
                       ("up",width,4*width), ("down",4*width,width),
                       ("head",width,vocab)):
        yield name+"_forward", tokens,i,o
        yield name+"_dx", tokens,o,i
        yield name+"_dw", o,tokens,i


def hardware(cfg, vocab, repeats=30):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    def timed(fn):
        for _ in range(5): fn()
        torch.cuda.synchronize()
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(repeats): fn()
        b.record()
        b.synchronize()
        return a.elapsed_time(b)/repeats
    result = dict(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                  torch=torch.__version__, gemm=[], bandwidth=[])
    for name,m,k,n in shapes(cfg["batch_size"]*cfg["block_size"],cfg["dim"],vocab):
        # Forward and input-gradient use transposed weight layout; weight gradient
        # uses a transposed activation. No allocation inside the timed operation.
        if name.endswith("_dw"):
            a=torch.randn(k,m,device="cuda",dtype=torch.bfloat16).T
            b=torch.randn(k,n,device="cuda",dtype=torch.bfloat16)
        elif name.endswith("_dx"):
            a=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
            b=torch.randn(k,n,device="cuda",dtype=torch.bfloat16)
        else:
            a=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
            b=torch.randn(n,k,device="cuda",dtype=torch.bfloat16).T
        c=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
        ms=timed(lambda: torch.mm(a,b,out=c))
        result["gemm"].append(dict(name=name,m=m,k=k,n=n,ms=ms,tflops=2*m*k*n/ms/1e9))
        del a,b,c
    for mib in (1,4,8,16,32,64,128,256):
        a=torch.ones(mib*1024**2//4,device="cuda")
        b=torch.empty_like(a)
        ms=timed(lambda: b.copy_(a))
        result["bandwidth"].append(dict(buffer_mib=mib,ms=ms,logical_gbps=2*mib*1024**2/ms/1e6))
        del a,b
    # FP8 probe only: scaled_mm API varies across torch versions.
    try:
        a=torch.randn(4096,384,device="cuda").to(torch.float8_e4m3fn)
        b=torch.randn(1152,384,device="cuda").to(torch.float8_e4m3fn).T
        scale=torch.ones((),device="cuda")
        fn=lambda: torch._scaled_mm(a,b,scale_a=scale,scale_b=scale,out_dtype=torch.bfloat16)
        ms=timed(fn)
        result["fp8_probe"]=dict(status="ok",ms=ms,tflops=2*4096*384*1152/ms/1e9,
                                 note="prequantized forward only; excludes scaling and backward")
    except Exception as e:
        result["fp8_probe"]=dict(status="unsupported_or_error",reason=str(e))
    return result


def trace_summary(path):
    events=read_json(path)["traceEvents"]
    gpu=[e for e in events if e.get("ph")=="X" and e.get("cat") in
         ("kernel","gpu_memcpy","gpu_memset") and e.get("dur",0)>0]
    intervals=sorted((e["ts"],e["ts"]+e["dur"]) for e in gpu)
    active=0
    if intervals:
        lo,hi=intervals[0]
        for a,b in intervals[1:]:
            if a>hi:
                active+=hi-lo
                lo,hi=a,b
            else: hi=max(hi,b)
        active+=hi-lo
    span=max((b for a,b in intervals),default=0)-min((a for a,b in intervals),default=0)
    names={}
    for e in gpu:
        n=e.get("name","unknown")
        names[n]=names.get(n,0)+e["dur"]
    return dict(events=len(gpu),active_ms=active/1000,span_ms=span/1000,
                active_fraction=active/span if span else None,
                top_kernels=sorted(names.items(),key=lambda x:-x[1])[:40])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/4060-byte.json")
    p.add_argument("--out",type=Path,default=Path("runs/phase-a3"))
    p.add_argument("--steps",type=int,default=200)
    p.add_argument("--warmup",type=int,default=20)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--timeout",type=int,default=1200)
    p.add_argument("--hardware-only",action="store_true")
    p.add_argument("--skip-hardware",action="store_true")
    a=p.parse_args(argv)
    cfg=read_json(a.config)
    if min(a.steps,a.warmup,a.repeats,a.timeout)<1 or a.steps+a.warmup+2>cfg["steps"]:
        p.error("invalid step budget")
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    data=Path(cfg["data"])
    meta=read_json(data/"meta.json")
    report=dict(config=cfg,git=capture(["git","rev-parse","HEAD"]),
                dataset_hashes={n:sha256(data/n) for n in ("meta.json","train.bin","val.bin")},
                runs=[])
    if not a.skip_hardware:
        try: report["hardware"]=hardware(cfg,meta["vocab_size"])
        except Exception as e: report["hardware"]=dict(status="error",reason=str(e))
    write_json(out/"report.json",report)
    if a.hardware_only: return 0
    import random
    for repeat in range(a.repeats):
        variants=[None,"bf16_residual","explicit_norm","combined"]
        random.Random(12345+repeat).shuffle(variants)
        for variant in variants:
            name=variant or "control"
            d=out/f"{name}-{repeat}"
            d.mkdir()
            case=Case(name,None,cfg["batch_size"],cfg["grad_accum"],sync="window",compile_mode="default")
            req=dict(case=asdict(case),config=cfg,device="cuda",steps=a.steps,warmup=a.warmup,
                     window=20,gpu_data_max_mib=256,result=str(d/"result.json"),
                     profile=repeat==0,variant=variant)
            write_json(d/"request.json",req)
            status,rc,elapsed=launch(d/"request.json",d/"worker.log",a.timeout,d/"cache")
            r=read_json(req["result"]) if Path(req["result"]).exists() else dict(status="error",reason=f"exit {rc}")
            if status=="timeout": r=dict(status="timeout")
            elif rc and r["status"]=="ok": r=dict(status="error",reason=f"exit {rc}")
            r.update(name=name,repeat=repeat,process_seconds=elapsed)
            if (d/"trace.json").exists(): r["trace"]=trace_summary(d/"trace.json")
            report["runs"].append(r)
            write_json(out/"report.json",report)
            print(name,repeat,r["status"],r.get("tokens_per_second"),flush=True)
    return 0 if any(r["status"]=="ok" and r["name"]=="control" for r in report["runs"]) else 1


if __name__=="__main__":
    raise SystemExit(main())
