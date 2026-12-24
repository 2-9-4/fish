"""Run A5.1 qualification, bandwidth and short training in order."""
import argparse
import torch
from . import a5_check, phase_a4
from .phase_a5 import cast, scale_for
from .a51_kernels import cast as fused, dual

def bandwidth(dual_ok=True):
    for shape in [(4096,384),(4096,1536),(1536,384)]:
        x=torch.randn(shape,device="cuda",dtype=torch.bfloat16)
        s=scale_for(x,torch.float8_e4m3fn)
        for name,fn in [("opaque",cast),("fused",fused),("dual",dual)]:
            if name=="dual" and not dual_ok: continue
            for _ in range(10): fn(x,s,torch.float8_e4m3fn)
            torch.cuda.synchronize()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(100): fn(x,s,torch.float8_e4m3fn)
            b.record()
            b.synchronize()
            us=a.elapsed_time(b)*10
            gb=x.numel()*(4 if name=="dual" else 3)/us/1000
            print(f"{shape} {name:8s} {us:8.2f} us {gb:8.2f} logical GB/s",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="runs/phase-a51")
    p.add_argument("--steps",default="60")
    p.add_argument("--batches",default="16")
    p.add_argument("--seeds",default="1337")
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    p_dual_ok=True
    for d in (False,True):
        print(f"QUALIFY fused dual={d}",flush=True)
        if a5_check.main(fused=True,dual=d):
            if not d:
                print("FAIL: single-output qualification failed; training not started",flush=True)
                return 1
            p_dual_ok=False
            print("SKIP: dual layout failed qualification; continuing single-output benchmarks",flush=True)
    bandwidth(p_dual_ok)
    if a.check_only: return 0
    rc=phase_a4.main(["--phase","a5","--out",a.out,"--steps",a.steps,
        "--batches",a.batches,"--seeds",a.seeds,"--eval-every","20",
        "--variants","residual_fp8_full,reuse,all,fused_reuse,fused_weight_cache,fused_delayed,fused_e5m2,fused_all"+(",dual_reuse,dual_all" if p_dual_ok else "")])
    from .bench import read_json
    from pathlib import Path
    report=read_json(Path(a.out)/"report.json")
    runs=report["runs"]
    for r in runs:
        print(f"[{'PASS' if r['status']=='ok' else 'FAIL'}] {r['name']} {r.get('tokens_per_second',0):,.0f} tok/s {r.get('reason','')}")
    passed=sum(r["status"]=="ok" for r in runs)
    print(f"TRAINING: {passed}/{len(runs)} passed",flush=True)
    return int(bool(rc) or passed!=len(runs))

if __name__=="__main__":
    raise SystemExit(main())
