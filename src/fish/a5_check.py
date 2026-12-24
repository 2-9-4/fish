"""Run before A5 training: python -m fish.a5_check."""
import torch
from .phase_a4 import FP8Linear
from .phase_a5 import ReuseLinear, scale_for, cast

def candidate(x,w,reuse,e5):
    b=w.detach().to(torch.bfloat16)
    s=scale_for(b,torch.float8_e4m3fn)
    q=cast(b,s,torch.float8_e4m3fn)
    return ReuseLinear.apply(x,w,q,q.T.contiguous(),s,reuse,e5)

def main():
    torch.manual_seed(1337)
    failures=0
    for m,k,n in [(4096,384,1152),(4096,384,1536),(4096,1536,384),(4096,384,384)]:
        x=torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
        w=torch.randn(n,k,device="cuda")*.02
        g=torch.randn(m,n,device="cuda",dtype=torch.bfloat16)*1e-4
        def run(fn):
            a=x.detach().requires_grad_()
            b=w.detach().requires_grad_()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                y=fn(a,b)
            dx,dw=torch.autograd.grad(y,(a,b),g)
            return y.detach(),dx.detach(),dw.detach()
        ref=run(lambda a,b: FP8Linear.apply(a,b,True,True))
        for reuse,e5 in [(False,False),(True,False),(False,True),(True,True)]:
            for compiled in (False,True):
                try:
                    fn=lambda a,b: candidate(a,b,reuse,e5)
                    if compiled:
                        torch._dynamo.reset()
                        fn=torch.compile(fn,fullgraph=True)
                    out=run(fn)
                    stats=[]
                    for label,r,v in zip(("y","dx","dw"),ref,out):
                        finite=bool(v.isfinite().all())
                        err=float((v.float()-r.float()).norm()/r.float().norm().clamp_min(1e-12))
                        stats.append((label,finite,err))
                        if not finite or err>(.25 if e5 else .02): failures+=1
                    print((m,k,n),reuse,e5,compiled,stats,flush=True)
                except Exception as exc:
                    failures+=1
                    print((m,k,n),reuse,e5,compiled,type(exc).__name__,str(exc),flush=True)
    return int(failures>0)

if __name__=="__main__":
    raise SystemExit(main())
