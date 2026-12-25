"""Compare recurrent weight sharing at matched token budgets."""
import sys
from .phase_b2 import main as run

def spec(p,c,s,l):
    result=dict(batch=64,warmup_steps=25,weight_decay=.3,
                optimizer=dict(muon_lr=.005,embedding_factor=1.),
                architecture=dict(n_prefix=p,n_core=c,n_suffix=s,loops=l))
    if l>1:
        result["eval_loops"]=sorted({1,2,3,4,6,8,l})
    return result

CASES={
    "dense3":spec(1,1,1,1),
    "dense4":spec(1,2,1,1),
    "dense6":spec(2,2,2,1),
    "dense8":spec(2,4,2,1),
    "dense12":spec(2,8,2,1),
    "shared4_depth6":spec(1,2,1,2),
    "shared3_depth6":spec(1,1,1,4),
    "shared6_depth8":spec(2,2,2,2),
    "shared6_depth12":spec(2,2,2,4),
}

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    defaults={"--out":"runs/phase-b3","--seeds":"1337,1338,1339",
              "--reference-steps":"1440","--targets":"1.2,1.0,0.9,0.8,0.75,0.7,0.65"}
    for k,v in defaults.items():
        if not any(x==k or x.startswith(k+"=") for x in args):
            args.extend([k,v])
    return run(args,cases_registry=CASES)

if __name__=="__main__":
    raise SystemExit(main())
