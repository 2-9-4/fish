"""Targeted optimizer sweep; default FP8, two seeds, matched schedule horizon."""
import math
import sys
from .phase_b1 import main as run

CASES = {
    "adamw": {},
    "adamw_double": {"adam_factor": 2.},
    "muon_lr01": {"muon_lr": .01},
    "muon_lr0025": {"muon_lr": .0025},
    "muon_lr005": {"muon_lr": .005},
    "muon_lr0075": {"muon_lr": .0075},
    "muon_lr01_m90": {"muon_lr": .01, "momentum": .90},
    "muon_lr01_m85": {"muon_lr": .01, "momentum": .85},
    "muon_early_decay": {"muon_lr": .01, "decay_end": 300},
    "muon_independent": {"muon_lr": .01, "muon_floor": .01},
    **{f"switch_{s}": {"muon_lr": .01, "switch_at": s} for s in (100,200,300)},
}

def group_lr(group, cfg, i, base):
    if "muon_peak" not in group or not ("decay_end" in group or "muon_floor" in group):
        return base * group.get("lr_factor", 1.)
    peak = group["muon_peak"]
    if i < cfg.warmup_steps:
        return peak * (i+1)/cfg.warmup_steps
    end = group.get("decay_end", cfg.steps)
    floor = group.get("muon_floor", cfg.min_lr/cfg.lr)
    progress = min(1., max(0., (i-cfg.warmup_steps)/max(1,end-cfg.warmup_steps)))
    return peak*(floor+(1-floor)*.5*(1+math.cos(math.pi*progress)))

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    defaults={"--out":"runs/phase-b11","--precisions":"fused_all"}
    for k,v in defaults.items():
        if not any(x==k or x.startswith(k+"=") for x in args): args.extend([k,v])
    if "--match-horizon" not in args: args.append("--match-horizon")
    return run(args,cases_registry=CASES)

if __name__=="__main__":
    raise SystemExit(main())
