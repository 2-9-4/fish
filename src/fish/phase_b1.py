"""Phase B1: matched optimizer convergence experiments."""
import argparse
from dataclasses import asdict
from pathlib import Path
import random
import statistics
from .bench import Case, launch, read_json, write_json, sha256, capture

# Muon LR is independent of the AdamW LR; both follow the same schedule multiplier.
CASES = {
    "adamw": {},
    "adamw_half": {"adam_factor": .5},
    "adamw_double": {"adam_factor": 2.},
    "muon": {"muon_lr": .02},
    "muon_no_nesterov": {"muon_lr": .02, "nesterov": False},
    "muon_ns3": {"muon_lr": .02, "ns_steps": 3},
    "muon_ns7": {"muon_lr": .02, "ns_steps": 7},
    "muon_lr01": {"muon_lr": .01},
    "muon_lr04": {"muon_lr": .04},
    "muon_m90": {"muon_lr": .02, "momentum": .90},
    "muon_m99": {"muon_lr": .02, "momentum": .99},
}

class Optimizers:
    def __init__(self, optimizers):
        self.optimizers = optimizers
        self.param_groups = [g for o in optimizers for g in o.param_groups]
    def zero_grad(self, **kwargs):
        for o in self.optimizers: o.zero_grad(**kwargs)
    def step(self):
        for o in self.optimizers: o.step()
    def prepare(self, i, cfg):
        from .train import lr_schedule
        from .phase_b11 import group_lr
        if hasattr(self, "switch_at") and i >= self.switch_at and self.replacement is not None:
            self.optimizers[-1] = self.replacement
            self.param_groups = [g for o in self.optimizers for g in o.param_groups]
            self.replacement = None
        base = lr_schedule(cfg,i)
        if getattr(self, "schedule", None) == "wsd":
            from .phase_b2 import wsd
            base = wsd(cfg,i)
        for g in self.param_groups:
            g["lr"] = group_lr(g, cfg, i, base)

def build_optimizer(model, cfg, spec, opt_kwargs):
    import torch
    from torch import nn
    factor = spec.get("adam_factor", 1.)
    matrices = []
    if "muon_lr" in spec:
        matrices = [m.weight for m in model.modules()
                    if isinstance(m, nn.Linear) and m is not model.lm_head
                    and m.weight.requires_grad and m.weight.ndim == 2]
        matrices = list({id(p):p for p in matrices}.values())
    ids = {id(p) for p in matrices}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    embedding_factor = spec.get("embedding_factor", 1.)
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    groups = [{"params": other, "lr_factor": factor}]
    if embedding_factor != 1.:
        groups = [{"params": [p for p in other if id(p) not in embeddings], "lr_factor": factor},
                  {"params": [p for p in other if id(p) in embeddings], "lr_factor": factor*embedding_factor}]
    opts = [torch.optim.AdamW(groups, lr=cfg.lr*factor,
                             weight_decay=cfg.weight_decay, **opt_kwargs)]
    for g in opts[0].param_groups: g["lr"] = cfg.lr*g["lr_factor"]
    if matrices:
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("This PyTorch build lacks torch.optim.Muon")
        mu = torch.optim.Muon(matrices, lr=spec["muon_lr"],
            weight_decay=cfg.weight_decay, momentum=spec.get("momentum", .95),
            nesterov=spec.get("nesterov", True), ns_steps=spec.get("ns_steps", 5),
            adjust_lr_fn="match_rms_adamw")
        for g in mu.param_groups: g["lr_factor"] = spec["muon_lr"]/cfg.lr
        opts.append(mu)
    result = Optimizers(opts)
    result.schedule = spec.get("schedule")
    if matrices:
        for g in mu.param_groups:
            g["muon_peak"] = spec["muon_lr"]
            if "decay_end" in spec: g["decay_end"] = spec["decay_end"]
            if "muon_floor" in spec: g["muon_floor"] = spec["muon_floor"]
        if "switch_at" in spec:
            result.switch_at = spec["switch_at"]
            result.replacement = torch.optim.AdamW(matrices, lr=cfg.lr, weight_decay=cfg.weight_decay, **opt_kwargs)
    return result

def main(argv=None, cases_registry=None):
    registry = CASES if cases_registry is None else cases_registry
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/4060-byte.json")
    p.add_argument("--out",type=Path,default=Path("runs/phase-b1"))
    p.add_argument("--cases",default=",".join(registry))
    p.add_argument("--precisions",default="fused_all,residual_bf16")
    p.add_argument("--seeds",default="1337,1338")
    p.add_argument("--steps",type=int,default=700)
    p.add_argument("--warmup",type=int,default=20)
    p.add_argument("--timeout",type=int,default=1200)
    p.add_argument("--profile",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--match-horizon",action="store_true")
    p.add_argument("--data",default=None)
    a=p.parse_args(argv)
    cfg=read_json(a.config)
    if a.data: cfg["data"]=a.data
    if a.match_horizon: cfg["steps"]=a.steps+a.warmup+2*int(a.profile)
    names=a.cases.split(","); precisions=a.precisions.split(",")
    seeds=list(map(int,a.seeds.split(",")))
    effective=cfg["batch_size"]*cfg["grad_accum"]
    if any(n not in registry for n in names) or any(v not in ("fused_all","residual_bf16","residual_fp8_full","bf16") for v in precisions):
        p.error("unknown case or precision")
    if min(a.steps,a.warmup,a.timeout)<1 or a.steps+a.warmup+2*int(a.profile)>cfg["steps"]:
        p.error("invalid step budget")
    cases=[(n,v,s,32 if v=="residual_bf16" else 16) for s in seeds for v in precisions for n in names]
    if len(set(cases))!=len(cases) or any(effective%b for _,_,_,b in cases):
        p.error("duplicate cases or incompatible effective batch")
    random.Random(1337).shuffle(cases)
    if a.dry_run:
        for c in cases: print(c)
        return 0
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    data=Path(cfg["data"])
    targets=(2.2,2.,1.8,1.6)
    report=dict(config=cfg,git=capture(["git","rev-parse","HEAD"]),
        dataset_hashes={n:sha256(data/n) for n in ("meta.json","train.bin","val.bin")},
        steps=a.steps,warmup=a.warmup,optimizer_specs={n:registry[n] for n in names},runs=[])
    for n,v,s,b in cases:
        name=f"{n}-{v}-s{s}"; d=out/name; d.mkdir()
        case=Case(name,None,b,effective//b,sync="window",compile_mode="default")
        req=dict(case=asdict(case),config=dict(cfg,seed=s),device="cuda",
            steps=a.steps,warmup=a.warmup,window=20,gpu_data_max_mib=256,
            result=str(d/"result.json"),profile=a.profile,variant="a5:"+v,
            eval_every=20,optimizer=registry[n])
        write_json(d/"request.json",req)
        status,rc,elapsed=launch(d/"request.json",d/"worker.log",a.timeout,d/"cache")
        r=read_json(req["result"]) if Path(req["result"]).exists() else dict(status="error",reason=f"exit {rc}")
        if status=="timeout": r=dict(status="timeout")
        elif rc and r["status"]=="ok": r=dict(status="error",reason=f"exit {rc}")
        r.update(name=name,optimizer_name=n,precision=v,seed=s,process_seconds=elapsed)
        if r["status"]=="ok":
            points=r["convergence"]
            r["best_val_loss"]=min(q["val_loss"] for q in points)
            r["time_to_target"]={str(t):next((dict(q,tokens=q["step"]*effective*cfg["block_size"]) for q in points if q["val_loss"]<=t),None) for t in targets}
            print(f"[PASS] {name}: {r['tokens_per_second']:,.0f} tok/s, best {r['best_val_loss']:.4f}",flush=True)
        else: print(f"[FAIL] {name}: {r.get('reason',r['status'])}",flush=True)
        report["runs"].append(r)
        write_json(out/"report.json",report)
    summary=[]
    for v in precisions:
        for n in names:
            good=[r for r in report["runs"] if r["status"]=="ok" and r["optimizer_name"]==n and r["precision"]==v]
            if not good: continue
            row=dict(optimizer=n,precision=v,completed=len(good),throughput=statistics.mean(r["tokens_per_second"] for r in good),best_loss=statistics.mean(r["best_val_loss"] for r in good),targets={})
            for t in targets:
                hits=[r["time_to_target"][str(t)] for r in good if r["time_to_target"][str(t)] is not None]
                row["targets"][str(t)]=dict(reached=len(hits),mean_wall_seconds=statistics.mean(q["wall_seconds"] for q in hits) if hits else None,mean_tokens=statistics.mean(q["tokens"] for q in hits) if hits else None)
            summary.append(row)
            hit=row["targets"]["1.6"]
            print(f"{n:20s} {v:20s} {row['throughput']:9.0f} tok/s | best {row['best_loss']:.4f} | 1.6: {hit['reached']}/{len(seeds)} reached, {hit['mean_wall_seconds']} s")
    report["summary"]=summary
    write_json(out/"report.json",report)
    passed=sum(r["status"]=="ok" for r in report["runs"])
    print(f"TRAINING: {passed}/{len(cases)} passed",flush=True)
    return int(passed!=len(cases))

if __name__=="__main__":
    raise SystemExit(main())
