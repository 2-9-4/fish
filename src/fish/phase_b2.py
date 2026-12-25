"""B2: equal-token batch, schedule, and regularization experiments."""
import argparse
from dataclasses import asdict
from pathlib import Path
import math
import random
import statistics
from .bench import Case, launch, read_json, write_json, sha256, capture

CASES = {
    "adamw": {"optimizer": {}},
    "adamw_double": {"optimizer": {"adam_factor": 2.}},
    "muon": {},
    "hybrid": {"optimizer": {"muon_lr": .01, "switch_fraction": 300/720}},
    **{f"batch{b}": {"batch": b} for b in (16,32,128)},
    "warmup10": {"warmup_fraction": 10/720},
    "warmup25": {"warmup_fraction": 25/720},
    "wsd": {"optimizer": {"muon_lr": .005, "schedule": "wsd"}},
    "grow": {"grow": True},
    "embedding_half": {"optimizer": {"muon_lr": .005, "embedding_factor": .5}},
    "embedding_double": {"optimizer": {"muon_lr": .005, "embedding_factor": 2.}},
    **{f"wd{n}": {"weight_decay": w} for n,w in (("0",0.),("01",.01),("03",.03),("3",.3))},
}

def wsd(cfg, i):
    if i < cfg.warmup_steps:
        return cfg.lr*(i+1)/max(1,cfg.warmup_steps)
    start=max(cfg.warmup_steps, int(.8*cfg.steps))
    progress=min(1.,max(0.,(i-start)/max(1,cfg.steps-start)))
    return cfg.min_lr+(cfg.lr-cfg.min_lr)*.5*(1+math.cos(math.pi*progress))

def plan(spec, sequences, micro):
    if spec.get("grow"):
        # Equal token thirds, not equal update thirds.
        batches=(32,64,128)
        if sequences % (3*128): raise ValueError("growth budget must divide 384 sequences")
        return [b//micro for b in batches for _ in range(sequences//(3*b))]
    b=spec.get("batch",64)
    if b%micro or sequences%b: raise ValueError("incompatible batch or budget")
    return [b//micro]*(sequences//b)

def main(argv=None, cases_registry=None):
    registry = CASES if cases_registry is None else cases_registry
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/4060-byte.json")
    p.add_argument("--data",default="data/tinystories-byte")
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--max-docs",type=int,default=100000)
    p.add_argument("--out",type=Path,default=Path("runs/phase-b2"))
    p.add_argument("--cases",default=",".join(registry))
    p.add_argument("--seeds",default="1337,1338")
    p.add_argument("--reference-steps",type=int,default=720)
    p.add_argument("--microbatch",type=int,default=16,choices=(8,16))
    p.add_argument("--precision",default="fused_all",choices=("fused_all","residual_bf16","bf16"))
    p.add_argument("--targets",default="2.2,2.0,1.8,1.6")
    p.add_argument("--timeout",type=int,default=1800)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(argv)
    cfg=read_json(a.config); cfg["data"]=a.data
    names=a.cases.split(","); seeds=list(map(int,a.seeds.split(",")))
    targets=list(map(float,a.targets.split(",")))
    if any(n not in registry for n in names) or len(set(names))!=len(names) or len(set(seeds))!=len(seeds):
        p.error("unknown or duplicate case/seed")
    if a.reference_steps<12 or a.reference_steps%6: p.error("reference steps must be a positive multiple of six, >=12")
    sequences=a.reference_steps*64
    plans={n:plan(registry[n],sequences,a.microbatch) for n in names}
    jobs=[(n,s) for n in names for s in seeds]; random.Random(1337).shuffle(jobs)
    if a.dry_run:
        for n,s in jobs: print(n,s,len(plans[n]),sum(plans[n])*a.microbatch*cfg["block_size"])
        return 0
    data=Path(a.data)
    if a.prepare and not (data/"meta.json").exists():
        from .data import prepare
        prepare("tinystories",data,"byte",a.max_docs)
    hashes={n:sha256(data/n) for n in ("meta.json","train.bin","val.bin")}
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    report=dict(config=cfg,git=capture(["git","rev-parse","HEAD"]),dataset=read_json(data/"meta.json"),
        dataset_hashes=hashes,token_budget=sequences*cfg["block_size"],specs={n:registry[n] for n in names},runs=[])
    for n,s in jobs:
        spec=registry[n]; batches=plans[n]; total=len(batches)
        # Warmup here is timing warmup, and still counts towards token budget.
        warm=min(20,max(1,total//10))
        # Approximately equal token spacing for fixed batches; growth uses update spacing.
        interval=max(1,round(20*total/a.reference_steps))
        opt=dict(spec.get("optimizer",{"muon_lr":.005}))
        if "switch_fraction" in opt: opt["switch_at"]=round(opt.pop("switch_fraction")*total)
        local=dict(cfg,seed=s,steps=total,batch_size=a.microbatch,grad_accum=batches[0],
                   warmup_steps=min(total-1, spec.get("warmup_steps", round(total*spec.get("warmup_fraction",50/720)))))
        local.update(spec.get("architecture", {}))
        if "weight_decay" in spec: local["weight_decay"]=spec["weight_decay"]
        name=f"{n}-s{s}"; d=out/name; d.mkdir()
        case=Case(name,None,a.microbatch,batches[0],sync="window",compile_mode="default")
        req=dict(case=asdict(case),config=local,device="cuda",steps=total-warm,warmup=warm,
                 window=interval,eval_every=interval,eval_batch_size=16,batch_plan=batches,
                 gpu_data_max_mib=256,result=str(d/"result.json"),profile=False,
                 variant="a5:"+a.precision,optimizer=opt)
        if "eval_loops" in spec: req["eval_loops"] = spec["eval_loops"]
        write_json(d/"request.json",req)
        status,rc,elapsed=launch(d/"request.json",d/"worker.log",a.timeout,d/"cache")
        r=read_json(req["result"]) if Path(req["result"]).exists() else dict(status="error",reason=f"exit {rc}")
        if status=="timeout": r=dict(status="timeout")
        elif rc and r["status"]=="ok": r=dict(status="error",reason=f"exit {rc}")
        r.update(name=name,experiment=n,seed=s,process_seconds=elapsed,config=local,optimizer=opt)
        if r["status"]=="ok":
            if r["total_training_tokens"]!=report["token_budget"]: raise RuntimeError("token accounting mismatch")
            points=r["convergence"]; best=min(points,key=lambda q:q["val_loss"])
            r["best"]=best
            r["time_to_target"]={str(t):next((q for q in points if q["val_loss"]<=t),None) for t in targets}
            print(f"[PASS] {name}: {r['tokens_per_second']:,.0f} tok/s | best {best['val_loss']:.4f} | final {r['val_loss']:.4f}",flush=True)
        else: print(f"[FAIL] {name}: {r.get('reason',r['status'])}",flush=True)
        report["runs"].append(r); write_json(out/"report.json",report)
    summary=[]
    for n in names:
        good=[r for r in report["runs"] if r["experiment"]==n and r["status"]=="ok"]
        if not good: continue
        row=dict(experiment=n,completed=len(good),throughput=statistics.mean(r["tokens_per_second"] for r in good),
                 parameters=good[0]["parameters"],effective_layers=good[0]["effective_layers"],
                 best_loss=statistics.mean(r["best"]["val_loss"] for r in good),final_loss=statistics.mean(r["val_loss"] for r in good),targets={})
        for t in targets:
            hits=[r["time_to_target"][str(t)] for r in good if r["time_to_target"][str(t)] is not None]
            row["targets"][str(t)]=dict(reached=len(hits),mean_tokens=statistics.mean(q["tokens"] for q in hits) if hits else None,mean_wall_seconds=statistics.mean(q["wall_seconds"] for q in hits) if hits else None)
        summary.append(row)
        print(f"{n:20s} {row['throughput']:9.0f} tok/s | best {row['best_loss']:.4f} | final {row['final_loss']:.4f}")
    report["summary"]=summary; write_json(out/"report.json",report)
    passed=sum(r["status"]=="ok" for r in report["runs"])
    print(f"TRAINING: {passed}/{len(jobs)} passed")
    return int(passed!=len(jobs))

if __name__=="__main__":
    raise SystemExit(main())
