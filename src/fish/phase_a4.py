"""Phase A4: independently ablate FP8 forward/backward and residual precision."""
import argparse
from dataclasses import asdict
from pathlib import Path
import random
import statistics
import torch
from torch import nn
from torch.nn import functional as F
from .bench import Case, launch, read_json, write_json, sha256, capture
from .phase_a3 import trace_summary
from .model import RMSNorm


def quantize(x):
    # Tensorwise dynamic scaling; keep reductions and scales in FP32.
    z = x.float()
    scale = (z.abs().amax() / 448.0).clamp_min(1e-12)
    return (z / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def fp8_mm(a, b):
    # Logical a @ b; enforce row-major A and column-major B.
    qa, sa = quantize(a.contiguous())
    qb, sb = quantize(b.T.contiguous())
    return torch._scaled_mm(qa, qb.T, scale_a=sa, scale_b=sb,
                            out_dtype=torch.bfloat16)


class FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, forward_fp8, backward_fp8):
        x = x.to(torch.bfloat16)
        w = w.to(torch.bfloat16)
        a = x.reshape(-1, x.shape[-1])
        ctx.save_for_backward(a, w)
        ctx.shape = x.shape
        ctx.backward_fp8 = backward_fp8
        y = fp8_mm(a, w.T) if forward_fp8 else a @ w.T
        return y.reshape(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy):
        a, w = ctx.saved_tensors
        g = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16)
        if ctx.backward_fp8:
            dx = fp8_mm(g, w)
            dw = fp8_mm(g.T, a)
        else:
            dx = g @ w
            dw = g.T @ a
        return dx.reshape(ctx.shape), dw, None, None


def configure_model(model, variant):
    residual = variant.startswith("residual")
    mode = variant.removeprefix("residual_") if residual else variant
    if mode not in ("bf16", "fp8_forward", "fp8_backward", "fp8_full"):
        raise ValueError(variant)
    if residual:
        import types
        for embedding in (model.token, model.pos):
            embedding.register_forward_hook(lambda m, a, y: y.to(torch.bfloat16))
        def norm(self, x):
            z = x.float()
            return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) +
                                    torch.finfo(torch.float32).eps) * self.weight).to(x.dtype)
        for m in model.modules():
            if isinstance(m, RMSNorm):
                m.forward = types.MethodType(norm, m)
    if mode != "bf16":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
            raise RuntimeError("FP8 requires CUDA capability >= 8.9")
        import types
        fwd = mode in ("fp8_forward", "fp8_full")
        bwd = mode in ("fp8_backward", "fp8_full")
        def linear(self, x):
            return FP8Linear.apply(x, self.weight, fwd, bwd)
        for m in model.modules():
            # Keep tied output head in BF16; vocabulary may not be aligned.
            if isinstance(m, nn.Linear) and m is not model.lm_head:
                if m.in_features % 16 or m.out_features % 16:
                    raise ValueError("FP8 linear dimensions must be multiples of 16")
                m.forward = types.MethodType(linear, m)


def matrix(batches, variants, effective):
    return [(b,v) for b in batches for v in variants if effective % b == 0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/4060-byte.json")
    p.add_argument("--out", type=Path, default=Path("runs/phase-a4"))
    p.add_argument("--batches", default="8,16,32,64")
    p.add_argument("--variants", default="bf16,residual_bf16,fp8_forward,fp8_backward,fp8_full,residual_fp8_full")
    p.add_argument("--seeds", default="1337,1338")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--phase", choices=["a4","a5"], default="a4")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--targets", default="2.0,1.8,1.6,1.4")
    a = p.parse_args(argv)
    targets = [float(x) for x in a.targets.split(",")]
    if a.eval_every < 0 or (a.eval_every and a.eval_every % 20):
        p.error("eval interval must be a nonnegative multiple of 20")
    cfg = read_json(a.config)
    batches = [int(x) for x in a.batches.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    variants = a.variants.split(",")
    effective = cfg["batch_size"] * cfg["grad_accum"]
    if min(batches+[a.steps,a.warmup,a.timeout]) < 1 or any(effective%b for b in batches):
        p.error("positive sizes and batches dividing effective batch required")
    if a.steps+a.warmup+(0 if a.no_profile else 2) > cfg["steps"]:
        p.error("increase config steps or reduce benchmark steps")
    if len(set(batches))!=len(batches) or len(set(seeds))!=len(seeds) or len(set(variants))!=len(variants):
        p.error("duplicate cases")
    cases = matrix(batches,variants,effective)
    if a.dry_run:
        print(cases)
        return 0
    out = a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    data = Path(cfg["data"])
    report = dict(config=cfg, git=capture(["git","rev-parse","HEAD"]),
                  dataset_hashes={n:sha256(data/n) for n in ("meta.json","train.bin","val.bin")},
                  steps=a.steps,warmup=a.warmup,seeds=seeds,runs=[])
    for seed in seeds:
        order = cases.copy()
        random.Random(seed).shuffle(order)
        for b,v in order:
            name = f"{v}-b{b}-s{seed}"
            d = out/name
            d.mkdir()
            case = Case(name,None,b,effective//b,sync="window",compile_mode="default")
            req = dict(case=asdict(case),config=dict(cfg,seed=seed),device="cuda",
                       steps=a.steps,warmup=a.warmup,window=20,gpu_data_max_mib=256,
                       result=str(d/"result.json"),profile=not a.no_profile and seed==seeds[0] and b==16,
                       variant=a.phase+":"+v,eval_every=a.eval_every)
            write_json(d/"request.json",req)
            status,rc,elapsed = launch(d/"request.json",d/"worker.log",a.timeout,d/"cache")
            r = read_json(req["result"]) if Path(req["result"]).exists() else dict(status="error",reason=f"exit {rc}")
            if status=="timeout": r=dict(status="timeout")
            elif rc and r["status"]=="ok": r=dict(status="error",reason=f"exit {rc}")
            r.update(name=name,variant=v,batch=b,seed=seed,process_seconds=elapsed)
            if (d/"trace.json").exists():
                try: r["trace"]=trace_summary(d/"trace.json")
                except Exception as e: r["trace_error"]=str(e)
            r["time_to_target"] = {str(t):next((p for p in r.get("convergence",[]) if p["val_loss"]<=t),None) for t in targets}
            report["runs"].append(r)
            report["summary"]=[]
            for mb,var in cases:
                good=[x for x in report["runs"] if x["batch"]==mb and x["variant"]==var and x["status"]=="ok"]
                if good:
                    pairs=[]
                    for x in good:
                        control=next((c for c in report["runs"] if c["batch"]==mb and c["seed"]==x["seed"] and c["variant"]=="bf16" and c["status"]=="ok"),None)
                        if control: pairs.append((x["tokens_per_second"]/control["tokens_per_second"],x["val_loss"]-control["val_loss"]))
                    report["summary"].append(dict(batch=mb,variant=var,completed=len(good),
                        tokens_per_second=statistics.median(x["tokens_per_second"] for x in good),
                        val_loss=statistics.mean(x["val_loss"] for x in good),
                        paired_speedup=statistics.median(x[0] for x in pairs) if pairs else None,
                        paired_val_delta=statistics.mean(x[1] for x in pairs) if pairs else None))
            write_json(out/"report.json",report)
            print(name,r["status"],r.get("tokens_per_second"),flush=True)
    return 0 if any(r["status"]=="ok" and r["variant"]=="bf16" for r in report["runs"]) else 1


if __name__=="__main__":
    raise SystemExit(main())
