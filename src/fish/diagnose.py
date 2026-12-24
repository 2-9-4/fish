"""Phase A2: matched throughput sweeps and separate profiling passes."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from .bench import Case, read_json, write_json, launch, capture, sha256


def matrix(cfg, compile_enabled=True):
    effective = cfg.get("batch_size", 8) * cfg.get("grad_accum", 2)
    seq = cfg.get("block_size", 128)
    width = cfg.get("dim", 384)
    heads = cfg.get("n_heads", 6)
    modes = [None, "default"] if compile_enabled else [None]
    rows = []
    def add(group, b, config, mode, profile=False):
        total = config["batch_size"] * config["grad_accum"]
        if total % b:
            return
        name = f"{group}-b{b}-s{config['block_size']}-d{config['dim']}-{mode or 'eager'}"
        case = Case(name, None, b, total // b, sync="window", compile_mode=mode)
        rows.append(dict(case=asdict(case), config=config, profile=profile, group=group))
    cfg = dict(cfg, batch_size=cfg.get("batch_size", 8), grad_accum=cfg.get("grad_accum", 2),
               block_size=seq, dim=width)
    for mode in modes:
        for b in sorted({1, 2, 4, 8, 16, 32, 64, cfg["batch_size"]}):
            if b <= effective:
                add("batch", b, cfg, mode, b in (8, cfg["batch_size"]))
        for length in sorted({seq // 2, seq * 2}):
            if length < 1 or effective * seq % length:
                continue
            total = effective * seq // length
            c = dict(cfg, block_size=length, batch_size=total, grad_accum=1)
            add("sequence", min(8, total), c, mode)
        for d in sorted({width // 2, width * 2}):
            if d > 0 and d % heads == 0:
                add("width", cfg["batch_size"], dict(cfg, dim=d), mode)
    if compile_enabled:
        for b in sorted({cfg["batch_size"], effective}):
            add("graph", b, cfg, "reduce-overhead")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/4060-byte.json")
    p.add_argument("--out", type=Path, default=Path("runs/phase-a2"))
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--groups", default="batch,sequence,width,graph")
    a = p.parse_args(argv)
    cfg = read_json(a.config)
    if min(a.steps,a.warmup,a.repeats,a.timeout) < 1 or a.steps+a.warmup+2 > cfg.get("steps",250):
        p.error("invalid step budget")
    groups = set(a.groups.split(","))
    if groups - {"batch","sequence","width","graph"}:
        p.error("unknown group")
    rows = [r for r in matrix(cfg, not a.no_compile) if r["group"] in groups]
    if not rows:
        p.error("no cases selected")
    if a.dry_run:
        import json
        print(json.dumps(rows, indent=2))
        return 0
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = Path(cfg.get("data","data/tinyshakespeare"))
    manifest = dict(config=cfg, cases=rows, steps=a.steps, warmup=a.warmup,
                    repeats=a.repeats, git=capture(["git","rev-parse","HEAD"]),
                    dataset_hashes={n:sha256(data/n) for n in ("meta.json","train.bin","val.bin")})
    runs = []
    def save():
        summary = []
        for row in rows:
            name = row["case"]["name"]
            good = [r for r in runs if r["name"] == name and r["status"] == "ok"]
            summary.append(dict(name=name, completed=len(good),
                                tokens_per_second=statistics.median(r["tokens_per_second"] for r in good) if good else None))
        write_json(out/"report.json",dict(manifest=manifest,runs=runs,summary=summary))
    for repeat in range(a.repeats):
        order = list(rows)
        random.Random(12345+repeat).shuffle(order)
        for row in order:
            name = row["case"]["name"]
            directory = out/f"{name}-{repeat}"
            directory.mkdir()
            req = dict(row, device="cuda", steps=a.steps, warmup=a.warmup, window=10,
                       gpu_data_max_mib=256, result=str(directory/"result.json"),
                       profile=row["profile"] and not a.no_profile and repeat == 0)
            path = directory/"request.json"
            write_json(path,req)
            print(name,repeat,flush=True)
            status,rc,elapsed = launch(path,directory/"worker.log",a.timeout,
                                       directory/"cache" if row["case"]["compile_mode"] else None)
            result = read_json(req["result"]) if Path(req["result"]).exists() else dict(status="error",reason=f"exit {rc}")
            if status == "timeout":
                result = dict(status="timeout")
            elif rc and result["status"] == "ok":
                result = dict(status="error",reason=f"exit {rc}")
            result.update(name=name,repeat=repeat,process_seconds=elapsed)
            runs.append(result)
            save()
    print(out/"report.json")
    return 0 if any(r["status"]=="ok" for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
