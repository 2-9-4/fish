"""Phase A: isolated, repeatable hardware throughput comparisons.

No third-party imports here: listing cases, dry runs and report generation work
without importing CUDA or PyTorch. Actual training runs in fresh subprocesses.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import signal
import statistics
import subprocess
import sys
import time


@dataclass(frozen=True)
class Case:
    name: str
    parent: str | None
    batch_size: int
    grad_accum: int
    sync: str = "microbatch"  # microbatch+step, step only, or window only
    resident: bool = False
    compile_mode: str | None = None
    fused_adam: bool = True
    attention: str = "auto"

    @property
    def effective_batch(self):
        return self.batch_size * self.grad_accum


def build_cases(batch_size: int, grad_accum: int) -> list[Case]:
    """Incremental ablations; every case keeps the same effective batch."""
    if batch_size < 1 or grad_accum < 1:
        raise ValueError("batch size and accumulation must be positive")
    base = Case("baseline", None, batch_size, grad_accum)
    step = replace(base, name="async_loss", parent=base.name, sync="step")
    window = replace(step, name="async_steps", parent=step.name, sync="window")
    cases = [base, step, window,
             replace(window, name="gpu_data", parent=window.name, resident=True),
             replace(window, name="adam_foreach", parent=window.name, fused_adam=False),
             replace(window, name="flash_attention", parent=window.name, attention="flash"),
             replace(window, name="compile", parent=window.name, compile_mode="default"),
             replace(window, name="compile_reduce_overhead", parent=window.name,
                     compile_mode="reduce-overhead")]
    effective = base.effective_batch
    for b in sorted({max(1, batch_size // 2), batch_size * 2, effective}):
        if b != batch_size and b <= effective and effective % b == 0:
            cases.append(replace(window, name=f"microbatch_{b}", parent=window.name,
                                 batch_size=b, grad_accum=effective // b))
    return cases


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def capture(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL,
                                       timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def summarize(manifest, results):
    rows = []
    repeats = manifest["repeats"]
    # Compare medians only across successful paired repeats.
    good = {(r["name"], r["repeat"]): r for r in results if r["status"] == "ok"}
    for c in manifest["cases"]:
        name = c["name"]
        runs = [r for r in results if r["name"] == name]
        ok = [r for r in runs if r["status"] == "ok"]
        med = lambda key: statistics.median(r[key] for r in ok) if ok else None
        paired = lambda parent: [
            r["tokens_per_second"] / good[(parent, r["repeat"])]["tokens_per_second"]
            for r in ok if (parent, r["repeat"]) in good]
        baseline_ratios = paired("baseline")
        parent_ratios = paired(c["parent"])
        deltas = [r["val_loss"] - good[("baseline", r["repeat"])]["val_loss"]
                  for r in ok if ("baseline", r["repeat"]) in good]
        row = dict(name=name, parent=c["parent"], completed=len(ok), expected=repeats,
                   statuses={s: sum(r["status"] == s for r in runs)
                             for s in sorted({r["status"] for r in runs})},
                   tokens_per_second=med("tokens_per_second"),
                   min_tokens_per_second=min((r["tokens_per_second"] for r in ok), default=None),
                   max_tokens_per_second=max((r["tokens_per_second"] for r in ok), default=None),
                   speedup=statistics.median(baseline_ratios) if baseline_ratios else None,
                   parent_speedup=statistics.median(parent_ratios) if parent_ratios else None,
                   paired_baseline_repeats=len(baseline_ratios),
                   paired_parent_repeats=len(parent_ratios),
                   peak_allocated_gib=max((r["peak_allocated_gib"] for r in ok), default=None),
                   peak_reserved_gib=max((r["peak_reserved_gib"] for r in ok), default=None),
                   first_step_seconds=med("first_step_seconds"),
                   warmup_seconds=med("warmup_seconds"),
                   process_seconds=med("process_seconds"),
                   val_loss=med("val_loss"),
                   max_abs_val_delta=max(map(abs, deltas), default=None))
        rows.append(row)
    return rows


def render_report(out, manifest, results):
    rows = summarize(manifest, results)
    write_json(out / "report.json", {"manifest": manifest, "summary": rows, "runs": results})
    def fmt(value, spec=".2f"):
        return "—" if value is None else format(value, spec)
    lines = ["# Fish Phase A throughput benchmark", "",
             f"Config: `{manifest['config_path']}`, device: `{manifest['device']}`, "
             f"{manifest['warmup']} warmup + {manifest['steps']} timed optimizer steps per run.",
             f"Same effective batch: {manifest['effective_batch']} sequences; "
             f"{manifest['tokens_per_step']:,} tokens/step. "
             f"Repeats: {manifest['repeats']}.", "",
             "| Case | OK | Tokens/s | vs baseline | vs parent | Alloc GiB | Reserve GiB | First step s | Warmup s | Val loss | Max abs Δval |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| " + " | ".join([
            r["name"], f"{r['completed']}/{r['expected']}", fmt(r["tokens_per_second"], ",.0f"),
            fmt(r["speedup"]), fmt(r["parent_speedup"]), fmt(r["peak_allocated_gib"]),
            fmt(r["peak_reserved_gib"]), fmt(r["first_step_seconds"]), fmt(r["warmup_seconds"]),
            fmt(r["val_loss"], ".4f"), fmt(r["max_abs_val_delta"], ".4f")]) + " |")
    lines += ["", "Speedups are medians of paired successful repeats, not ratios of unrelated runs.",
              "Timing excludes setup, warmup and validation; first step includes lazy compilation/capture.",
              "Peak memory includes warmup and measured training, not validation.",
              "Validation is a numerical sanity check, not a converged quality benchmark.",
              "Investigate a loss difference above ~0.05 nats before promoting a case (heuristic).",
              "A compile/capture request is not proof that CUDA graphs or specific fusions were used.",
              "", "## Failures / skips", ""]
    failed = [r for r in results if r["status"] != "ok"]
    lines += [f"- {r['name']} repeat {r['repeat']}: {r['status']} — {r.get('reason', '')} "
              f"(`{r['log']}`)" for r in failed] or ["None recorded."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return rows


def launch(request_path, log_path, timeout, compile_cache=None):
    env = os.environ.copy()
    if compile_cache:
        # Isolate disk caches so that another case cannot inherit its compilation.
        env["TORCHINDUCTOR_CACHE_DIR"] = str(compile_cache / "inductor")
        env["TRITON_CACHE_DIR"] = str(compile_cache / "triton")
    cmd = [sys.executable, "-m", "fish.bench_worker", str(request_path)]
    start = time.perf_counter()
    with log_path.open("w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                             start_new_session=os.name == "posix")
        try:
            rc = p.wait(timeout=timeout)
            status = "exited"
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name == "posix":
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                p.kill()
            p.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            rc, status = None, "timeout"
    return status, rc, time.perf_counter() - start


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/4060-byte.json"))
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/phase-a"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--cases", help="comma-separated case names; default all")
    p.add_argument("--no-compile", action="store_true", help="omit slow compile cases")
    p.add_argument("--steps", type=int, default=60, help="timed optimizer steps per case")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--window", type=int, default=10, help="steps per timed synchronization window")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timeout", type=int, default=900, help="seconds per subprocess, including compile")
    p.add_argument("--gpu-data-max-mib", type=int, default=256)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args(argv)
    cfg = read_json(args.config)
    if args.data:
        cfg["data"] = str(args.data)
    if cfg.get("mixed_loops", False):
        p.error("Phase A requires fixed recurrence depth")
    if cfg.get("dropout", 0) != 0:
        p.error("Phase A requires zero dropout for matched microbatches")
    cases = build_cases(cfg.get("batch_size", 8), cfg.get("grad_accum", 2))
    if args.list:
        for c in cases:
            print(f"{c.name:25} {c.batch_size} x {c.grad_accum}  parent={c.parent}")
        return 0
    if args.cases:
        names = set(args.cases.split(","))
        unknown = names - {c.name for c in cases}
        if unknown:
            p.error(f"unknown cases: {sorted(unknown)}; use --list")
        # Include the complete control chain so relative results remain interpretable.
        names.add("baseline")
        parents = {c.name: c.parent for c in cases}
        for name in list(names):
            parent = parents[name]
            while parent is not None:
                names.add(parent)
                parent = parents[parent]
        cases = [c for c in cases if c.name in names]
    if args.no_compile:
        cases = [c for c in cases if not c.compile_mode]
    if min(args.steps, args.warmup, args.window, args.repeats, args.timeout, args.gpu_data_max_mib) < 1:
        p.error("numeric options must be positive")
    if args.warmup + args.steps > cfg.get("steps", 250):
        p.error("warmup + steps exceeds config training schedule horizon; increase config steps")
    order = []
    for repeat in range(args.repeats):
        shuffled = list(cases)
        random.Random(12345 + repeat).shuffle(shuffled)
        order.extend((repeat, c) for c in shuffled)
    manifest = dict(schema=1, config_path=str(args.config), config=cfg, device=args.device,
                    cases=[asdict(c) for c in cases], repeats=args.repeats, steps=args.steps,
                    warmup=args.warmup, window=args.window, timeout=args.timeout,
                    gpu_data_max_mib=args.gpu_data_max_mib,
                    effective_batch=cases[0].effective_batch,
                    tokens_per_step=cases[0].effective_batch * cfg.get("block_size", 128),
                    order=[{"repeat": r, "name": c.name} for r, c in order],
                    git_commit=capture(["git", "rev-parse", "HEAD"]),
                    git_dirty=capture(["git", "status", "--porcelain"]),
                    platform=platform.platform(), cpu_count=os.cpu_count(),
                    python=sys.version, gpu_driver=capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"]))
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    data = Path(cfg.get("data", "data/tinyshakespeare"))
    manifest["dataset_hashes"] = {n: sha256(data / n) for n in ("meta.json", "train.bin", "val.bin")}
    manifest["dataset_meta"] = read_json(data / "meta.json")
    out = args.out.resolve()
    if out.exists():
        p.error(f"output exists: {out}; choose a new --out to preserve earlier measurements")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", manifest)
    results = []
    for idx, (repeat, case) in enumerate(order, 1):
        directory = out / f"{case.name}-{repeat}"
        directory.mkdir()
        request = dict(case=asdict(case), config=cfg, device=args.device, steps=args.steps,
                       warmup=args.warmup, window=args.window, gpu_data_max_mib=args.gpu_data_max_mib,
                       result=str(directory / "result.json"))
        write_json(directory / "request.json", request)
        log = directory / "worker.log"
        print(f"[{idx}/{len(order)}] {case.name} repeat {repeat}", flush=True)
        before = capture(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used", "--format=csv"])
        status, rc, elapsed = launch(directory / "request.json", log, args.timeout,
                                     directory / "cache" if case.compile_mode else None)
        result_path = directory / "result.json"
        if status == "timeout":
            record = {"status": "timeout", "reason": f"exceeded {args.timeout}s"}
        elif result_path.exists():
            record = read_json(result_path)
            if rc != 0 and record["status"] == "ok":
                record = {"status": "error", "reason": f"worker exited {rc} after result"}
        else:
            record = {"status": "error", "reason": f"worker exited {rc} without result"}
        record.update(name=case.name, repeat=repeat, process_seconds=elapsed,
                      log=str(log.relative_to(out)), exit_code=rc, gpu_before=before,
                      gpu_after=capture(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used", "--format=csv"]))
        results.append(record)
        print(f"  {record['status']}" + (f": {record['tokens_per_second']:,.0f} tok/s"
              if record["status"] == "ok" else f": {record.get('reason', '')}"), flush=True)
        render_report(out, manifest, results)
    print(f"Report: {out / 'report.md'}\nRaw results: {out / 'report.json'}")
    return 0 if any(r["name"] == "baseline" and r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
