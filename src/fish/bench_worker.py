"""One Phase A measurement in a fresh process; invoked by fish.bench."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import math
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

from .bench import Case, read_json, write_json
from .model import FishLM, ModelConfig
from .train import TrainConfig, TokenStream, lr_schedule


class Unsupported(RuntimeError):
    pass


class ResidentSampler:
    """Same CPU-generated random offsets as TokenStream; gather on the GPU."""

    def __init__(self, stream, device, max_mib):
        if device != "cuda":
            raise Unsupported("GPU-resident data requires CUDA")
        required = len(stream.train) * 8  # int64 indices and values
        free, _ = torch.cuda.mem_get_info()
        cap = min(max_mib * 1024**2, free // 4)
        if required > cap:
            raise Unsupported(f"GPU data requires {required / 1024**2:.1f} MiB, cap {cap / 1024**2:.1f} MiB")
        self.data = torch.from_numpy(np.asarray(stream.train, dtype=np.int64)).to(device)
        self.offsets = torch.arange(stream.block_size + 1, device=device)
        self.block_size = stream.block_size

    def sample(self, batch_size, generator):
        starts = torch.randint(0, len(self.data) - self.block_size,
                               (batch_size,), generator=generator).to(self.data.device)
        windows = self.data[starts[:, None] + self.offsets]
        return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()


def run(req):
    setup_start = time.perf_counter()
    case = Case(**req["case"])
    cfg = TrainConfig(**req["config"])
    device = req["device"]
    if device == "cuda":
        if not torch.cuda.is_available():
            raise Unsupported("CUDA unavailable; install CUDA-enabled PyTorch")
        if not torch.cuda.is_bf16_supported():
            raise Unsupported("Phase A CUDA benchmark requires BF16 support")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif case.resident or case.compile_mode or case.attention == "flash":
        raise Unsupported("case requires CUDA")
    if cfg.mixed_loops or cfg.dropout != 0:
        raise ValueError("fixed loops and zero dropout required")
    if case.effective_batch != cfg.batch_size * cfg.grad_accum:
        raise ValueError("effective batch must not change")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    stream = TokenStream(Path(cfg.data), cfg.block_size)
    mc = ModelConfig(vocab_size=stream.meta["vocab_size"], block_size=cfg.block_size,
                     dim=cfg.dim, n_heads=cfg.n_heads, n_prefix=cfg.n_prefix,
                     n_core=cfg.n_core, n_suffix=cfg.n_suffix,
                     dropout=cfg.dropout, default_loops=cfg.loops)
    model = FishLM(mc).to(device)
    refresh = lambda: None
    if req.get("variant"):
        variant = req["variant"]
        if variant.startswith("a5:"):
            from .phase_a5 import configure_model
            refresh = configure_model(model, variant[3:])
        elif variant.startswith("a4:"):
            from .phase_a4 import configure_model
            configure_model(model, variant[3:])
        else:
            from .phase_a3 import configure_model
            configure_model(model, variant)
    fused = device == "cuda" and case.fused_adam
    # Reference matches train.py; only the ablation explicitly forces foreach.
    opt_kwargs = {"fused": fused}
    if not case.fused_adam:
        opt_kwargs["foreach"] = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay, **opt_kwargs)
    if "optimizer" in req:
        from .phase_b1 import build_optimizer
        optimizer = build_optimizer(model, cfg, req["optimizer"], opt_kwargs)
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)
    resident = ResidentSampler(stream, device, req["gpu_data_max_mib"]) if case.resident else None
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    attention_context = nullcontext
    if case.attention == "flash":
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
        except ImportError as e:
            raise Unsupported("forced SDPA backend requires newer PyTorch") from e
        attention_context = lambda: sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    train_model = model
    if case.compile_mode:
        # Full graph: graph breaks or unsupported compilation become explicit errors,
        # rather than silently being benchmarked as eager execution.
        import torch._dynamo as dynamo
        dynamo.config.suppress_errors = False
        train_model = torch.compile(model, mode=case.compile_mode, fullgraph=True)
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    setup_seconds = time.perf_counter() - setup_start
    model.train()

    stable_grad = case.compile_mode == "reduce-overhead"
    if stable_grad:
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
    profiling = False
    events = []
    def mark(name):
        if profiling:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            events.append((name, e))

    batch_plan = req.get("batch_plan")
    if batch_plan is not None:
        if len(batch_plan) != req["warmup"] + req["steps"] or any(b < 1 for b in batch_plan) or req.get("profile"):
            raise ValueError("invalid batch plan")
    def accum_at(i):
        return batch_plan[i] if batch_plan is not None else case.grad_accum
    def tokens_at(i):
        return accum_at(i) * case.batch_size * cfg.block_size
    def step(i):
        accum = accum_at(i)
        mark("zero_start")
        optimizer.zero_grad(set_to_none=not stable_grad)
        mark("zero_end")
        total_loss = 0.0 if case.sync == "microbatch" else torch.zeros((), device=device)
        for _ in range(accum):
            mark("data_start")
            if resident is None:
                x, y = stream.sample("train", case.batch_size, device, rng)
            else:
                x, y = resident.sample(case.batch_size, rng)
            mark("data_end")
            mark("forward_start")
            with autocast():
                logits, loss = train_model(x, y, loops=cfg.loops)
            mark("forward_end")
            mark("backward_start")
            if case.sync == "microbatch":
                total_loss += float(loss.detach()) / accum
            else:
                # Accumulate in FP32 on device; don't call .item() in this loop.
                total_loss.add_(loss.detach().float() / accum)
            (loss / accum).backward()
            # Do not retain the output of a compiled/captured forward over the next call.
            del logits, loss
            mark("backward_end")
        mark("optimizer_start")
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if hasattr(optimizer, "prepare"):
            optimizer.prepare(i, cfg)
        else:
            for group in optimizer.param_groups:
                group["lr"] = lr_schedule(cfg, i) * group.get("lr_factor", 1.)
        optimizer.step()
        refresh()
        mark("optimizer_end")
        if case.sync in ("microbatch", "step"):
            sync()
        return total_loss

    def value(loss):
        v = float(loss)
        if not math.isfinite(v):
            raise FloatingPointError("nonfinite training or validation loss")
        return v

    def evaluate(loops=None):
        model.eval()
        eval_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 100)
        losses = []
        with torch.no_grad():
            for _ in range(cfg.eval_batches):
                x, y = stream.sample("val", req.get("eval_batch_size", cfg.batch_size), device, eval_rng)
                with autocast():
                    _, loss = model(x, y, loops=cfg.loops if loops is None else loops)
                losses.append(value(loss))
        sync()
        model.train()
        return sum(losses)/len(losses)

    convergence = []
    eval_seconds = 0.
    # Keep the attention backend selection active in backward as well as forward.
    with attention_context():
        warmup_start = time.perf_counter()
        first = step(0)
        sync()
        first_step_seconds = time.perf_counter() - warmup_start
        value(first)
        for i in range(1, req["warmup"]):
            last = step(i)
        sync()
        if req["warmup"] > 1:
            value(last)
        warmup_seconds = time.perf_counter() - warmup_start
        windows = []
        done = 0
        while done < req["steps"]:
            count = min(req["window"], req["steps"] - done)
            sync()
            t0 = time.perf_counter()
            for k in range(count):
                last = step(req["warmup"] + done + k)
            sync()  # essential: queued GPU work must finish before stopping the timer
            elapsed = time.perf_counter() - t0
            tokens = sum(tokens_at(i) for i in range(req["warmup"]+done, req["warmup"]+done+count))
            windows.append({"steps": count, "seconds": elapsed, "tokens": tokens,
                            "tokens_per_second": tokens / elapsed, "last_loss": value(last)})
            done += count
            interval = req.get("eval_every", 0)
            if interval and (done % interval == 0 or done == req["steps"]):
                t_eval = time.perf_counter()
                loss = evaluate()
                eval_seconds += time.perf_counter()-t_eval
                convergence.append(dict(step=req["warmup"]+done, val_loss=loss,
                    tokens=sum(tokens_at(i) for i in range(req["warmup"]+done)), train_loss=value(last),
                    training_seconds=warmup_seconds+sum(w["seconds"] for w in windows),
                    wall_seconds=time.perf_counter()-setup_start))
            print(f"timed step {done}/{req['steps']}: {tokens / elapsed:,.0f} tok/s", flush=True)
    allocated = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.
    reserved = torch.cuda.max_memory_reserved() / 1024**3 if device == "cuda" else 0.
    losses = [evaluate()]
    diagnostics = {}
    if req.get('eval_loops'):
        diagnostics['depth_eval'] = {}
        for depth in req['eval_loops']:
            t = time.perf_counter()
            try:
                loss = evaluate(depth)
                diagnostics['depth_eval'][str(depth)] = dict(val_loss=loss, seconds=time.perf_counter()-t)
            except FloatingPointError as e:
                diagnostics['depth_eval'][str(depth)] = dict(error=str(e))
    if req.get("profile") and device == "cuda":
        model.train()
        from collections import defaultdict
        with attention_context():
            profiling = True
            step(req["warmup"] + req["steps"])
            sync()
            profiling = False
            totals = defaultdict(float)
            for (start, a), (end, b) in zip(events[::2], events[1::2]):
                if start.removesuffix("_start") != end.removesuffix("_end"):
                    raise RuntimeError("unmatched profiling markers")
                totals[start.removesuffix("_start")] += a.elapsed_time(b)
            diagnostics["stage_ms"] = dict(totals)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                step(req["warmup"] + req["steps"] + 1)
                sync()
            prof.export_chrome_trace(str(Path(req["result"]).with_name("trace.json")))
            diagnostics["operators"] = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
    seconds = sum(w["seconds"] for w in windows)
    tokens = sum(w["tokens"] for w in windows)
    hardware = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "cpu_threads": torch.get_num_threads(), "precision": "bf16" if device == "cuda" else "fp32"}
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        hardware.update(gpu=props.name, vram_bytes=props.total_memory,
                        capability=list(torch.cuda.get_device_capability(0)))
    return dict(status="ok", case=asdict(case), hardware=hardware, parameters=model.count_parameters(),
                effective_layers=model.description(cfg.loops)["effective_layers"],
                setup_seconds=setup_seconds, first_step_seconds=first_step_seconds,
                warmup_seconds=warmup_seconds, timed_seconds=seconds, timed_tokens=tokens,
                total_training_tokens=sum(tokens_at(i) for i in range(req["warmup"] + req["steps"])),
                tokens_per_second=tokens / seconds, peak_allocated_gib=allocated,
                peak_reserved_gib=reserved, val_loss=sum(losses) / len(losses),
                train_loss=windows[-1]["last_loss"], windows=windows, diagnostics=diagnostics, convergence=convergence, eval_seconds=eval_seconds)


def main():
    req = read_json(sys.argv[1])
    try:
        result = run(req)
    except Unsupported as e:
        result = {"status": "skipped", "reason": str(e)}
    except Exception as e:
        traceback.print_exc()
        reason = f"{type(e).__name__}: {e}"
        # Some Inductor failures wrap CUDA OOM in a backend exception.
        oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
        result = {"status": "oom" if oom else "error", "reason": reason[:1000]}
    write_json(Path(req["result"]), result)
    return 0 if result["status"] in ("ok", "skipped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
