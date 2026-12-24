"""Reproducible single-GPU/CPU training baseline with held-out validation."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from .model import FishLM, ModelConfig


@dataclass
class TrainConfig:
    data: str = "data/tinyshakespeare"
    out: str = "runs/baseline"
    device: str = "auto"
    seed: int = 1337
    steps: int = 250
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 10
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 16
    log_interval: int = 10
    loops: int = 1
    mixed_loops: bool = False
    mixed_loops_start: float = 0.5
    max_loops: int = 4
    dim: int = 256
    n_heads: int = 4
    n_prefix: int = 1
    n_core: int = 2
    n_suffix: int = 1
    block_size: int = 128
    dropout: float = 0.0
    compile: bool = False


def load_config(path, overrides):
    values = json.loads(path.read_text()) if path else {}
    known = {f.name for f in fields(TrainConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config entries: {sorted(unknown)}")
    values.update({k: v for k, v in overrides.items() if v is not None})
    cfg = TrainConfig(**values)
    if cfg.batch_size < 1 or cfg.grad_accum < 1 or cfg.steps < 1 or cfg.eval_batches < 1:
        raise ValueError("invalid batch or steps")
    if cfg.max_loops < 1 or cfg.loops < 1 or not 0 <= cfg.mixed_loops_start <= 1:
        raise ValueError("invalid loop settings")
    if cfg.mixed_loops and cfg.loops > cfg.max_loops:
        raise ValueError("loops cannot exceed max_loops")
    return cfg


class TokenStream:
    def __init__(self, directory, block_size):
        self.train = np.memmap(directory / "train.bin", dtype=np.uint16, mode="r")
        self.val = np.memmap(directory / "val.bin", dtype=np.uint16, mode="r")
        self.meta = json.loads((directory / "meta.json").read_text())
        if min(len(self.train), len(self.val)) <= block_size + 1:
            raise ValueError("dataset smaller than block size")
        if max(int(self.train.max()), int(self.val.max())) >= self.meta["vocab_size"]:
            raise ValueError("token IDs exceed vocabulary")
        self.block_size = block_size

    def sample(self, split, batch_size, device, generator):
        arr = self.train if split == "train" else self.val
        starts = torch.randint(0, len(arr) - self.block_size, (batch_size,), generator=generator).tolist()
        windows = np.stack([arr[i:i + self.block_size + 1] for i in starts]).astype(np.int64)
        x = torch.from_numpy(windows[:, :-1].copy())
        y = torch.from_numpy(windows[:, 1:].copy())
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


def lr_schedule(cfg, step):
    if cfg.warmup_steps and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1., max(0., (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)))
    return cfg.min_lr + .5 * (cfg.lr - cfg.min_lr) * (1. + math.cos(math.pi * progress))


def select_loops(cfg, step, rng):
    if not cfg.mixed_loops or step < int(cfg.steps * cfg.mixed_loops_start):
        return cfg.loops
    return rng.randint(1, cfg.max_loops)


def atomic_save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def train(cfg, resume=False):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if cfg.compile and device == "cpu":
        raise ValueError("compile is intended for CUDA runs")
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    stream = TokenStream(Path(cfg.data), cfg.block_size)
    mc = ModelConfig(vocab_size=stream.meta["vocab_size"], block_size=cfg.block_size,
                     dim=cfg.dim, n_heads=cfg.n_heads, n_prefix=cfg.n_prefix,
                     n_core=cfg.n_core, n_suffix=cfg.n_suffix,
                     dropout=cfg.dropout, default_loops=cfg.loops)
    model = FishLM(mc).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay, fused=device == "cuda")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 1)
    loop_rng = random.Random(cfg.seed + 2)
    amp_dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    autocast = lambda: torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    start, total_tokens, best = 0, 0, float("inf")
    if resume:
        # Only load checkpoint files you trust.
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if state["config"] != asdict(cfg) or state["model_config"] != asdict(mc):
            raise ValueError("resume configuration differs from checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.set_state(state["batch_rng"])
        loop_rng.setstate(state["loop_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start, total_tokens, best = state["step"], state["tokens"], state["best_val"]
    elif (out / "last.pt").exists():
        raise FileExistsError(f"{out}/last.pt already exists; use --resume or a new --out")
    model_to_train = torch.compile(model) if cfg.compile else model
    (out / "config.json").write_text(json.dumps({"train": asdict(cfg), "model": asdict(mc)}, indent=2) + "\n")
    print(json.dumps({"device": device, "parameters": model.count_parameters(),
                      "effective_layers_at_1_loop": model.description(1)["effective_layers"],
                      "precision": str(amp_dtype) if use_amp else "fp32",
                      "dataset": stream.meta}, indent=2), flush=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    wall_start = time.perf_counter()

    @torch.no_grad()
    def evaluate():
        model_to_train.eval()
        losses = []
        eval_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 100)
        for _ in range(cfg.eval_batches):
            x, y = stream.sample("val", cfg.batch_size, device, eval_rng)
            with autocast():
                _, loss = model_to_train(x, y, loops=cfg.loops)
            losses.append(float(loss.detach()))
        model_to_train.train()
        return sum(losses) / len(losses)

    model_to_train.train()
    for step in range(start, cfg.steps):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loops = select_loops(cfg, step, loop_rng)
        train_loss = 0.
        for _ in range(cfg.grad_accum):
            x, y = stream.sample("train", cfg.batch_size, device, rng)
            with autocast():
                _, loss = model_to_train(x, y, loops=loops)
            train_loss += float(loss.detach()) / cfg.grad_accum
            scaler.scale(loss / cfg.grad_accum).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        for group in optimizer.param_groups:
            group["lr"] = lr_schedule(cfg, step)
        scaler.step(optimizer)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        duration = time.perf_counter() - t0
        n_tokens = cfg.batch_size * cfg.block_size * cfg.grad_accum
        total_tokens += n_tokens
        record = {"step": step + 1, "train_loss": train_loss, "loops": loops,
                  "lr": optimizer.param_groups[0]["lr"], "tokens": total_tokens,
                  "step_seconds": duration, "train_tokens_per_second": n_tokens / duration,
                  "peak_vram_gib": torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0}
        is_eval = (step + 1) % cfg.eval_interval == 0 or step + 1 == cfg.steps
        if is_eval:
            record["val_loss"] = evaluate()
            record["val_perplexity"] = math.exp(min(record["val_loss"], 50))
        if is_eval or (step + 1) % cfg.log_interval == 0:
            record["wall_seconds"] = time.perf_counter() - wall_start
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        if is_eval:
            improved = record["val_loss"] < best
            best = min(best, record["val_loss"])
            state = {"step": step + 1, "tokens": total_tokens, "best_val": best,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scaler": scaler.state_dict(), "config": asdict(cfg), "model_config": asdict(mc),
                     "batch_rng": rng.get_state(), "loop_rng": loop_rng.getstate(),
                     "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None}
            atomic_save(state, out / "last.pt")
            if improved:
                atomic_save({"model": model.state_dict(), "model_config": asdict(mc),
                             "step": step + 1, "val_loss": best}, out / "best.pt")
    print(f"Complete: {cfg.out}; last.pt and best.pt saved")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--out")
    p.add_argument("--data")
    p.add_argument("--steps", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--loops", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--compile", action="store_true", default=None)
    args = p.parse_args()
    cfg = load_config(args.config, {k: v for k, v in vars(args).items() if k not in ("config", "resume")})
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
