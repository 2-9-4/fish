# Phase A: single-GPU training throughput

The original `fish.train` is unchanged. This suite isolates systems changes from
model/optimizer research. It uses the same FishLM, AdamW, BF16 autocast, gradient
clipping, LR schedule, data sampler and model initialization as the existing
trainer. The benchmark reference is a reconstruction of its step (not a call
to the original CLI): disabled BF16 GradScaler bookkeeping and checkpoint/log
I/O are omitted in all cases.

## Run it

From the repository root, with your existing CUDA PyTorch virtual environment
and prepared Tiny Shakespeare corpus:

```bash
python -m fish.bench --list
python -m fish.bench --dry-run

# Quick screen: 9 cases, 1 repeat; usually a few minutes with your baseline speed.
python -m fish.bench --no-compile --repeats 1 --steps 30 --out runs/phase-a-quick

# Full comparison, 11 cases x 2 repeats by default. Compilation may take minutes.
python -m fish.bench --out runs/phase-a-full
```

If you haven't prepared the dataset yet:
```bash
python -m fish.data --dataset tinyshakespeare --out data/tinyshakespeare
```

To run only the compile tests (automatically includes their parent controls):
```bash
python -m fish.bench --cases compile,compile_reduce_overhead --repeats 1 \
  --out runs/phase-a-compile
```

Cases are run sequentially in fresh child processes, with deterministic shuffled
order per repeat. A failure, CUDA OOM or timeout is recorded and the next case
starts; there is no automatic reduction of batch size that could invalidate
the comparison. Default timeout is 900 seconds per subprocess, configurable
with `--timeout`. Compilation caches are isolated per case/repeat on disk (this
reduces unintended cache reuse but does not guarantee a completely cold system).
Cancel with Ctrl-C; the current child/process group is stopped and completed
results remain on disk. Use a fresh output directory for the next run.

CUDA BF16 is required by default; the worker does not silently fall back to CPU.
PyTorch 2.5+ with a matching CUDA/Triton toolchain is recommended for compilation
and forced SDPA backend support. The suite runs against your already-installed
PyTorch; it does not install or download anything. CPU sanity testing:
```bash
python -m unittest discover -s tests -v
python -m fish.bench --config configs/smoke.json --device cpu --cases async_steps \
  --steps 3 --warmup 1 --repeats 1 --out runs/phase-a-cpu
```

## Cases for configs/4060-byte.json

All default cases use 10.82M parameters, sequence length 256, 64 sequences per
optimizer update (16,384 target tokens), fixed one loop, identical seed and
schedule. `--warmup` refers to benchmarking warmup, not LR warmup; real optimizer
steps continue across warmup and timed windows. The LR schedule keeps the
original config horizon (1000 steps here).

| Case | Change relative to parent | Parent |
| --- | --- | --- |
| baseline | Original loss transfer after every microbatch, sync every optimizer step; fused AdamW | — |
| async_loss | GPU loss accumulation, keep step sync | baseline |
| async_steps | Sync only at timing-window boundaries | async_loss |
| gpu_data | Bounded int64 training stream on GPU, same CPU RNG offsets, gather windows there | async_steps |
| adam_foreach | Force foreach AdamW instead of fused AdamW | async_steps |
| flash_attention | Force PyTorch SDPA FlashAttention backend instead of automatic dispatch | async_steps |
| compile | Full-graph torch.compile of model forward/loss (and generated backward) | async_steps |
| compile_reduce_overhead | Same compile experiment with reduce-overhead mode, requesting CUDA-graph-oriented optimization | async_steps |
| microbatch_8 | 8 sequences x 8 accumulations | async_steps |
| microbatch_32 | 32 x 2 | async_steps |
| microbatch_64 | 64 x 1 | async_steps |

The GPU dataset variant has a default 256 MiB cap (also capped at 25% of free
VRAM); it skips rather than modifying the workload if it cannot fit. The
original dataset files stay on disk. No large corpus or retrieval index.

SDPA may already select FlashAttention in the baseline, and reduce-overhead mode
does not guarantee CUDA graph capture. Inspect worker logs for backend warnings.
The compile cases measure the *combined* effects of generated kernels, fusion
and launch optimization, not isolated cross-entropy or ReLU² fusion. FP8,
standalone custom fused loss, explicit full-step CUDA graph capture and
activation checkpointing are deferred rather than represented by fake tests.

## Reports and interpretation

`runs/phase-a-full/report.md` is a compact comparison. Send
`runs/phase-a-full/report.json` back for deeper analysis. It contains raw per-window
rates, repeat spread, median paired speedups vs original and direct parent,
warmup/first-step/process durations, peak allocated **and reserved** VRAM,
validation loss, per-case status, PyTorch/device metadata, GPU snapshots where
nvidia-smi is available, Git revision/dirty status, config and dataset SHA-256s.
Each case also has a request, result, compile cache when applicable, and worker log.

Measured throughput is total completed timed tokens divided by synchronized wall
time summed over windows. Timing excludes data/model setup, initial warmup,
validation, reporting and checkpoint I/O. Warmup includes the cold first step;
the separate setup time includes creation of the compile wrapper. The peak
memory stats include warmup and timed steps, not validation. Validation uses the
same eager model, original validation batch size, deterministic held-out windows,
autocast and automatic attention dispatch across cases.

Use the validation loss only as a sanity check that a systems optimization did
not substantially alter learning. A maximum paired absolute delta of roughly
0.05 nats merits investigation (not a statistical significance threshold).
Microbatch accumulation order and backend kernels may differ numerically. Repeat
counts and failed runs are explicit; no speedup is computed without a successful
paired control. Don't interpret half an epoch on a tiny corpus as quality
qualification. The short runs are only a throughput test. For large-vocabulary
performance, use the existing BPE config after preparing that dataset:

```bash
python -m fish.bench --config configs/4060-bpe.json --no-compile --repeats 1 \
  --out runs/phase-a-bpe
```

The BPE run uses its own effective batch size and may OOM at higher microbatches.
Compare only runs sharing a manifest/config/dataset, and repeat top candidates
with longer windows before combining them. Phase B loss-to-target benchmarks
will require a more substantial held-out corpus and are not implemented here.
