# fish

Small-scale PyTorch language-model training experiments for an 8 GB GPU, with Dory-inspired shared recurrent transformer layers.

**Not an exact Dory reproduction.** No giant corpus index, huge sparse embedding table, or claim of general-purpose model quality. Uses real held-out validation, deterministic batch sampling, resumable checkpoints, and tokens/sec/VRAM logging.

## Research roadmap

See [Fish research design and roadmap](docs/research-roadmap.md) for the full project vision, experimental evidence, architecture hypotheses, qualification gates, and development sequence. Phase A through B.2.1 have local benchmark results; B.3 is implemented and awaiting qualification.

## Start here

```bash
git clone https://github.com/2-9-4/fish.git
cd fish
python3 -m venv .venv && source .venv/bin/activate
# Install CUDA PyTorch from https://pytorch.org/get-started/locally/ if needed.
pip install -e '.[data,test]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m fish.data --dataset tinyshakespeare --out data/tinyshakespeare
python -m unittest discover -s tests -v
python -m fish.train --config configs/smoke.json
python -m fish.train --config configs/4060-byte.json
```

Byte-level tiny Shakespeare is only a fast systems baseline, **not a GPT-2-quality result**. For a more relevant 50K-vocabulary benchmark:

```bash
python -m fish.data --dataset tinystories --out data/tinystories-gpt2 --tokenizer gpt2 --max-docs 20000
python -m fish.train --config configs/4060-bpe.json
```

TinyStories uses a bounded number of documents; the streaming loader may fetch whole remote shards. No n-gram retrieval index is used.

## Controlled recurrence experiment

At `loops=1`, the model runs prefix + shared core + suffix once. With `loops=2` it executes the **same core weights twice**, increasing effective depth without adding parameters. For a new run, copy a JSON config, change its `out`, and set:

```json
{"loops": 1, "mixed_loops": true, "mixed_loops_start": 0.5, "max_loops": 4}
```

The second half of training samples loop counts 1–4. This is a simplified ablation, not Dory's full training recipe. Benchmark validation loss **and wall time**, under matched seeds, datasets and token budgets.

## Output

`runs/<name>/metrics.jsonl` contains loss, validation perplexity, step time, tokens/s, loop count, total tokens, peak GPU allocated VRAM. `last.pt` saves optimizer and RNG state; `best.pt` contains validation-best weights. Resume with `--resume`, using the same config. Use a new `--out` for independent experiments.

If you get CUDA OOM, lower `batch_size`, then `block_size`. Increase `grad_accum` to maintain comparable effective batch size. The small byte-level reference and Phase A/B optimizer experiments have run on an RTX 4060 8 GB; new architectures still require qualification.

## Phase A automated GPU benchmark

Run the automatic systems ablations against the existing byte-level baseline:

```bash
python -m fish.bench --no-compile --repeats 1 --steps 30 --out runs/phase-a-quick
python -m fish.bench --out runs/phase-a-full
```

See [the Phase A guide](docs/phase-a.md) for the test matrix, cold-start timing,
controls, failure isolation and report format. The original trainer is unchanged.

## Next

Muon vs AdamW benchmark, RoPE/QK norm, recurrence conditioning, depth self-distillation, sampled softmax, parameter/FLOP-matched controls, inference harness, quantization experiments. No claim of improvement until independently measured.
