# Fish: research design and roadmap

## Mission

Develop a reproducible, affordable language-model training stack that improves time and compute to a target capability through hardware efficiency, statistical efficiency, and recurrent parameter sharing. Start on a single RTX 4060 8 GB; scale only after controlled local experiments justify it. Dory and NanoGPT speedrunning are inspirations, not claims of exact reproduction.

The desired end product is a trainable, deployable recurrent language model with selectable inference compute, a documented training recipe, and a benchmark suite that establishes where each improvement works. A smaller model is not automatically a faster model: repeated layers save parameters but still execute computation.

## Scope and constraints

- No enormous retrieval index, sparse external embedding table, or proprietary teacher required for the core approach.
- Preserve a simple PyTorch reference and all historical benchmark entry points.
- Prefer independently testable changes, explicit configuration, deterministic sampling, and native GPU primitives before custom kernels.
- Local-first experiments; cloud scaling is optional and should have explicit cost and resource budgets.
- Separate training throughput, sample efficiency, parameter efficiency, inference latency, and model capability. Do not multiply unrelated speedups into a claimed measured result.

## Architecture

Current FishLM uses token and learned positional embeddings, pre-RMSNorm residual blocks, causal SDPA, biasless projections, squared-ReLU 4x MLP, final RMSNorm and tied output embeddings. A prefix P executes once, a core R executes L times using the same parameters, and a suffix S executes once.

    tokens -> embedding -> P -> [R -> R -> ...] -> S -> logits

Unique block count = P + R + S; executed block count = P + L*R + S. Full backpropagation through all iterations is the reference. The eventual design may add iteration conditioning, stable recurrent residual updates, intermediate predictions and variable depth, but each is an ablation rather than an assumed improvement. Shared weights do not imply shared KV caches across iterations.

## Evidence so far

Historical results below are from the user's local reports as summarized in project discussions; raw reports are not bundled or independently revalidated in this document.

| Stage | Result | Interpretation |
|---|---|---|
| A | Original eager ~161k byte tokens/s; optimized compiled BF16 ~248k; fused FP8 ~340k | Fusion and residual precision reduce memory traffic; FP8 helps this GPU and shape regime |
| B.1/B.1.1 | Muon LR .005 reached Shakespeare loss 1.6 in ~27.6s vs AdamW ~38.6s | Strong early token efficiency; tiny corpus overfits |
| B.2 | TinyStories, 11.8M tokens: Muon .7823 vs tuned AdamW .8873 final loss | Optimizer advantage transfers to larger corpus |
| B.2.1 | 23.59M tokens, three seeds: A .68049, B .67640, control .69401 | A selected for throughput/quality tradeoff; B retained |
| B.3 | Nine architecture cases implemented | GPU qualification and results pending |

These are byte-level small-model results, not evidence of GPT-2-level capability or scaling laws. The fused FP8 dual-layout experiment failed qualification; retain it as a negative result, not a production path.

## Frozen B.3 reference

TinyStories byte corpus, width 384, six heads, context 256, six unique/executed blocks, effective batch 64, microbatch 16, accumulation 4, Muon .005 for internal matrices, AdamW .0006 for other parameters, momentum .95, five Newton-Schulz iterations, Nesterov, weight decay .3, 25 warmup updates, cosine decay, fused FP8. Three seeds 1337–1339, 23,592,960 tokens each. BF16 remains the numerical control. Batch 32 is a secondary reference.

## Roadmap and decision gates

### A — execution efficiency (completed locally)
Retain eager/compiled, synchronization, data residency, microbatch, hardware GEMM/bandwidth, residual precision and FP8 experiments. Requalify on new shapes or devices. Profile before optimizing; distinguish compilation time from steady-state training. Keep failed experiments and numerical tests.

### B.1–B.2.1 — statistical efficiency (completed locally)
Retain AdamW/Muon, LR and momentum, switching, schedule, batch and regularization experiments. Freeze A above rather than continually tuning against one dataset. Revisit optimizer only if architecture changes cause a demonstrable issue.

### B.3 — fixed-depth recurrence (implemented, pending qualification)
Compare dense 3/4/6/8/12 blocks with shared 4->6, 3->6, 6->8 and 6->12 (unique->executed). Match tokens, then compare equal parameters, equal executed depth, and interpolated time-to-loss. Record actual memory and throughput. Evaluate recurrent models at 1/2/3/4/6/8 loops. Qualify shared FP8 gradients against BF16, including accumulated contributions from repeated calls. A successful candidate offers a meaningful Pareto advantage in quality, parameters or time; if none does, retain the dense baseline and diagnose rather than declare recurrence successful.

### B.4 — mixed-depth training
Use the strongest B.3 recurrent layout and a fixed-depth control. Compare uniform loop sampling, delayed introduction of mixed depths, and a depth curriculum. Sample one loop count per optimizer update initially; use an independent seeded RNG. Match token budgets and separately match executed block-token budgets. Record depth histogram, per-depth validation, compile specializations and time. Compare fixed depth at the same mean executed depth; do not credit extra compute as an architectural improvement. Gate: usable quality across multiple trained depths without excessive loss at the primary depth.

### B.5 — iteration conditioning and recurrent stability
Compare unconditioned recurrence with learned iteration embeddings, continuous/sinusoidal iteration signals, and small per-iteration modulation of shared blocks. Keep added parameter counts explicit. Test residual scaling/gating, RoPE and QK normalization as separate ablations where useful; monitor activation RMS, gradient norms, nonfinite rates and depth extrapolation. Avoid a large unshared adapter that defeats parameter sharing. Gate: improved depth-quality curve and stable gradients, including unseen depths where applicable.

### B.6 — intermediate supervision
Expose predictions at selected iterations using the same suffix/head where practical. Compare final-only CE, weighted intermediate CE and detached final-depth self-distillation (temperature and weights explicit). Account for extra suffix/head compute and activation memory; do not require an external teacher. Test whether shallow outputs improve without degrading deepest outputs. Multi-token prediction is a separate optional ablation. Gate: better quality at equal compute or a useful shallow/deep inference tradeoff.

### C — architecture consolidation and systems optimization
Select a small Pareto set, not every winning flag. Run a combined recipe versus dense and plain recurrent controls, including BF16. Investigate recurrent activation checkpointing, rematerialization, cache reuse of quantized weights, fused optimizer steps, and compile graph reuse only where profiling warrants. Explore truncated gradients only as an explicit algorithmic change. For larger vocabularies investigate fused CE and sampled softmax with exact held-out CE; do not assume byte-level bottlenecks persist. Maintain reference correctness tests.

### D — scale and generalization
Move to subword tokenization and larger clean corpora with document-level held-out splits, deduplication and provenance. Use identical tokenizer/data for comparisons; report bits per byte when comparing tokenizations. Run a width/depth/parameter and token-budget ladder, initially within 8 GB (e.g. tens of millions of parameters, then larger only as measured memory permits). Measure scaling at equal FLOPs and wall time; include context length sweeps. Use a second domain and held-out tasks, generation samples and contamination checks. Choose budgets after pilot throughput and memory measurements; no promised billion-parameter training on the local GPU. If cloud is justified, reproduce a local reference first and estimate cost from measured throughput.

### E — inference and deployment
Add checkpoint-based generation, deterministic sampling tests, KV cache correctness against uncached logits, and depth-specific latency/memory/quality measurements. Evaluate fixed inference depth first. Adaptive depth is a research experiment: compare confidence/entropy or learned halting against fixed-depth controls at matched average compute; define minimum/maximum depth and avoid assuming per-token depth changes are cache-compatible. Quantize weights (INT8/INT4 and lower-bit research only after qualification), measure real runtime and quality, export a documented portable checkpoint. Evaluate batch-1 latency, prefill/decode throughput and peak memory. Recurrent depth can reduce weight storage while increasing latency and KV memory.

### F — usable research platform
Consolidate validated features into the resumable trainer without deleting historical harnesses. Introduce versioned config/manifest schemas, optimizer and RNG checkpointing (including loop RNG and FP8 scale/cache state as needed), atomic saves, resume-equivalence tests, optional checkpoint retention for benchmark runs, and a common report aggregator. Provide CLI recipes, generation examples, model cards, reproducible result manifests and a concise results ledger with negative findings. Keep research features opt-in until qualified.

## Experiment protocol

1. State a falsifiable hypothesis, baseline, changed variables, primary metric and budget before running.
2. CPU/unit tests for shape, causality, tied weights, unique parameter counting and gradients; GPU smoke tests for BF16/FP8 finite values and agreement, including repeated weights.
3. Fresh processes, deterministic paired seeds and data hashes; isolate compilation caches. Record git revision, hardware, torch/CUDA versions, precision and full config.
4. Use fixed held-out samples across cases; preferably a common evaluation set across seeds as well in future. Report mean and individual paired results, variability and failures. Do not average only successful target hits without showing hit counts.
5. Compare equal tokens, parameters, approximate FLOPs and actual elapsed time separately. For mixed depth count executed block-tokens and estimate attention, MLP, output head and optimizer work; report FLOP convention. Include compile/setup/eval time and steady-state throughput separately. Target crossings are bounded by evaluation cadence, not exact crossing times.
6. Promote a candidate only after correctness, reproducibility and a practical Pareto improvement. Use three seeds for qualification, more if differences are small. Keep negative results and avoid repeated tuning on final test data.

## Repository responsibilities

- model.py: simple reference architecture and explicit model config.
- train.py: original resumable reference trainer; currently distinct from optimized benchmark worker.
- data.py: bounded dataset preparation, tokenization and metadata.
- bench.py / bench_worker.py: process isolation, timing, numerical checks and per-run reports.
- phase_a* / a5* / a51*: historical GPU optimizations and qualifications.
- phase_b*: historical optimizer, schedule and architecture experiments.
- configs/: reproducible reference configs.
- tests/: reference correctness and regression tests; expand GPU-specific tests with clear skip reasons.
- docs/: research design, phase protocols, decisions and result summaries.
- runs/ and data/: local outputs, not giant committed datasets or traces.

Future refactoring should separate architecture, precision backend, optimizer, depth policy, objective and measurement interfaces while preserving old entry points and results. Do not replace working research code with a framework before experiments justify the abstraction.

## Immediate commands and next work

    python -m fish.phase_b3 --seeds 1337 --reference-steps 60 --out runs/phase-b3-quick
    python -m fish.phase_b3 --out runs/phase-b3

Inspect qualification before full runs. The current B.3 worker reports teacher-forced loss at alternative depths but does not save model checkpoints or measure generation. Add a direct recurrent FP8/BF16 gradient test before treating performance as qualified. B.4 is next after B.3 results, not before. The original trainer already has a simple delayed mixed-loop option; the optimized benchmark worker currently requires fixed loops, so B.4 must integrate and qualify the new depth policy there.

## Definition of success

A reproducible model/training recipe that beats a strong dense control on at least one meaningful resource-quality frontier, with no hidden retrieval or compute subsidy, and with demonstrated transfer beyond the tiny byte-level benchmark. If recurrence fails to deliver that advantage, publish the negative result and retain the faster dense training stack. No fixed speedup or model quality is promised.
