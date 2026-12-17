# TPU backend

The TPU backend runs JAX and Pallas models beneath Resin's Rust `Engine`
through the standard `forward()` and `enqueue()` boundary. The Engine owns
scheduling, KV page allocation, prefix reuse, and request lifetimes.
`TpuRunner` pads each `BatchPlan` to a precompiled shape bucket, donates the KV
arena, and returns `ForwardOutput`. On one Ironwood (TPU7x) chip, the
`qwen3-32b` preset serves `Qwen/Qwen3-32B` quantized to FP8 W8A8 over a two-die
tensor-parallel mesh.

## Backend layout

The model-agnostic runtime lives in `resin/backend/tpu/`. Model-specific layer
graphs and weight loaders live in `models/tpu/resin_models_tpu/`, while shared
model config and chat recipes live in `resin/models/` and `crates/resin-recipe`.
See [`models/tpu/ARCHITECTURE.md`](../models/tpu/ARCHITECTURE.md) for the
package boundary between the backend and a model plug-in.

The core runtime modules in `resin/backend/tpu/` handle execution, memory, and
compilation:

- `runner.py` (`TpuRunner`, `TpuModel`): validates each `BatchPlan`, selects a
  shape bucket, stages padded host inputs, dispatches compiled steps with the
  KV arena donated, and harvests outputs. `enqueue()` overlaps unscored decode
  steps by feeding the previous step's device tokens directly into the next
  step. Prefill and logprob steps run synchronously.
- `arena.py` (`CacheArena`, `KvCacheSpec`): allocates one zero-initialized,
  head-sharded array per layer with shape
  `[(parent_capacity + 1) * blocks_per_slab, page_tokens, rows, packing, round_up(head_dim, 128)]`.
  K and V heads interleave and pack `32 // bits` values per 32-bit word, with
  slab 0 reserved as the null page. `plan_capacity()` sizes the slab pool from
  free HBM after weights up to `memory_utilization` (`0.98` for `qwen3-32b`).
- `metadata.py` (`ModelInputs`, `AttentionMetadata`): builds fixed-shape padded
  host arrays (`input_ids`, `positions`, `kv_lens`, flattened `page_indices`,
  `cu_q_lens`, `distribution`, and `logits_indices`) from `PagedCachePlan`.
- `mesh.py` (`make_mesh`): builds a one-axis `tp` mesh. On one Ironwood chip,
  the two dies appear as two JAX devices, so `tp=2` covers the chip.
- `sampling.py`: runs on-device greedy and stochastic (temperature, top-k,
  top-p) sampling using stateless Threefry keys derived from each request's
  seed and absolute offset. All sampling fields pass as runtime arrays.
- `profiling.py`: provides opt-in step logging (`RESIN_TPU_STEP_LOG`) and
  trigger-file JAX device traces (`RESIN_TPU_TRACE_DIR`).

`models/tpu` (`resin-models-tpu`) requires Python 3.12+ and `jax>=0.11`.
`pyproject.toml` excludes it from the default `uv` workspace so non-TPU
environments do not install JAX.

## Shape buckets and the no-recompile rule

XLA compiles one executable per static input shape, so `ShapeBuckets`
(`resin/backend/tpu/buckets.py`) maps every step to a fixed catalog:

- **Decode** pads sequence rows (`tokens == seqs`). The `1k/1k` preset uses
  powers of two from 8 to 320 (`8, 16, 32, 64, 128, 256, 320`). The `1k/8k` and
  `8k/1k` presets union those sizes with `96, 160, 192, 224, 288, 320`.
- **Prefill** pads tokens to powers of two from 128 to 4,096
  (`128, 256, 512, 1024, 2048, 4096`), holding `min(tokens, max_num_seqs)`
  rows. Ragged attention loops over live rows only, so padded rows add little
  work and avoid compiling a separate executable for every row count.

During construction, `TpuRunner.warmup()` compiles every bucket for the model
forward pass, both sampling regimes (greedy and stochastic), and fixed 128-row
prompt scoring. Sequence lengths, positions, page tables, phase splits, and
sampling policies pass as runtime arrays, never as compilation keys. The runner
pins donated cache `out_shardings` so layout signatures stay stable across
steps. It slices sampled tokens on the host (`np.asarray(step.tokens)[:rows]`)
to avoid eager device slices on variable sizes.

`CompilationCounter` (`resin/backend/tpu/compilation.py`) listens to JAX's
`/jax/core/compile/backend_compile_duration` event. Any XLA compilation or
persistent-cache load inside a serving step after warmup raises
`PostAcceptTpuError`, quarantines the batch per the
[runner contract](kernel-boundary.md), and increments `resin:compilations_total`
on `/metrics`.

`scripts/tpu_serve.py` and `scripts/bench.py` point `JAX_COMPILATION_CACHE_DIR`
to `~/.cache/resin/jax-compile` before importing JAX unless you already set it.
Cold server startup compiles take 7 to 10 minutes before the cache is warm.

## Kernels and provenance

Shared TPU kernels live in `resin/backend/tpu/kernels/`:

- `ragged_paged_attention.py` and `_rpa_v3_pallas.py`: Pallas Mosaic Ragged
  Paged Attention v3 plus batched decode and batched mixed attention kernels,
  dispatched per die through `jax.shard_map` in `resin/backend/tpu/attention.py`.
  Off TPU, `attention.py` falls back to the pure-JAX reference in `reference.py`.
- `fp8_matmul.py`: FP8 e4m3 W8A8 per-output-channel weight quantization, dynamic
  per-token activation quantization, tuned Pallas W8A8 matmuls, and fused
  `gate_up` SwiGLU kernels.
- `collective_fp8_matmul.py`: row-parallel FP8 matmuls overlapped with cross-die
  async all-reduce for decode and async reduce-scatter for sequence-parallel
  prefill.
- `norm_rope.py`: fused RMSNorm with FP8 quantization, fused QKV norm, RoPE,
  and attention input packing, plus fused attention output unpacking with FP8
  quantization.

[`NOTICE`](../NOTICE) records the kernel provenance:

- Ragged Paged Attention v3, batched decode and mixed attention, FP8 W8A8
  matmul, RMSNorm, and RoPE kernels are adapted from
  [`vllm-project/tpu-inference`](https://github.com/vllm-project/tpu-inference)
  (Apache-2.0, revisions `d9c7e19da8c497ec63b9381bb0bc9b2a5e0d4bb2` and
  `da76a6a40bf4cc8fd32c0d07b471c0b4ae32754c`).
- The FP8 W8A8 per-channel weight and dynamic per-token activation quantization
  contract follows [`google/qwix`](https://github.com/google/qwix) (Apache-2.0,
  revision `250aeb1aafbd3d8f6098c42b61d007a04948fd63`).

## Serve and benchmark Qwen3-32B

The `qwen3-32b` preset in [`deploy/models.py`](../deploy/models.py) loads the
BF16 `Qwen/Qwen3-32B` checkpoint (revision
`9216db5781bf21249d130ec9da846c4624c16137`). It quantizes attention and MLP
projections on device to FP8 e4m3, keeps embeddings, norms, and the LM head in
BF16, and allocates an FP8 e4m3 KV cache with 256-token pages. Three workloads
share `max_num_seqs=320` and `prefill_chunk_size=4096`: `1k/1k` (2,048-token
context), `1k/8k` (9,216-token context), and `8k/1k` (9,216-token context).

To serve a local `Qwen/Qwen3-32B` checkpoint at `CHECKPOINT_DIR`, pass
`--workload` to `scripts/tpu_serve.py` (add `--no-prefix-cache` for InferenceX
runs):

```bash
python scripts/tpu_serve.py \
  --model qwen3-32b --checkpoint CHECKPOINT_DIR \
  --workload 1k/8k
```

On a shared TPU host with a chip queue, run through `scripts/tpu_serve.sh` with
`RESIN_TPU_QUEUE` set to your executable queue wrapper (and optionally
`RESIN_TPU_PYTHON` to override the Python interpreter):

```bash
RESIN_TPU_QUEUE=/path/to/queue.sh scripts/tpu_serve.sh \
  --model qwen3-32b --checkpoint CHECKPOINT_DIR \
  --workload 1k/8k
```

The preset keeps `--schedule-conservativeness 1.0` by default. For `8k/1k`
median-TTFT runs, pass `--schedule-conservativeness 0` (see
[scheduling](scheduler.md)).

To verify a running server and require zero post-warmup compilations, pass the
Prometheus counter to `scripts/check_server.py` (if you served with
`--no-prefix-cache`, also pass `--skip-prefix-cache`):

```bash
python scripts/check_server.py http://127.0.0.1:8000 \
  --compilation-metric resin:compilations_total \
  --output artifacts/tpu-check.json
```

To run resident Engine sweeps, pass `--workload` to `scripts/bench.py` to set
the prompt and context limit, and use `--decode-batch-sizes` to vary the decode
batch:

```bash
python scripts/bench.py \
  --model qwen3-32b --checkpoint CHECKPOINT_DIR \
  --workload 1k/8k --decode-batch-sizes 1,320 \
  --output bench/qwen3-32b.jsonl
```

For opt-in profiling, set `RESIN_TPU_STEP_LOG=LOG_PATH` to append one JSON
timing record per step. To capture a bounded JAX device trace, set
`RESIN_TPU_TRACE_DIR=TRACE_DIR` and write `steps=N` (and optionally
`label=TRACE_NAME`) to `TRACE_DIR/trigger`.

To run the TPU unit and parity tests off chip on CPU:

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  pytest -q tests/test_tpu_*.py models/tpu/tests/test_qwen3.py
```

### Ironwood reference results

These measurements report mean output tokens per second for `Qwen/Qwen3-32B` on
one Ironwood chip (`tp=2`, FP8 W8A8, FP8 KV, `0.98` HBM budget, prefix cache
off) driven by InferenceX `benchmark_serving.py` (`89ce6098`, random dataset,
range ratio 0.8, `--ignore-eos`, `--request-rate=inf`), measured on
November 22, 2026. Reproducing the InferenceX runs (`--ignore-eos` over
`/v1/completions`) and the `8k/1k` scheduler behavior also requires the
companion HTTP and engine scheduling changes. Percentages compare Resin against
the highest of vLLM JAX nightlies, vLLM Torch 0.33.0, and Google's published
tpu-recipes results on the same chip and settings:

| Workload | `c=320` output tok/s (vs best baseline) | `c=1` output tok/s (vs best baseline) |
| --- | ---: | ---: |
| `1k/1k` | 10,677.5 (+35.0%) | 157.4 (+34.1%) |
| `8k/1k` | 1,953.4 (+21.0%) | 145.2 (+31.1%) |
| `1k/8k` | 6,052.8 (+16.0%) | 154.6 (+31.5%) |

At `8k/1k` `c=320`, default conservativeness `1.0` yields a 67.8 s median TTFT
against vLLM JAX's 54.9 s. With `--schedule-conservativeness 0`, median TTFT
drops to 39.6 to 39.7 s at 1,915.8 to 1,929.7 tok/s. All runs recorded zero
post-warmup compilations. Several baseline cells and Resin's `1k/8k` `c=1` cell
are single passes, and `c=1` runs use small sample counts (4 to 16 prompts).

## Current limits

- Execution is limited to one Ironwood chip (`tp=2`) and one model family
  (`qwen3-32b`).
- Multimodal inputs and speculative decoding are unsupported.
- Cold server startup compiles take 7 to 10 minutes before the compile cache is
  warm.
- Prefill logits at `T >= 2048` drift slightly from slice/bitcast quantization
  (max per-position KL 0.0039), and row-parallel activations (`o_proj`,
  `down_proj`) use one FP8 scale per die.
