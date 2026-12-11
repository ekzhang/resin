"""Run resident prefill/decode benchmarks locally or on Modal.

uv run scripts/bench.py --model deepseek-v41 --backend modal --output bench/v41.jsonl
The measurement API lives in resin.bench; model definitions are shared with serving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

# Direct script execution must also make the repository packages importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist

import resin
from deploy.models import (
    MODEL_SPECS,
    TPU_WORKLOADS,
    create_runner,
    export_tpu_compile_cache_env,
    get_model,
    validate_gpu,
)
from resin import Engine, Parallelism, SchedulerConfig
from resin.backend.distributed import DistributedEngine, DistributedWorker
from resin.backend.topology import ParallelGroups
from resin.bench import decode_output_budget, perfetto_trace

ROOT = Path(__file__).resolve().parents[1]


def _prefill_budget(cases, maximum):
    """Bound complete prefill cohorts without reducing the decode sweep."""
    if type(maximum) is not int or maximum < 0:
        raise ValueError("max_prefill_tokens must be an integer >= 0")
    retained, skipped = [], []
    for case in cases:
        tokens = case["context_length"] * case["batch_size"]
        if maximum and case["phase"] == "prefill" and tokens > maximum:
            skipped.append(
                dict(
                    **case,
                    reason="prefill_token_budget",
                    input_tokens=tokens,
                    max_prefill_tokens=maximum,
                )
            )
        else:
            retained.append(case)
    if cases and not retained:
        raise ValueError("no benchmark cases fit max_prefill_tokens")
    return retained, skipped


def _runner(model, checkpoint, *, device, groups, cases, options, context_capacity):
    spec = get_model(model)
    batches = sorted({case.batch_size for case in cases})
    # GPT-OSS sizes its flattened input buffer at construction; other runners
    # own their input budget and expose it through runner_config.
    chunk = options["prefill_chunk_size"]
    return create_runner(
        spec,
        checkpoint,
        device=device,
        groups=groups,
        context_length=context_capacity,
        max_batch_size=max(batches),
        prefill_chunk_size=chunk * max(batches) if spec.family == "gpt_oss" else chunk,
        draft_tokens=options["draft_tokens"],
        prefill_graph=options["prefill_graph"],
        decode_graph=options["decode_graph"],
        gpu_memory_utilization=options["gpu_memory_utilization"],
        decode_batch_sizes=batches,
        expert_backend=options.get("expert_backend"),
        profile_graph_phases=options.get("profile_graph_phases", False),
        assistant_checkpoint=options.get("assistant_checkpoint"),
        workload=options.get("workload"),
    )


def _apple_silicon(spec) -> bool:
    """Whether this preset runs one MLX process instead of CUDA ranks."""
    return spec.backend == "mlx"


def _local_process(spec) -> bool:
    """Whether this preset is one process, not a CUDA rank per device."""
    return spec.backend in {"mlx", "tpu"}


def _result_callback(report_path):
    """Keep a valid snapshot of completed cases and print untimed progress."""
    records = []
    path = Path(report_path)

    def save(record):
        records.append(record)
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_text(json.dumps(records))
        pending.replace(path)
        print("[bench-result] " + json.dumps(record), flush=True)

    return save


def _repeat_sweeps(run_sweep, engine, cases, *, options, **kwargs):
    """Keep one resident Engine and finish primary windows before profiling."""
    trace = kwargs.pop("trace_step", None)
    metadata = kwargs.pop("metadata")
    deferred = trace is not None and options.get("trace_after_sweep", False)
    for repeat in range(options.get("repeats", 1)):
        run_sweep(
            engine,
            cases,
            **kwargs,
            metadata={**metadata, "repeat": repeat + 1},
            # A no-op callback reserves the same output/context headroom without
            # activating a profiler between any primary timing windows.
            trace_step=(lambda case, step: None) if deferred else trace,
        )
    if deferred:
        batches = options.get("trace_batch_sizes")
        selected = [
            case for case in cases if batches is None or case.batch_size in batches
        ]
        if selected:
            run_sweep(
                engine,
                selected,
                **{**kwargs, "on_result": None},
                metadata={**metadata, "benchmark_role": "untimed_trace_cohort"},
                trace_step=trace,
            )


def _decode_budget(options, raw=None):
    overlap = options.get("overlap", True) and (
        raw is None or callable(getattr(raw, "enqueue", None))
    )
    config = getattr(raw, "runner_config", None)
    return decode_output_budget(
        warmup_steps=options["warmup_steps"],
        measure_steps=options["measure_steps"],
        draft_tokens=options["draft_tokens"],
        overlap=overlap,
        trace_passes=2 + int(overlap) if options.get("trace_dir") else 0,
        max_accepted_per_step=getattr(config, "max_accepted_per_step", None),
    )


def _context_capacity(cases, options):
    # Preserve existing untraced graph geometry. Traced cohorts additionally
    # reserve the continuation guard through their last requested completion.
    headroom = (options["warmup_steps"] + options["measure_steps"] + 4) * (
        options["draft_tokens"] + 1
    )
    if options.get("trace_dir") and any(case.phase == "decode" for case in cases):
        headroom = max(headroom, _decode_budget(options))
    return max(case.context_length for case in cases) + headroom


def _cache_preflight(raw, cases, options, groups=None):
    """Reject a partial decode cohort before spending time on capture or prefill."""
    plan = getattr(raw, "cache_capacity_plan", None)
    if plan is None:
        return cases, []
    layout = raw.cache_layout
    from resin.bench import BenchCase

    probes = [
        BenchCase(phase="decode", context_length=context, batch_size=batch)
        for context in sorted(
            {case.context_length for case in cases if case.phase == "decode"}
        )
        for batch in options.get("capacity_probe_batch_sizes", [])
    ]
    requirements = []
    for case in [*cases, *probes]:
        context = case.context_length
        if case.phase == "decode":
            if options.get("trace_dir"):
                # Include the same output reservation as admission, plus actual
                # cache writes beyond the final public token position.
                config = getattr(raw, "runner_config", None)
                lookahead = (
                    getattr(
                        config, "max_accepted_per_step", options["draft_tokens"] + 1
                    )
                    - 1
                    + layout.decode_write_extra_tokens
                )
                context += _decode_budget(options, raw) + lookahead
            else:
                context += (options["warmup_steps"] + options["measure_steps"] + 1) * (
                    options["draft_tokens"] + 1
                ) + options["draft_tokens"]
        parents = layout.estimated_parent_count(
            [context] * case.batch_size, shared_prefix_tokens=case.shared_prefix_tokens
        )
        requirements.append(
            dict(
                **asdict(case),
                peak_context=context,
                required_parents=parents,
            )
        )
    rank = 0 if groups is None else groups.rank
    probe_requirements = [
        dict(
            **row,
            fits=row["required_parents"] <= layout.parent_capacity,
            measured=False,
        )
        for row in requirements[len(cases) :]
    ]
    requirements = requirements[: len(cases)]
    options["cache_capacity_probes"] = probe_requirements
    print(
        "[bench-cache] "
        + json.dumps(
            dict(
                rank=rank,
                capacity=asdict(plan),
                cases=requirements,
                probes=probe_requirements,
            )
        ),
        flush=True,
    )
    failures = [
        f"rank {rank} {row['phase']} ctx={row['context_length']} "
        f"batch={row['batch_size']} needs {row['required_parents']} cache parents, "
        f"capacity={layout.parent_capacity} (peak context {row['peak_context']})"
        for row in requirements
        if row["required_parents"] > layout.parent_capacity
    ]
    if options.get("skip_capacity_exceeded", False):
        rejected = {
            index: dict(rank=rank, **row, capacity=layout.parent_capacity)
            for index, row in enumerate(requirements)
            if row["required_parents"] > layout.parent_capacity
        }
        peers = [rejected]
        if groups is not None and groups.domain.size > 1:
            peers = [None] * groups.domain.size
            groups.distributed.all_gather_object(
                peers, rejected, group=groups.domain.handle
            )
        rejected_indices = {index for peer in peers for index in peer}
        skipped = [
            dict(
                **asdict(case),
                reason="kv_cache_capacity",
                rank_requirements=[peer[index] for peer in peers if index in peer],
            )
            for index, case in enumerate(cases)
            if index in rejected_indices
        ]
        retained = [
            case for index, case in enumerate(cases) if index not in rejected_indices
        ]
        if not retained:
            raise ValueError("no benchmark cases fit the resident KV cache")
        if rank == 0 and skipped:
            print("[bench-capacity-skips] " + json.dumps(skipped), flush=True)
        return retained, skipped
    errors = [failures]
    if groups is not None and groups.domain.size > 1:
        errors = [None] * groups.domain.size
        groups.distributed.all_gather_object(
            errors, failures, group=groups.domain.handle
        )
    failures = [failure for values in errors if values for failure in values]
    if failures:
        raise ValueError("benchmark cache preflight failed: " + "; ".join(failures))
    return cases, []


def _rank(
    rank,
    port,
    report_path,
    model,
    checkpoint,
    case_values,
    topology,
    options,
):
    from resin.bench import (
        BenchCase,
        BenchmarkRunner,
        distributed_reducer,
        run_sweep,
    )

    if model.startswith("gpt-oss"):
        from deploy.jit_cache import KERNEL_CACHE_MOUNT, install_flashinfer_hash_cache

        # The durable Modal cache owns a fixed mounted path. Local GPU runs use
        # the user's ordinary FlashInfer cache unless that mount is configured.
        if os.environ.get("CUDA_CACHE_PATH", "").startswith(KERNEL_CACHE_MOUNT + "/"):
            install_flashinfer_hash_cache()
    spec = get_model(model)
    apple = _apple_silicon(spec)
    kind = spec.backend
    if kind == "tpu":
        export_tpu_compile_cache_env()
        import jax

        def synchronize():
            for array in jax.live_arrays():
                array.block_until_ready()

        hardware = jax.devices()[0].device_kind
    elif apple:
        import mlx.core as mx

        synchronize = mx.synchronize
        hardware = mx.device_info()["device_name"]
    else:
        torch.cuda.set_device(rank)
        synchronize = torch.cuda.synchronize
        hardware = torch.cuda.get_device_name(rank)
    groups = None
    if topology.world_size > 1:
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=topology.world_size,
            device_id=torch.device("cuda", rank),
            timeout=timedelta(minutes=30),
        )
        groups = ParallelGroups.create(topology)
    cases = [BenchCase(**case) for case in case_values]
    prompt_batches = None
    prompt_metadata = {"prompt_source_id": "deterministic-token-ids-v1"}
    if options.get("prompt_source", "sharegpt") in {"sharegpt", "saved"}:
        from resin.bench_prompts import load_prompt_artifact

        if not options.get("prompt_corpus"):
            raise ValueError("saved-prompt benchmarks require --prompt-corpus")
        artifact = load_prompt_artifact(options["prompt_corpus"])
        prompt_metadata = artifact.metadata
        replica = 0 if groups is None else groups.attn_dp.local_rank
        prompt_batches = {}
        for context in {case.context_length for case in cases}:
            batch = max(
                case.batch_size for case in cases if case.context_length == context
            )
            rows = artifact.cohort(context, batch * topology.attn_dp)
            # At every smaller B, the replicas must collectively consume the
            # first B * attention-DP rows, not separated max-batch blocks.
            prompt_batches[context] = rows[replica :: topology.attn_dp]
    prefill_budget = (
        max(case.batch_size for case in cases) * options["prefill_chunk_size"]
    )
    # Reserve real generated positions, including draft write lookahead. Context
    # lengths on the charts remain the prompt lengths recorded by the harness.
    workload = TPU_WORKLOADS.get(options.get("workload"))
    capacity = (
        workload.max_model_len
        if workload is not None
        else _context_capacity(cases, options)
    )
    if rank == 0:
        devices = hardware if kind != "cuda" else f"{topology.world_size} GPUs"
        print(f"[bench] loading {model} over {devices}", flush=True)
    started = time.perf_counter()
    raw = _runner(
        model,
        checkpoint,
        device="tpu" if kind == "tpu" else f"cuda:{rank}",
        groups=groups,
        cases=cases,
        options=options,
        context_capacity=capacity,
    )
    # A batch is a cohort per attention replica; never exceed the runner's
    # supported flattened row count when prefill spans several requests.
    prefill_budget = min(prefill_budget, raw.runner_config.max_batch_tokens)
    cases, capacity_skips = _cache_preflight(raw, cases, options, groups)
    observed = BenchmarkRunner(
        raw,
        balanced_experts=options["balanced_experts"],
    )
    synchronize()
    loaded_seconds = time.perf_counter() - started
    if rank == 0:
        print(
            f"[bench] weights ready in {loaded_seconds:.1f}s"
            + ("" if kind != "cuda" else "; capturing graphs"),
            flush=True,
        )
    started = time.perf_counter()
    if kind == "cuda":
        raw.capture_cuda_graphs()
    synchronize()
    capture_seconds = time.perf_counter() - started
    if rank == 0 and kind == "cuda":
        print(f"[bench] graphs ready in {capture_seconds:.1f}s", flush=True)
    overlap = options.get("overlap", True) and callable(getattr(raw, "enqueue", None))
    metadata = {
        **options["metadata"],
        "model": model,
        "implementation": "resin",
        "implementation_version": resin.__version__,
        "checkpoint": str(checkpoint),
        "hardware": hardware,
        "parallelism": {
            axis: getattr(topology, axis)
            for axis in ("world_size", "attn_dp", "attn_tp", "cp", "ep")
        },
        "graphs": {
            "prefill": options["prefill_graph"],
            "decode": options["decode_graph"],
        },
        "quant": "checkpoint",
        "expert_backend": options["expert_backend"],
        # Runners that choose their own execution (for example MLX, which
        # quantizes at load and has no CUDA graphs) describe it themselves.
        **getattr(raw, "benchmark_metadata", {}),
        "load_seconds": loaded_seconds,
        "capture_seconds": capture_seconds,
        "profile_graph_phases": options.get("profile_graph_phases", False),
        "overlap": overlap,
        "timing": "continuous_completions" if overlap else "synchronized_steps",
        **(
            {}
            if workload is None
            else {
                "tpu_workload": options["workload"],
                "tpu_prompt_tokens": workload.prompt,
                "tpu_output_tokens": workload.output,
                "tpu_max_model_len": workload.max_model_len,
                "tpu_decode_buckets": list(workload.decode_buckets),
            }
        ),
        "prefill_chunk_size": options["prefill_chunk_size"],
        "context_capacity": capacity,
        "max_batch_tokens": prefill_budget,
        "capacity_skipped_cases": capacity_skips,
        "cache_capacity_probes": options.get("cache_capacity_probes", []),
        "configured_batch_capacity": max(case["batch_size"] for case in case_values),
        "requested_decode_batch_catalog": sorted(
            {case["batch_size"] for case in case_values}
        ),
        "cache_capacity": asdict(raw.cache_capacity_plan)
        if getattr(raw, "cache_capacity_plan", None) is not None
        else None,
        "max_prefill_tokens": options.get("max_prefill_tokens", 131072),
        "budget_skipped_cases": options.get("budget_skipped_cases", []),
        "prompt_workload": prompt_metadata,
        "sampling": options.get("sampling", {"temperature": 0.0}),
        "sampling_filter_order": "top-p-then-top-k",
    }
    if workload is not None:
        metadata["quant"] = "fp8-w8a8"
        metadata["graphs"] = {"prefill": "xla-bucket", "decode": "xla-bucket"}
    spec = get_model(model)
    if options["draft_tokens"] and spec.assistant is not None:
        metadata.update(
            assistant_repo_id=spec.assistant.repo_id,
            assistant_revision=spec.assistant.revision,
        )
    engine_options: dict[str, Any] = dict(
        max_running_requests=max(case.batch_size for case in cases),
        context_length=capacity,
        prefix_cache=any(case.shared_prefix_tokens for case in cases),
        enable_overlap=options.get("overlap", True),
        scheduler_config=SchedulerConfig(
            max_batch_tokens=prefill_budget,
            prefill_chunk_size=options["prefill_chunk_size"],
        ),
    )
    worker = None if groups is None else DistributedWorker(observed, groups)
    if groups is not None and worker is not None and not groups.is_driver:
        worker.serve()
        os._exit(0)
    engine = (
        Engine(observed, **engine_options)
        if worker is None
        else DistributedEngine(worker, **engine_options)
    )
    try:
        prompt = None
        if prompt_batches is None:
            # Synthetic requests are an explicit reproducibility mode. Primary
            # natural-MTP curves use saved, chat-templated ShareGPT cohorts.
            generator = torch.Generator().manual_seed(41 + rank)
            prompt = torch.randint(
                1000, min(30_000, raw.vocab_size), (capacity,), generator=generator
            ).tolist()
        _repeat_sweeps(
            run_sweep,
            engine,
            cases,
            options=options,
            runner=observed,
            prompt_tokens=prompt,
            prompt_batches=prompt_batches,
            sampling=options.get("sampling"),
            retain_outputs=options.get("retain_outputs", False),
            warmup_steps=options["warmup_steps"],
            measure_steps=options["measure_steps"],
            prefill_warmup_cohorts=options.get("prefill_warmup_cohorts", 1),
            prefill_measure_cohorts=options.get("prefill_measure_cohorts", 3),
            gpu_count=topology.world_size,
            attn_dp=topology.attn_dp,
            synchronize=synchronize,
            reduce_step=None if groups is None else distributed_reducer(groups),
            metadata=metadata,
            on_result=_result_callback(report_path) if rank == 0 else None,
            trace_step=(
                None
                if options.get("trace_dir") is None
                else perfetto_trace(
                    options["trace_dir"],
                    rank,
                    metadata,
                    decode_passes=2 + int(overlap),
                    synchronize=synchronize,
                    cuda=kind == "cuda",
                )
            ),
        )
    finally:
        # Closing a poisoned domain still tells followers to stop. Preserve the
        # original failure/report if close repeats that same domain error.
        failed = engine.poisoned or sys.exc_info()[0] is not None
        try:
            engine.close()
        except Exception:
            if not failed:
                raise
    # Spawned process exit releases graph-owned NCCL communicators together.
    if groups is not None:
        os._exit(0)


def _validate_configuration(model, cases, topology, options):
    from resin.bench import BenchCase

    spec = get_model(model)
    from resin import SamplingParams

    sampling: dict[str, Any] = options.get("sampling") or {"temperature": 0.0}
    if set(sampling) - {"temperature", "top_p", "top_k", "seed"}:
        raise ValueError(
            "benchmark sampling accepts temperature, top_p, top_k and seed"
        )
    SamplingParams(max_output_tokens=1, stop_token_ids=[], **sampling)
    if options.get("trace_batch_sizes") and not options.get("trace_after_sweep"):
        raise ValueError("trace_batch_sizes requires trace_after_sweep")
    for name in ("trace_batch_sizes", "capacity_probe_batch_sizes"):
        values = options.get(name) or []
        if not isinstance(values, (list, tuple)) or any(
            type(value) is not int or value < 1 for value in values
        ):
            raise ValueError(f"{name} must contain positive integer batches")
    if options.get("prompt_source", "sharegpt") not in {
        "sharegpt",
        "saved",
        "synthetic",
    }:
        raise ValueError("prompt_source must be sharegpt, saved or synthetic")
    if options.get("prompt_source", "sharegpt") == "synthetic" and options.get(
        "prompt_corpus"
    ):
        raise ValueError("synthetic prompts cannot be combined with a saved corpus")
    draft_tokens = options["draft_tokens"]
    expert_backend = options["expert_backend"]
    prefill_chunk_size = options["prefill_chunk_size"]
    numa = options["numa"]
    for name, minimum in (
        ("repeats", 1),
        ("warmup_steps", 0),
        ("measure_steps", 1),
        ("prefill_warmup_cohorts", 0),
        ("prefill_measure_cohorts", 1),
        ("max_prefill_tokens", 0),
        ("prefill_chunk_size", 1),
        ("draft_tokens", 0),
    ):
        value = options.get(
            name,
            {
                "repeats": 1,
                "prefill_warmup_cohorts": 1,
                "prefill_measure_cohorts": 3,
                "max_prefill_tokens": 131072,
            }.get(name),
        )
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not 0 < options["gpu_memory_utilization"] < 1:
        raise ValueError("gpu_memory_utilization must be between zero and one")
    if options["balanced_experts"] and spec.family not in {
        "gpt_oss",
        "deepseek_v41",
    }:
        raise ValueError(f"{model} does not support balanced expert routing")
    if spec.family == "inkling2" and (
        draft_tokens not in (0, 7) or prefill_chunk_size % 128
    ):
        raise ValueError(
            "Inkling 2 requires zero or seven drafts and 128-token aligned prefill chunks"
        )
    if spec.family == "glm5_3_flash":
        if (
            topology.attn_tp != 1
            or topology.cp != 1
            or topology.attn_dp != topology.world_size
        ):
            raise ValueError(
                "GLM requires attention-DP=world size, attention TP1 and CP1"
            )
        if prefill_chunk_size % 64:
            raise ValueError("GLM prefill chunks must align to 64-token pages")
        if draft_tokens > 7:
            raise ValueError("GLM native MTP supports at most seven draft tokens")
    if numa not in ("auto", "off", "required"):
        raise ValueError("numa must be 'auto', 'off', or 'required'")
    if spec.backend == "tpu":
        workload_name = options.get("workload")
        if workload_name not in TPU_WORKLOADS:
            raise ValueError("TPU benchmarks require --workload 1k/1k, 1k/8k, or 8k/1k")
        workload = TPU_WORKLOADS[workload_name]
        if expert_backend != "none":
            raise ValueError(f"{model} has no expert backend")
        if draft_tokens:
            raise ValueError(f"{model} has no draft model; pass --draft-tokens 0")
        if topology.world_size != 1:
            raise ValueError(
                f"{model} runs in one process; tensor parallel is the on-chip mesh"
            )
        budget = decode_output_budget(
            warmup_steps=options["warmup_steps"],
            measure_steps=options["measure_steps"],
            draft_tokens=draft_tokens,
            overlap=options.get("overlap", True),
            trace_passes=(
                2 + int(options.get("overlap", True)) if options.get("trace_dir") else 0
            ),
        )
        if workload.prompt + budget > workload.max_model_len:
            raise ValueError(
                f"{workload_name} context {workload.max_model_len} cannot fit "
                f"prompt {workload.prompt} plus the decode window {budget}"
            )
    elif _apple_silicon(spec):
        if expert_backend != spec.expert_backend:
            raise ValueError(f"{model} uses {spec.expert_backend} experts")
    elif spec.family == "inkling2":
        if expert_backend not in ("triton", "cute-dsl"):
            raise ValueError("Inkling 2 expert backend must be triton or cute-dsl")
    elif expert_backend not in ("flashinfer", "deepgemm"):
        raise ValueError(f"unknown expert backend: {expert_backend}")
    if expert_backend == "deepgemm":
        if model != "deepseek-v41":
            raise ValueError("the DeepGEMM expert backend currently requires V4.1")
        if topology.world_size == 1:
            raise ValueError(
                "DeepGEMM sweeps require at least two ranks with explicit parallel groups"
            )
        if (
            topology.attn_tp != 1
            or topology.cp != 1
            or topology.attn_dp != topology.world_size
            or topology.ep != topology.world_size
        ):
            raise ValueError("DeepGEMM requires ADP=EP=world_size, attn_tp=1, and cp=1")
    if not cases:
        raise ValueError("the benchmark needs at least one case")
    for values in cases:
        BenchCase(**values)
    if spec.family in {"gpt_oss", "gemma4"} and options["decode_graph"] != "disabled":
        from resin.backend.cuda.graphs import DEFAULT_MAX_NUM_SEQS

        graph_capacity = (
            spec.max_batch_size if model == "gemma4-e2b" else DEFAULT_MAX_NUM_SEQS
        )
        if max(case["batch_size"] for case in cases) > graph_capacity:
            raise ValueError(
                f"{model} decode graph batch capacity is {graph_capacity}; disable decode graphs for larger cohorts"
            )
    if model.startswith("gpt-oss") and draft_tokens:
        raise ValueError("GPT-OSS has no draft model; pass --draft-tokens 0")
    if model.startswith("gpt-oss") and topology.world_size == 1:
        from resin_models_cuda.gpt_oss.flashinfer import FlashInferSM90MXFP4Kernel

        limit = FlashInferSM90MXFP4Kernel.max_tokens
        budget = max(case["batch_size"] for case in cases) * prefill_chunk_size
        if budget > limit:
            raise ValueError(
                f"single-GPU GPT-OSS prefill budget {budget} exceeds the kernel's "
                f"{limit}-token limit; reduce batch size or prefill_chunk_size"
            )


def run_benchmark(
    model: str,
    checkpoint: str | Path,
    cases: list[dict],
    *,
    parallelism: Parallelism | None = None,
    draft_tokens: int | None = None,
    balanced_experts: bool = False,
    warmup_steps: int = 5,
    measure_steps: int = 20,
    repeats: int = 1,
    prefill_warmup_cohorts: int = 1,
    prefill_measure_cohorts: int = 3,
    max_prefill_tokens: int = 131072,
    budget_skipped_cases: list[dict] | None = None,
    prefill_chunk_size: int | None = None,
    prefill_graph: str = "breakable",
    decode_graph: str = "full",
    gpu_memory_utilization: float = 0.9,
    metadata: dict | None = None,
    expert_backend: str | None = None,
    profile_graph_phases: bool = False,
    retain_outputs: bool = False,
    overlap: bool = True,
    numa: Literal["auto", "off", "required"] = "auto",
    trace_dir: str | None = None,
    trace_after_sweep: bool = False,
    trace_batch_sizes: list[int] | None = None,
    capacity_probe_batch_sizes: list[int] | None = None,
    assistant_checkpoint: str | Path | None = None,
    progress_path: str | Path | None = None,
    skip_capacity_exceeded: bool = False,
    prompt_source: str = "sharegpt",
    prompt_corpus: str | Path | None = None,
    sampling: dict | None = None,
    workload: str | None = None,
) -> list[dict]:
    """One load and graph catalog for all compatible points in this sweep.

    ``progress_path`` optionally retains a JSON array of completed cases even
    if a later case or worker fails. It must be a new file. Updates happen
    outside timing; successful results also include worker NUMA placement.
    """
    spec = get_model(model)
    cases, skipped = _prefill_budget(cases, max_prefill_tokens)
    if prefill_chunk_size is None:
        prefill_chunk_size = spec.prefill_chunk_size
    topology = parallelism or Parallelism()
    draft_tokens = spec.draft_tokens if draft_tokens is None else draft_tokens
    expert_backend = spec.expert_backend if expert_backend is None else expert_backend
    options = dict(
        draft_tokens=draft_tokens,
        balanced_experts=balanced_experts,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        repeats=repeats,
        prefill_warmup_cohorts=prefill_warmup_cohorts,
        prefill_measure_cohorts=prefill_measure_cohorts,
        max_prefill_tokens=max_prefill_tokens,
        budget_skipped_cases=[*(budget_skipped_cases or []), *skipped],
        prefill_chunk_size=prefill_chunk_size,
        prefill_graph=prefill_graph,
        decode_graph=decode_graph,
        gpu_memory_utilization=gpu_memory_utilization,
        metadata=metadata or {},
        expert_backend=expert_backend,
        profile_graph_phases=profile_graph_phases,
        retain_outputs=retain_outputs,
        overlap=overlap,
        numa=numa,
        trace_dir=trace_dir,
        trace_after_sweep=trace_after_sweep,
        trace_batch_sizes=trace_batch_sizes,
        capacity_probe_batch_sizes=capacity_probe_batch_sizes or [],
        assistant_checkpoint=None
        if assistant_checkpoint is None
        else str(assistant_checkpoint),
        skip_capacity_exceeded=skip_capacity_exceeded,
        prompt_source=prompt_source,
        prompt_corpus=None if prompt_corpus is None else str(prompt_corpus),
        workload=workload,
        sampling={
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": None,
            "seed": 41,
            **(sampling or {}),
        },
    )
    _validate_configuration(model, cases, topology, options)
    apple = _apple_silicon(spec)
    if _local_process(spec) and topology.world_size != 1:
        where = "one Apple Silicon device" if apple else "one process"
        raise ValueError(f"{model} runs on {where}")
    # Host NUMA placement applies to CUDA ranks only.
    numa = "off" if _local_process(spec) else numa
    if not _local_process(spec) and torch.cuda.device_count() < topology.world_size:
        raise ValueError(f"the sweep requires {topology.world_size} visible GPUs")
    with tempfile.TemporaryDirectory(prefix="resin-bench-") as directory:
        output = (
            Path(directory) / "results.json"
            if progress_path is None
            else Path(progress_path).expanduser().resolve()
        )
        if progress_path is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x") as stream:
                stream.write("[]")
        port = 0
        if topology.world_size > 1:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
        if apple:
            devices = ["mps"]
        elif spec.backend == "tpu":
            devices = ["tpu"]
        else:
            devices = [f"cuda:{rank}" for rank in range(topology.world_size)]
        processes = resin.process.spawn(
            _rank,
            args=(port, output, model, checkpoint, cases, topology, options),
            devices=devices,
            numa=numa,
        )
        records = json.loads(output.read_text())
        placement = {
            "mode": numa,
            "bindings": [
                None if binding is None else asdict(binding)
                for binding in processes.placements
            ],
        }
        for record in records:
            record["numa"] = placement
        if progress_path is not None:
            pending = output.with_suffix(output.suffix + ".tmp")
            pending.write_text(json.dumps(records))
            pending.replace(output)
        return records


def write_results(path: str | Path, records: list[dict]) -> None:
    """Append raw points; plotting deliberately resolves repeated points later."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")


def source_metadata() -> dict:
    """Identify the submitted source, including local edits and new source files."""

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=ROOT)

    try:
        revision = git("rev-parse", "HEAD").decode().strip()
        dirty = bool(git("status", "--porcelain"))
        source = hashlib.sha256(revision.encode())
        source.update(git("diff", "--binary", "HEAD"))
        for name in sorted(
            git("ls-files", "--others", "--exclude-standard").decode().splitlines()
        ):
            path = ROOT / name
            if path.suffix in {".py", ".rs", ".toml", ".lock", ".cu", ".cuh"}:
                source.update(name.encode())
                source.update(path.read_bytes())
        return dict(git_commit=revision, dirty=dirty, source_digest=source.hexdigest())
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit=None, dirty=None, source_digest=None)


def _integers(value: str) -> list[int]:
    try:
        values = [int(part) for part in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive integers"
        ) from None
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return list(dict.fromkeys(values))


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_SPECS, required=True)
    parser.add_argument("--backend", choices=("local", "modal"), default="local")
    parser.add_argument(
        "--workload",
        choices=tuple(TPU_WORKLOADS),
        help="TPU server shape, required for TPU presets",
    )
    parser.add_argument(
        "--prompt-source",
        choices=("sharegpt", "saved", "synthetic"),
        default="sharegpt",
        help="saved accepts custom chat artifacts; sharegpt is the default workload; synthetic reproduces older controls",
    )
    parser.add_argument(
        "--prompt-corpus",
        type=Path,
        default=os.environ.get("RESIN_BENCH_PROMPT_CORPUS"),
        help="saved chat token artifact (ShareGPT can be prepared with python -m resin.bench_prompts)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="local checkpoint directory; required for local runs",
    )
    parser.add_argument(
        "--assistant-checkpoint",
        type=Path,
        help="local assistant/draft checkpoint when required",
    )
    parser.add_argument(
        "--gpu", help="Modal GPU type; defaults to the model's serving hardware"
    )
    for axis in ("world-size", "attn-dp", "attn-tp", "cp", "ep"):
        parser.add_argument(f"--{axis}", type=int)
    parser.add_argument(
        "--phases", default="prefill,decode", help="prefill, decode, or prefill,decode"
    )
    parser.add_argument(
        "--context-lengths",
        type=_integers,
        help="prompt lengths for both phases; phase-specific options take precedence",
    )
    parser.add_argument(
        "--prefill-context-lengths",
        type=_integers,
        help="prefill prompt lengths (default: 4096,8192,16384,32768,65536)",
    )
    parser.add_argument(
        "--decode-context-lengths",
        type=_integers,
        help="initial decode context lengths (default: 8192)",
    )
    parser.add_argument(
        "--batch-sizes",
        type=_integers,
        help="requests per attention-DP replica for both phases; phase-specific options take precedence",
    )
    parser.add_argument(
        "--prefill-batch-sizes", type=_integers, help="prefill batches (default: 1)"
    )
    parser.add_argument(
        "--decode-batch-sizes",
        type=_integers,
        help="decode batches (default: 1,2,4,8,16,32,64)",
    )
    parser.add_argument("--shared-prefix-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--draft-tokens",
        type=int,
        help="draft positions; defaults to model configuration",
    )
    parser.add_argument(
        "--balanced-experts",
        action="store_true",
        help="use synthetic balanced MoE routing (off by default)",
    )
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--capacity-probe-batch-sizes",
        type=_integers,
        default=[],
        help="report full-cohort KV requirements without allocating or measuring these batches",
    )
    parser.add_argument(
        "--prefill-warmup-steps",
        dest="prefill_warmup_cohorts",
        type=int,
        default=1,
        help="complete prefill cohorts to warm up (independent of decode steps)",
    )
    parser.add_argument(
        "--prefill-measure-steps",
        dest="prefill_measure_cohorts",
        type=int,
        default=3,
        help="complete prefill cohorts to measure (independent of decode steps)",
    )
    parser.add_argument(
        "--max-prefill-tokens",
        type=int,
        default=131072,
        help="maximum context × batch per prefill cohort per attention replica; 0 disables the cap",
    )
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        help="execution chunk size, separate from prompt length (default: model preset, at least 4096; subject to kernel limits)",
    )
    parser.add_argument(
        "--prefill-graph", choices=("disabled", "breakable"), default="breakable"
    )
    parser.add_argument("--decode-graph", choices=("disabled", "full"), default="full")
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument(
        "--expert-backend", choices=("flashinfer", "deepgemm", "triton", "cute-dsl")
    )
    parser.add_argument("--profile-graph-phases", action="store_true")
    parser.add_argument("--retain-outputs", action="store_true")
    parser.add_argument(
        "--skip-capacity-exceeded",
        action="store_true",
        help="measure fitting cohorts and record KV-capacity skips instead of aborting the sweep",
    )
    parser.add_argument(
        "--overlap", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--numa", choices=("auto", "off", "required"), default="auto")
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="capture two untimed passes per case, then merge driver-rank Perfetto traces",
    )
    parser.add_argument(
        "--trace-after-sweep",
        action="store_true",
        help="finish all primary repeats, then profile fresh cohorts with identical headroom",
    )
    parser.add_argument(
        "--trace-batch-sizes",
        type=_integers,
        help="batches to profile after the sweep (requires --trace-after-sweep)",
    )
    parser.add_argument("--output", type=Path, default=Path("bench/results.jsonl"))
    parser.add_argument(
        "--plot", action="store_true", help="plot measured results after writing JSONL"
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--download-only",
        action="store_true",
        help="populate pinned checkpoints on Modal without allocating a GPU",
    )
    actions.add_argument(
        "--publish-only",
        action="store_true",
        help="publish completion markers for existing Modal checkpoint files",
    )
    return parser


def _configuration(args):
    from resin.bench import BenchCase

    spec = get_model(args.model)
    if args.backend == "modal":
        if _local_process(spec):
            raise ValueError(f"{spec.name} runs locally; use --backend local")
        validate_gpu(spec, args.gpu)
    if spec.backend == "tpu" and args.workload is None:
        raise ValueError("TPU benchmarks require --workload 1k/1k, 1k/8k, or 8k/1k")
    if spec.backend != "tpu" and args.workload is not None:
        raise ValueError("--workload is only for TPU presets")
    if args.workload is not None and any(
        (
            args.context_lengths,
            args.prefill_context_lengths,
            args.decode_context_lengths,
            args.batch_sizes,
            args.prefill_batch_sizes,
        )
    ):
        raise ValueError(
            "--workload sets the TPU prompt and context limit; "
            "only --decode-batch-sizes may vary the batch"
        )
    world = spec.world_size if args.world_size is None else args.world_size
    topology = dict(world_size=world, cp=1 if args.cp is None else args.cp)
    for axis in ("attn_dp", "attn_tp", "ep"):
        explicit = getattr(args, axis)
        default = getattr(spec, axis)
        topology[axis] = (
            explicit
            if explicit is not None
            else (
                world if spec.world_size > 1 and default == spec.world_size else default
            )
        )
    parallelism = Parallelism(**topology)
    phases = args.phases.split(",")
    if not phases or any(phase not in {"prefill", "decode"} for phase in phases):
        raise ValueError("phases must be prefill, decode, or prefill,decode")
    if args.workload is not None:
        selected = TPU_WORKLOADS[args.workload]
        contexts = {"prefill": [selected.prompt], "decode": [selected.prompt]}
        decode_batches = args.decode_batch_sizes or [selected.max_num_seqs]
        if max(decode_batches) > selected.max_num_seqs:
            raise ValueError(
                f"{args.workload} serves at most {selected.max_num_seqs} sequences"
            )
        batches = {"prefill": [1], "decode": decode_batches}
    else:
        contexts = {
            "prefill": args.prefill_context_lengths
            or args.context_lengths
            or [4096, 8192, 16384, 32768, 65536],
            "decode": args.decode_context_lengths or args.context_lengths or [8192],
        }
        batches = {
            "prefill": args.prefill_batch_sizes or args.batch_sizes or [1],
            "decode": args.decode_batch_sizes
            or args.batch_sizes
            or [1, 2, 4, 8, 16, 32, 64],
        }
    cases = [
        asdict(
            BenchCase(
                phase=phase,
                context_length=context,
                batch_size=batch,
                shared_prefix_tokens=args.shared_prefix_tokens,
            )
        )
        for phase in dict.fromkeys(phases)
        for context in contexts[phase]
        for batch in batches[phase]
    ]
    cases, budget_skips = _prefill_budget(cases, args.max_prefill_tokens)
    chunk = (
        spec.prefill_chunk_size
        if args.prefill_chunk_size is None
        else args.prefill_chunk_size
    )
    if args.prefill_chunk_size is None and spec.family == "gpt_oss" and world == 1:
        from resin_models_cuda.gpt_oss.flashinfer import FlashInferSM90MXFP4Kernel

        chunk = min(
            chunk,
            max(
                1,
                FlashInferSM90MXFP4Kernel.max_tokens
                // max(case["batch_size"] for case in cases),
            ),
        )
    options = dict(
        draft_tokens=spec.draft_tokens
        if args.draft_tokens is None
        else args.draft_tokens,
        balanced_experts=args.balanced_experts,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        repeats=args.repeats,
        trace_after_sweep=args.trace_after_sweep,
        trace_batch_sizes=args.trace_batch_sizes,
        capacity_probe_batch_sizes=args.capacity_probe_batch_sizes,
        prefill_warmup_cohorts=args.prefill_warmup_cohorts,
        prefill_measure_cohorts=args.prefill_measure_cohorts,
        max_prefill_tokens=args.max_prefill_tokens,
        budget_skipped_cases=budget_skips,
        prefill_chunk_size=chunk,
        prefill_graph=args.prefill_graph,
        decode_graph=args.decode_graph,
        gpu_memory_utilization=spec.gpu_memory_utilization
        if args.gpu_memory_utilization is None
        else args.gpu_memory_utilization,
        expert_backend=spec.expert_backend
        if args.expert_backend is None
        else args.expert_backend,
        profile_graph_phases=args.profile_graph_phases,
        retain_outputs=args.retain_outputs,
        overlap=args.overlap,
        numa=args.numa,
        skip_capacity_exceeded=args.skip_capacity_exceeded,
        prompt_source=args.prompt_source,
        prompt_corpus=args.prompt_corpus,
        workload=args.workload,
        sampling=dict(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
        ),
    )
    _validate_configuration(spec.name, cases, parallelism, options)
    return spec, cases, parallelism, options


def main(argv=None) -> None:
    parser = argument_parser()
    args = parser.parse_args(argv)
    if (
        args.model in MODEL_SPECS
        and get_model(args.model).backend == "tpu"
        and args.prompt_source == "sharegpt"
        and args.prompt_corpus is None
    ):
        args.prompt_source = "synthetic"
        print(
            "[bench] TPU workloads use synthetic token ids unless --prompt-corpus is set",
            flush=True,
        )
    if args.backend == "local" and (args.download_only or args.publish_only):
        parser.error("--download-only/--publish-only require --backend modal")
    if args.backend == "local" and args.gpu is not None:
        parser.error("--gpu selects Modal hardware; local runs use the visible devices")
    if args.backend == "local" and args.checkpoint is None:
        parser.error("--checkpoint is required for local benchmarks")
    if args.backend == "modal" and (
        args.checkpoint is not None or args.assistant_checkpoint is not None
    ):
        parser.error(
            "Modal uses the pinned model registry; local checkpoint paths require --backend local"
        )
    if (args.download_only or args.publish_only) and _local_process(
        get_model(args.model)
    ):
        parser.error(f"{args.model} runs locally; pass its checkpoint directory")
    if args.download_only or args.publish_only:
        import modal

        from deploy import modal_bench

        with modal.enable_output(), modal_bench.app.run():
            print(
                json.dumps(
                    modal_bench.download.remote(args.model, args.publish_only), indent=2
                )
            )
        return
    try:
        spec, cases, topology, options = _configuration(args)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    options["metadata"] = source_metadata()
    if args.prompt_source in {"sharegpt", "saved"}:
        from resin.bench_prompts import load_prompt_artifact

        if args.prompt_corpus is None:
            parser.error(
                "saved-prompt benchmarks require --prompt-corpus; prepare ShareGPT with python -m resin.bench_prompts"
            )
        try:
            artifact = load_prompt_artifact(args.prompt_corpus)
            for case in cases:
                artifact.cohort(
                    case["context_length"], case["batch_size"] * topology.attn_dp
                )
            if (
                artifact.metadata["tokenizer"]["revision"]
                not in spec.prompt_tokenizer_revisions
            ):
                raise ValueError(
                    "prompt artifact must use a tokenizer revision supported by this model"
                )
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))
    if args.backend == "modal":
        from uuid import uuid4

        import modal

        from deploy import modal_bench

        remote_trace_dir = f"/bench-traces/{uuid4().hex}" if args.trace_dir else None
        options["trace_dir"] = remote_trace_dir
        with modal.enable_output(), modal_bench.app.run():
            if args.prompt_source in {"sharegpt", "saved"}:
                remote_corpus = (
                    f"/prompt-corpora/{artifact.digest}/{artifact.path.name}"
                )
                with modal_bench.TRACE_VOLUME.batch_upload(force=True) as upload:
                    upload.put_file(artifact.path, remote_corpus)
                options["prompt_corpus"] = "/bench-traces" + remote_corpus
            records = modal_bench.sweep.with_options(
                gpu=f"{args.gpu or spec.gpu}:{topology.world_size}"
            ).remote(
                spec.name,
                cases,
                {
                    axis: getattr(topology, axis)
                    for axis in ("world_size", "attn_dp", "attn_tp", "cp", "ep")
                },
                options,
            )
            write_results(args.output, records)
            if remote_trace_dir:
                for path in modal_bench.download_traces(
                    remote_trace_dir, args.trace_dir
                ):
                    print(f"Perfetto trace: {path}")
    else:
        from deploy.models import require_checkpoint

        checkpoint = require_checkpoint(
            spec,
            checkpoint=args.checkpoint,
            assistant_checkpoint=args.assistant_checkpoint,
            draft_tokens=options["draft_tokens"],
        )
        local_trace_dir = None
        if args.trace_dir is not None:
            from uuid import uuid4

            local_trace_dir = args.trace_dir / uuid4().hex
        options.update(
            trace_dir=None if local_trace_dir is None else str(local_trace_dir),
            assistant_checkpoint=args.assistant_checkpoint,
        )
        # A local directory is only known to be the pinned revision when it is
        # the registry's own checkpoint path.
        options["metadata"]["checkpoint_revision"] = (
            spec.revision
            if spec.model_mount is not None and Path(checkpoint) == spec.path
            else "local"
        )
        records = run_benchmark(
            spec.name, checkpoint, cases, parallelism=topology, **options
        )
        write_results(args.output, records)
        if args.trace_dir:
            from scripts.merge_bench_traces import main as merge_main

            merge_main([str(local_trace_dir)])
    print(f"Appended {len(records)} raw points to {args.output}")
    if args.plot:
        from scripts.plot_bench import main as plot_main

        plot_main(
            [str(args.output), "--mode", "both" if "," in args.phases else args.phases]
        )


if __name__ == "__main__":
    main()
