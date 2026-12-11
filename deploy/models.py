"""Pinned model configuration shared by serving and benchmark launchers.

This module has no Modal or CUDA imports. Model-specific constructor differences
live here; launchers share checkpoint handling and runtime lifecycle code.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deploy.checkpoint_cache import (
    checkpoint_inventory,
    checkpoint_is_complete,
    publish_checkpoint,
)


@dataclass(frozen=True, kw_only=True)
class Checkpoint:
    repo_id: str
    revision: str
    directory: str
    required_files: tuple[str, ...] = ("config.json", "tokenizer.json")
    patterns: tuple[str, ...] = (
        "*.json",
        "*.jinja",
        "*.model",
        "tokenizer*",
        "model*.safetensors",
        "merges.txt",
        "vocab.json",
    )


@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    name: str
    family: str
    checkpoint: Checkpoint
    gpu: str
    # "cuda" presets run on Modal or local NVIDIA GPUs. "mlx" presets run
    # locally on Apple Silicon. "tpu" presets run locally on a TPU host from
    # an explicit checkpoint directory.
    backend: str = "cuda"
    model_mount: str | None = None
    model_volume: str | None = None
    model_volume_version: int = 1
    kernel_mount: str | None = None
    kernel_volume: str | None = None
    kernel_volume_version: int = 1
    assistant: Checkpoint | None = None
    world_size: int = 1
    attn_dp: int = 1
    attn_tp: int = 1
    ep: int = 1
    context_length: int = 131_072
    max_batch_size: int = 128
    prefill_chunk_size: int = 8192
    draft_tokens: int = 0
    gpu_memory_utilization: float = 0.9
    expert_backend: str = "flashinfer"
    memory: int = 256 * 1024
    enable_anthropic: bool = True
    image_warmup: bool = False
    text_only: bool = False
    recipe: str | None = None

    @property
    def repo_id(self) -> str:
        return self.checkpoint.repo_id

    @property
    def revision(self) -> str:
        return self.checkpoint.revision

    @property
    def prompt_tokenizer_revisions(self) -> tuple[str, ...]:
        if self.family == "inkling2":
            # Inkling 2 Small and Mini share the h200k token IDs.
            return (self.revision,) + tuple(
                spec.revision
                for spec in MODEL_SPECS.values()
                if spec.family == self.family and spec.revision != self.revision
            )
        return (self.revision,)

    @property
    def mount(self) -> Path:
        if self.model_mount is None:
            raise ValueError(f"{self.name} has no managed checkpoint volume")
        return Path(self.model_mount)

    @property
    def path(self) -> Path:
        return self.mount / self.checkpoint.directory / self.revision

    @property
    def assistant_path(self) -> Path | None:
        if self.assistant is None:
            return None
        return self.mount / self.assistant.directory / self.assistant.revision


MODEL_SPECS = {
    f"gpt-oss-{size}": ModelSpec(
        name=f"gpt-oss-{size}",
        family="gpt_oss",
        checkpoint=Checkpoint(
            repo_id=f"openai/gpt-oss-{size}", revision=revision, directory=size
        ),
        model_mount="/models/resin-gpt-oss",
        model_volume="resin-gpt-oss-models-v2",
        model_volume_version=2,
        kernel_mount="/cache/resin-kernels",
        kernel_volume="resin-kernel-cache-v2",
        kernel_volume_version=2,
        gpu="H200",
        world_size=world_size,
        attn_tp=world_size,
        gpu_memory_utilization=0.95,
    )
    for size, revision, world_size in (
        ("20b", "6cee5e81ee83917806bbde320786a8fb61efebee", 1),
        ("120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a", 2),
    )
}
MODEL_SPECS.update(
    {
        "gemma4-e2b": ModelSpec(
            name="gemma4-e2b",
            family="gemma4",
            checkpoint=Checkpoint(
                repo_id="google/gemma-4-E2B-it",
                revision="3e22461f65e89153144f8adb70e3b8c2cc9845a7",
                directory="bf16",
                required_files=(
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                ),
            ),
            assistant=Checkpoint(
                repo_id="google/gemma-4-E2B-it-assistant",
                revision="2d874ef7d29f9a30599a1e4b3c1cbc9595f005df",
                directory="assistant",
                required_files=("config.json",),
                patterns=("config.json", "model.safetensors"),
            ),
            model_mount="/models/resin-gemma4-e2b",
            model_volume="resin-gemma4-e2b-models-v1",
            kernel_mount="/cache/resin-gemma4-e2b",
            kernel_volume="resin-gemma4-e2b-kernels-v1",
            gpu="A100-80GB",
            context_length=131072,
            max_batch_size=256,
            draft_tokens=3,
            gpu_memory_utilization=0.90,
            memory=128 * 1024,
        ),
        "glm53-flash": ModelSpec(
            name="glm53-flash",
            family="glm5_3_flash",
            checkpoint=Checkpoint(
                repo_id="nvidia/GLM-5.3-Flash-NVFP4",
                revision="da920bb0b9f4a06727223a349e55468e38352348",
                directory="nvfp4",
                required_files=(
                    "config.json",
                    "hf_quant_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "generation_config.json",
                ),
            ),
            model_mount="/models/resin-glm5-3-flash",
            model_volume="resin-glm5-3-flash-nvfp4-models-v1",
            kernel_mount="/kernel-cache/resin-glm5-3-flash",
            kernel_volume="resin-glm5-3-flash-kernels-v1",
            gpu="B200",
            world_size=4,
            attn_dp=4,
            ep=4,
            # Full decode graphs scan this sparse-index capacity even for short
            # requests. Keep a practical serving window with room for an 8K
            # prefix checkpoint and its continuation, rather than allocating
            # the checkpoint's 1M architectural limit at startup.
            context_length=16384,
            max_batch_size=8,
            gpu_memory_utilization=0.65,
            image_warmup=True,
        ),
        "deepseek-v41": ModelSpec(
            name="deepseek-v41",
            family="deepseek_v41",
            checkpoint=Checkpoint(
                repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1017",
                revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
                directory="flash-1017",
                required_files=(
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "inference/config.json",
                ),
                patterns=("*.json", "model*.safetensors", "inference/config.json"),
            ),
            model_mount="/models/deepseek",
            model_volume="resin-deepseek-v4-models-v1",
            kernel_mount="/kernel-cache/.cache",
            kernel_volume="resin-deepseek-v4-kernels-v2",
            gpu="B300",
            world_size=4,
            attn_dp=4,
            ep=4,
            context_length=1_048_576,
            max_batch_size=32,
            draft_tokens=3,
            gpu_memory_utilization=0.85,
            image_warmup=True,
            expert_backend="deepgemm",
        ),
        "gemma4-31b": ModelSpec(
            name="gemma4-31b",
            family="gemma4",
            checkpoint=Checkpoint(
                repo_id="nvidia/Gemma-4-31B-IT-NVFP4",
                revision="4135a98a9b728a548947683219633b25682223ac",
                directory="",
                required_files=(
                    "config.json",
                    "generation_config.json",
                    "hf_quant_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "processor_config.json",
                    "chat_template.jinja",
                ),
            ),
            assistant=Checkpoint(
                repo_id="google/gemma-4-31B-it-assistant",
                revision="627c5ec1458b9086b841a91e0512fd31fd2fbbf1",
                directory="assistant",
                required_files=("config.json",),
                patterns=("config.json", "model.safetensors"),
            ),
            model_mount="/models/resin-gemma4",
            model_volume="resin-gemma4-models-v1",
            kernel_mount="/cache/resin-gemma4",
            kernel_volume="resin-gemma4-kernels-v1",
            gpu="RTX-PRO-6000",
            context_length=262_144,
            draft_tokens=3,
            gpu_memory_utilization=0.95,
            memory=128 * 1024,
            image_warmup=True,
        ),
        "qwen38-27b": ModelSpec(
            name="qwen38-27b",
            family="qwen3_5",
            checkpoint=Checkpoint(
                repo_id="RadixArk/Qwen3.8-27B-NVFP4",
                revision="554ebba9b5f1b79dc11246341960360e6ef05ef4",
                directory="",
                required_files=(
                    "config.json",
                    "generation_config.json",
                    "hf_quant_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "preprocessor_config.json",
                    "video_preprocessor_config.json",
                ),
            ),
            model_mount="/models/resin-qwen3-5",
            model_volume="resin-qwen3-5-nvfp4-models-v1",
            kernel_mount="/kernel-cache/resin-qwen3-5",
            kernel_volume="resin-qwen3-5-kernels-v2",
            gpu="B200",
            context_length=32_768,
            max_batch_size=32,
            draft_tokens=2,
            gpu_memory_utilization=0.70,
            memory=128 * 1024,
            image_warmup=True,
        ),
        "qwen35-08b-mlx": ModelSpec(
            name="qwen35-08b-mlx",
            family="qwen3_5",
            checkpoint=Checkpoint(
                repo_id="mlx-community/Qwen3.5-0.8B-8bit",
                revision="87e768fbfa03994095f3d14527c80c5ae70c5758",
                directory="",
                required_files=(
                    "config.json",
                    "chat_template.jinja",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "processor_config.json",
                    "preprocessor_config.json",
                    "video_preprocessor_config.json",
                ),
            ),
            backend="mlx",
            gpu="Apple-Silicon",
            expert_backend="none",
            context_length=262_144,
            max_batch_size=4,
            gpu_memory_utilization=0.60,
            recipe="qwen3_5",
        ),
        "qwen35-08b-mtp-mlx": ModelSpec(
            name="qwen35-08b-mtp-mlx",
            family="qwen3_5",
            checkpoint=Checkpoint(
                repo_id="Qwen/Qwen3.5-0.8B",
                revision="2fc06364715b967f1860aea9cf38778875588b17",
                directory="",
                required_files=(
                    "config.json",
                    "chat_template.jinja",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "preprocessor_config.json",
                    "video_preprocessor_config.json",
                ),
            ),
            backend="mlx",
            gpu="Apple-Silicon",
            expert_backend="none",
            context_length=262_144,
            max_batch_size=4,
            draft_tokens=1,
            gpu_memory_utilization=0.60,
            recipe="qwen3_5",
        ),
        "qwen38-27b-mlx": ModelSpec(
            name="qwen38-27b-mlx",
            family="qwen3_5",
            checkpoint=Checkpoint(
                repo_id="Qwen/Qwen3.8-27B",
                revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                directory="",
                required_files=(
                    "config.json",
                    "chat_template.jinja",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "preprocessor_config.json",
                    "video_preprocessor_config.json",
                ),
            ),
            backend="mlx",
            gpu="M4-Max",
            expert_backend="none",
            context_length=262_144,
            max_batch_size=16,
            draft_tokens=2,
            gpu_memory_utilization=0.95,
            recipe="qwen3_5",
        ),
        "ornith10-35b-mlx": ModelSpec(
            name="ornith10-35b-mlx",
            family="qwen3_5_moe",
            checkpoint=Checkpoint(
                repo_id="ornith-ai/Ornith-1.0-35B",
                revision="5df2ed3f675c7beaa490328cc70bb573b65fb660",
                directory="",
                required_files=(
                    "config.json",
                    "chat_template.jinja",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "preprocessor_config.json",
                ),
            ),
            # Apple Silicon (MLX) runner: BF16 weights quantized to 8-bit at load.
            backend="mlx",
            gpu="M4-Max",
            expert_backend="mlx-gather-qmm",
            context_length=262_144,
            max_batch_size=32,
            gpu_memory_utilization=0.95,
            recipe="ornith",
            text_only=True,
        ),
        "inkling2-mini-mlx": ModelSpec(
            name="inkling2-mini-mlx",
            family="inkling2",
            checkpoint=Checkpoint(
                repo_id="thinkingmachines/Inkling-2-Mini",
                revision="ed40e7da625f594fc9c4990f5f66be24873c22d7",
                directory="",
                required_files=(
                    "config.json",
                    "model.safetensors.index.json",
                    "hf_quant_config.json",
                    "tokenizer.json",
                    "processor_config.json",
                ),
            ),
            # Target model and vision tower on Apple Silicon; experts stay NVFP4/MXFP8.
            backend="mlx",
            gpu="Apple-Silicon",
            expert_backend="mlx-gather-qmm",
            context_length=1_048_576,
            max_batch_size=8,
            gpu_memory_utilization=0.95,
        ),
        "inkling2-small": ModelSpec(
            name="inkling2-small",
            family="inkling2",
            checkpoint=Checkpoint(
                repo_id="thinkingmachines/Inkling-2-Small",
                revision="2ad1157016e1aac77b6ff1b770e7c05229403134",
                directory="target",
                required_files=(
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "mtp.safetensors",
                ),
                patterns=(
                    "*.json",
                    "*.jinja",
                    "*.model",
                    "tokenizer*",
                    "model*.safetensors",
                    "mtp.safetensors",
                    "merges.txt",
                    "vocab.json",
                ),
            ),
            model_mount="/models/resin-inkling2",
            model_volume="resin-inkling2-models-v1",
            kernel_mount="/kernel-cache/resin-inkling2",
            kernel_volume="resin-inkling2-kernels-v1",
            gpu="B300",
            world_size=2,
            attn_tp=2,
            ep=2,
            expert_backend="cute-dsl",
            context_length=1_048_576,
            max_batch_size=256,
            draft_tokens=7,
            image_warmup=True,
        ),
        "inkling2-mini": ModelSpec(
            name="inkling2-mini",
            family="inkling2",
            checkpoint=Checkpoint(
                repo_id="thinkingmachines/Inkling-2-Mini",
                revision="ed40e7da625f594fc9c4990f5f66be24873c22d7",
                directory="mini",
                required_files=(
                    "config.json",
                    "model.safetensors.index.json",
                    "hf_quant_config.json",
                    "tokenizer.json",
                    "processor_config.json",
                    "mtp.safetensors",
                ),
                patterns=(*Checkpoint.patterns, "mtp.safetensors"),
            ),
            model_mount="/models/resin-inkling2",
            model_volume="resin-inkling2-models-v1",
            kernel_mount="/kernel-cache/resin-inkling2",
            kernel_volume="resin-inkling2-kernels-v1",
            gpu="B300",
            expert_backend="cute-dsl",
            context_length=1_048_576,
            max_batch_size=256,
            draft_tokens=7,
            image_warmup=True,
        ),
        # BF16 checkpoint, quantized to FP8 at load. The three InferenceX
        # shapes differ by context limit and decode buckets; see TPU_WORKLOADS.
        "qwen3-32b": ModelSpec(
            name="qwen3-32b",
            family="qwen3",
            checkpoint=Checkpoint(
                repo_id="Qwen/Qwen3-32B",
                revision="9216db5781bf21249d130ec9da846c4624c16137",
                directory="",
                required_files=(
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                ),
            ),
            backend="tpu",
            gpu="tpu7x",
            context_length=9216,
            max_batch_size=320,
            prefill_chunk_size=4096,
            draft_tokens=0,
            gpu_memory_utilization=0.98,
            expert_backend="none",
            text_only=True,
            enable_anthropic=False,
        ),
    }
)


@dataclass(frozen=True, slots=True)
class TpuWorkload:
    """One InferenceX server shape for the Qwen3-32B TPU preset.

    ``prompt + output`` is the server context limit. ``decode_buckets`` are
    that server's vLLM compilation sizes. ``_tpu_buckets`` unions them with the
    ``(8, 16, ..., max_num_seqs)`` ladder from ``ShapeBuckets.powers_of_two``, as
    vLLM does, so low concurrency does not pad to the first listed size. bench.py
    measures a short decode window inside the limit; it does not generate
    ``output`` tokens.
    """

    prompt: int
    output: int
    max_model_len: int
    decode_buckets: tuple[int, ...]
    max_num_seqs: int = 320
    max_batch_tokens: int = 4096

    def __post_init__(self) -> None:
        if self.prompt + self.output != self.max_model_len:
            raise ValueError("max_model_len must equal prompt + output")
        if not self.decode_buckets or self.decode_buckets[-1] != self.max_num_seqs:
            raise ValueError("the largest decode bucket must hold max_num_seqs")


# 1k/1k uses the short server. 1k/8k and 8k/1k share the 9216-token server
# and Google's compilation sizes.
TPU_WORKLOADS = {
    "1k/1k": TpuWorkload(1024, 1024, 2048, (320,)),
    "1k/8k": TpuWorkload(1024, 8192, 9216, (96, 160, 192, 224, 288, 320)),
    "8k/1k": TpuWorkload(8192, 1024, 9216, (96, 160, 192, 224, 288, 320)),
}


TPU_COMPILE_CACHE_DIR = os.path.expanduser("~/.cache/resin/jax-compile")
COMPILE_CACHE_ENV = (
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
)


def export_tpu_compile_cache_env() -> None:
    """Point JAX's persistent compile cache at a directory, keeping any override.

    The TPU runner leaves JAX configuration alone, and JAX reads these variables
    when it is imported, so call this before the first JAX import.
    """

    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", TPU_COMPILE_CACHE_DIR)
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")


def get_model(model: str | ModelSpec) -> ModelSpec:
    if isinstance(model, ModelSpec):
        return model
    try:
        return MODEL_SPECS[model]
    except KeyError:
        raise ValueError(
            f"unknown model {model!r}; choose from {', '.join(MODEL_SPECS)}"
        ) from None


def validate_gpu(model: str | ModelSpec, gpu: str | None = None) -> str:
    """Keep hardware overrides within the preset's compiled-kernel architecture."""
    spec = get_model(model)
    selected = spec.gpu if gpu is None else gpu
    supported = ("H100", "H200") if spec.family == "gpt_oss" else (spec.gpu,)
    if selected not in supported:
        raise ValueError(
            f"{spec.name} uses a GPU-specific kernel configuration; "
            f"choose {', '.join(supported)} (got {selected!r})"
        )
    return selected


def checkpoint_parts(spec: ModelSpec):
    """Yield each checkpoint with its managed path, or None for local presets."""
    managed = spec.model_mount is not None
    yield spec.checkpoint, spec.path if managed else None
    if spec.assistant is not None:
        yield spec.assistant, spec.assistant_path if managed else None


def download_checkpoint(model: str | ModelSpec, *, metadata_only: bool = False) -> dict:
    """Download missing files and publish identical inventories for every launcher.

    Complete existing volumes are adopted without downloading their weight bodies.
    The caller owns Modal volume reload/commit, so this also works on local paths.
    """
    spec = get_model(model)
    started, inventory, cache_hit = time.perf_counter(), {}, True
    for checkpoint, path in checkpoint_parts(spec):
        if path is None:
            raise ValueError(f"{spec.name} runs locally and has no managed volume")
        try:
            checkpoint_inventory(path, required_files=checkpoint.required_files)
        except RuntimeError:
            if metadata_only:
                raise
            from huggingface_hub import snapshot_download

            cache_hit = False
            path.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                checkpoint.repo_id,
                revision=checkpoint.revision,
                local_dir=path,
                allow_patterns=list(checkpoint.patterns),
            )
        files = publish_checkpoint(
            path,
            checkpoint.repo_id,
            checkpoint.revision,
            required_files=checkpoint.required_files,
        )
        inventory.update(
            {
                str(path.relative_to(spec.mount) / name): size
                for name, size in files.items()
            }
        )
    return dict(
        model=spec.name,
        repo_id=spec.repo_id,
        revision=spec.revision,
        path=str(spec.path),
        cache_hit=cache_hit,
        metadata_only=metadata_only,
        files=len(inventory),
        bytes=sum(inventory.values()),
        elapsed_s=time.perf_counter() - started,
    )


def require_checkpoint(
    model: str | ModelSpec,
    *,
    checkpoint: str | Path | None = None,
    assistant_checkpoint: str | Path | None = None,
    draft_tokens: int | None = None,
) -> Path:
    """Require a published volume, or validate explicitly supplied local weights."""
    spec = get_model(model)
    for part, path in checkpoint_parts(spec):
        if part is spec.assistant and draft_tokens == 0:
            continue
        override = assistant_checkpoint if part is spec.assistant else checkpoint
        if override is not None:
            checkpoint_inventory(Path(override), required_files=part.required_files)
        elif path is None:
            raise ValueError(f"{spec.name} runs locally; pass its checkpoint directory")
        elif not checkpoint_is_complete(
            path, part.repo_id, part.revision, required_files=part.required_files
        ):
            raise FileNotFoundError(
                f"incomplete {spec.name} checkpoint: run the download command (or --publish-only for existing files)"
            )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return Path(checkpoint) if checkpoint is not None else spec.path


def image_environment(model: str | ModelSpec) -> dict[str, str]:
    spec = get_model(model)
    if spec.backend != "cuda":
        return {}
    if spec.family == "gpt_oss":
        from deploy.jit_cache import KERNEL_CACHE_ENV

        return {
            **KERNEL_CACHE_ENV,
            "MAX_JOBS": "12",
            "CMAKE_BUILD_PARALLEL_LEVEL": "12",
        }
    from deploy.jit_cache import CUDA_KERNEL_ABI

    root = f"{spec.kernel_mount}/{CUDA_KERNEL_ABI}" if spec.kernel_mount else None
    cache_env = (
        {
            "CUTE_DSL_CACHE_DIR": f"{root}/cute-dsl",
            "QUACK_CACHE_ENABLED": "1",
            "QUACK_CACHE_DIR": f"{root}/quack",
        }
        if root is not None
        else {}
    )
    if spec.family == "gemma4":
        if spec.name == "gemma4-e2b":
            return {
                **cache_env,
                "TORCH_CUDA_ARCH_LIST": "8.0",
                "FLASHINFER_CUDA_ARCH_LIST": "8.0",
                "TRITON_CACHE_DIR": f"{root}/triton",
                "FLASHINFER_WORKSPACE_BASE": f"{root}/flashinfer",
            }
        return {
            **cache_env,
            "TORCH_CUDA_ARCH_LIST": "12.0",
            "FLASHINFER_CUDA_ARCH_LIST": "12.0",
        }
    env = {
        **cache_env,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRITON_CACHE_DIR": f"{root}/triton",
        "CUDA_TILE_CACHE_DIR": f"{root}/cutile-python",
    }
    if spec.family == "deepseek_v41":
        return {
            **env,
            "DG_JIT_CACHE_DIR": f"{root}/deep_gemm",
            "TILELANG_CACHE_DIR": f"{root}/tilelang",
            "FLASHINFER_WORKSPACE_BASE": "/tmp/resin-flashinfer-build",
        }
    arch = "10.3a" if spec.family == "inkling2" else "10.0a"
    env.update(
        {
            "TORCH_CUDA_ARCH_LIST": arch,
            "FLASHINFER_CUDA_ARCH_LIST": arch,
            "FLASHINFER_WORKSPACE_BASE": f"{root}/flashinfer",
            "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1",
            "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": f"{root}/flash-attention-4",
            "FLASH_ATTENTION_ARCH": "sm_" + arch.replace(".", ""),
        }
    )
    if spec.family == "inkling2":
        env.update(CUTE_DSL_ARCH="sm_103a")
    else:
        env.update(
            CUDA_CACHE_PATH=f"{root}/cuda",
            CUDA_TILE_CACHE_DIR=f"{root}/cuda-tile",
            TORCHINDUCTOR_CACHE_DIR=f"{root}/torchinductor",
        )
    return env


def prepare_runtime(model: str | ModelSpec) -> None:
    spec = get_model(model)
    if spec.kernel_mount:
        from deploy.jit_cache import scope_host_object_caches

        scope_host_object_caches(spec.kernel_mount)
    if spec.family == "gpt_oss":
        from deploy.jit_cache import (
            ensure_kernel_cache_dirs,
            install_flashinfer_hash_cache,
        )

        ensure_kernel_cache_dirs()
        install_flashinfer_hash_cache()
    elif spec.kernel_mount:
        for key, value in image_environment(spec).items():
            if value.startswith(spec.kernel_mount + "/"):
                Path(value).mkdir(parents=True, exist_ok=True)


def _tpu_buckets(workload: TpuWorkload, max_batch_tokens: int):
    from resin.backend.tpu.buckets import ShapeBuckets

    base = ShapeBuckets.powers_of_two(
        max_num_seqs=workload.max_num_seqs, max_batch_tokens=max_batch_tokens
    )
    return ShapeBuckets(
        decode_seqs=(*base.decode_seqs, *workload.decode_buckets),
        prefill_tokens=base.prefill_tokens,
    )


def _create_tpu_runner(
    spec: ModelSpec,
    checkpoint: str | Path | None,
    *,
    context_length: int,
    max_batch_size: int,
    prefill_chunk_size: int,
    draft_tokens: int,
    gpu_memory_utilization: float | None,
    groups,
    expert_backend: str | None,
    assistant_checkpoint: str | Path | None,
    workload: str | None,
):
    """Build a mesh and wrap the family plug-in in ``TpuRunner``.

    The plug-in exports ``load_model(checkpoint, mesh) -> (model, params)``.
    Qwen3 lives at ``resin_models_tpu.qwen3``.
    """

    if workload not in TPU_WORKLOADS:
        raise ValueError("a TPU preset requires workload " + ", ".join(TPU_WORKLOADS))
    selected = TPU_WORKLOADS[workload]
    if context_length != selected.max_model_len:
        raise ValueError(
            f"{workload} serves {selected.max_model_len} tokens, not {context_length}"
        )
    if max_batch_size > selected.max_num_seqs:
        raise ValueError(f"{workload} serves at most {selected.max_num_seqs} sequences")
    if draft_tokens:
        raise ValueError(f"{spec.name} has no draft model; use draft_tokens=0")
    if groups is not None:
        raise ValueError(
            f"{spec.name} runs in one process; tensor parallel is the on-chip mesh"
        )
    if assistant_checkpoint is not None:
        raise ValueError(f"{spec.name} has no assistant checkpoint")
    if expert_backend not in (None, "none"):
        raise ValueError(f"{spec.name} has no expert backend")
    if prefill_chunk_size < 1:
        raise ValueError("prefill_chunk_size must be positive")
    if checkpoint is None:
        raise ValueError(f"{spec.name} runs locally; pass its checkpoint directory")
    checkpoint = Path(checkpoint)
    if spec.family != "qwen3":
        raise ValueError(f"no TPU plug-in for {spec.family}")
    try:
        from resin_models_tpu.qwen3 import load_model
    except ImportError as error:
        raise ImportError(
            "qwen3-32b needs resin_models_tpu.qwen3.load_model from the TPU plug-in"
        ) from error
    from resin.backend.tpu.mesh import make_mesh
    from resin.backend.tpu.runner import TpuRunner

    batch_tokens = max(prefill_chunk_size, selected.max_batch_tokens)
    mesh = make_mesh()
    model, params = load_model(checkpoint, mesh)
    memory = (
        spec.gpu_memory_utilization
        if gpu_memory_utilization is None
        else gpu_memory_utilization
    )
    return TpuRunner(
        model,
        params,
        mesh=mesh,
        max_seq_len=selected.max_model_len,
        max_num_seqs=selected.max_num_seqs,
        max_batch_tokens=batch_tokens,
        prefill_chunk_size=prefill_chunk_size,
        buckets=_tpu_buckets(selected, batch_tokens),
        memory_utilization=memory,
    )


def create_runner(
    model: str | ModelSpec,
    checkpoint: str | Path | None = None,
    *,
    device,
    groups=None,
    context_length: int,
    max_batch_size: int,
    prefill_chunk_size: int,
    draft_tokens: int,
    prefill_graph: str = "breakable",
    decode_graph: str = "full",
    gpu_memory_utilization: float | None = None,
    decode_batch_sizes=None,
    expert_backend: str | None = None,
    profile_graph_phases: bool = False,
    assistant_checkpoint: str | Path | None = None,
    workload: str | None = None,
):
    """Construct one runner with model-specific cache geometry and draft support."""
    spec = get_model(model)
    if spec.backend == "tpu":
        return _create_tpu_runner(
            spec,
            checkpoint,
            context_length=context_length,
            max_batch_size=max_batch_size,
            prefill_chunk_size=prefill_chunk_size,
            draft_tokens=draft_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            groups=groups,
            expert_backend=expert_backend,
            assistant_checkpoint=assistant_checkpoint,
            workload=workload,
        )
    checkpoint = spec.path if checkpoint is None else Path(checkpoint)
    assistant = (
        spec.assistant_path
        if assistant_checkpoint is None
        else Path(assistant_checkpoint)
    )
    memory = (
        spec.gpu_memory_utilization
        if gpu_memory_utilization is None
        else gpu_memory_utilization
    )
    if spec.backend == "mlx":
        if assistant_checkpoint is not None:
            raise ValueError("MLX takes no separate assistant checkpoint")
        if groups is not None:
            raise ValueError("the MLX runner executes on one Apple Silicon device")
        if expert_backend not in (None, spec.expert_backend):
            raise ValueError(f"{spec.name} uses expert_backend={spec.expert_backend!r}")
        # MLX has no CUDA graphs or graph batch catalog; graph options and
        # decode_batch_sizes do not apply. The batch limit sizes live state.
        mlx_options: dict[str, Any] = dict(
            memory_utilization=memory,
            max_seq_len=context_length,
            max_batch_size=max_batch_size,
            prefill_chunk_size=prefill_chunk_size,
            include_vision=not spec.text_only,
        )
        match spec.family:
            case "inkling2":
                if draft_tokens:
                    raise ValueError("the Inkling MLX runner requires draft_tokens=0")
                from resin_models_mlx.inkling2 import Inkling2MlxRunner

                return Inkling2MlxRunner(checkpoint, **mlx_options)
            case "qwen3_5" | "qwen3_5_moe":
                from resin_models_mlx.qwen3_5 import Qwen35MlxRunner

                return Qwen35MlxRunner(
                    checkpoint, speculative_draft_tokens=draft_tokens, **mlx_options
                )
            case _:
                raise ValueError(f"unsupported MLX model family: {spec.family}")
    common: dict[str, Any] = dict(
        device=device, cuda_graph_prefill=prefill_graph, cuda_graph_decode=decode_graph
    )
    page_tokens = {"gpt_oss": 128, "gemma4": 64}.get(spec.family, 1)
    width = (context_length + page_tokens - 1) // page_tokens
    if decode_batch_sizes is None:
        from resin.backend.cuda.graphs import default_decode_graph_shapes

        shapes = default_decode_graph_shapes(
            width,
            speculative=bool(draft_tokens)
            and spec.family not in {"glm5_3_flash", "inkling2"},
            max_batch_size=max_batch_size,
        )
    else:
        shapes = tuple((batch, width) for batch in sorted(set(decode_batch_sizes)))
    common["cuda_graph_decode_shapes"] = shapes if decode_graph != "disabled" else ()
    if spec.family == "gpt_oss":
        if draft_tokens:
            raise ValueError("GPT-OSS has no draft model; use draft_tokens=0")
        from resin_models_cuda.gpt_oss.cuda import GptOssCudaRunner

        class Runner(GptOssCudaRunner):
            pass

        Runner.prefill_chunk_size = prefill_chunk_size
        return Runner(
            checkpoint,
            parallel_groups=groups,
            gpu_memory_utilization=memory,
            **common,
        )
    if spec.family == "deepseek_v41":
        from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner

        return DeepSeekV41CudaRunner(
            checkpoint,
            parallel_groups=groups,
            max_seq_len=context_length,
            max_batch_size=max_batch_size,
            speculative_draft_tokens=draft_tokens,
            prefill_chunk_size=prefill_chunk_size,
            expert_backend=expert_backend or spec.expert_backend,
            profile_graph_phases=profile_graph_phases,
            gpu_memory_utilization=memory,
            **common,
        )
    if spec.family == "glm5_3_flash":
        from resin_models_cuda.glm5_3_flash.cuda import Glm53FlashCudaRunner

        return Glm53FlashCudaRunner(
            checkpoint,
            parallel_groups=groups,
            max_seq_len=context_length,
            max_batch_size=max_batch_size,
            prefill_chunk_size=prefill_chunk_size,
            speculative_draft_tokens=draft_tokens,
            gpu_memory_utilization=memory,
            profile_graph_phases=profile_graph_phases,
            **common,
        )
    if spec.family == "gemma4":
        if spec.name == "gemma4-e2b":
            from resin_models_cuda.gemma4.edge_cuda import Gemma4EdgeCudaRunner

            return Gemma4EdgeCudaRunner(
                checkpoint,
                parallel_groups=groups,
                assistant_model=assistant if draft_tokens else None,
                speculative_draft_tokens=draft_tokens,
                prefill_chunk_size=prefill_chunk_size,
                static_memory_fraction=memory,
                **common,
            )
        from resin_models_cuda.gemma4.cuda import Gemma4CudaRunner

        return Gemma4CudaRunner(
            checkpoint,
            parallel_groups=groups,
            assistant_model=assistant if draft_tokens else None,
            speculative_draft_tokens=draft_tokens,
            prefill_chunk_size=prefill_chunk_size,
            static_memory_fraction=memory,
            **common,
        )
    if spec.family == "qwen3_5":
        from resin_models_cuda.qwen3_5.cuda import Qwen3_5CudaRunner

        return Qwen3_5CudaRunner(
            checkpoint,
            parallel_groups=groups,
            max_seq_len=context_length,
            max_batch_size=max_batch_size,
            speculative_draft_tokens=draft_tokens,
            prefill_chunk_size=prefill_chunk_size,
            gpu_memory_utilization=memory,
            kv_cache_dtype="fp8",
            **common,
        )
    if spec.family == "inkling2":
        from resin_models_cuda.inkling2.cuda import Inkling2CudaRunner

        if expert_backend not in (None, "triton", "cute-dsl"):
            raise ValueError("Inkling 2 expert backend must be triton or cute-dsl")
        return Inkling2CudaRunner(
            checkpoint,
            max_seq_len=context_length,
            max_batch_size=max_batch_size,
            parallel_groups=groups,
            speculative_draft_tokens=draft_tokens,
            prefill_chunk_size=prefill_chunk_size,
            gpu_memory_utilization=memory,
            expert_backend=expert_backend or spec.expert_backend,
            fused_attention_prologue=True,
            **common,
        )
    raise ValueError(f"unsupported runner family: {spec.family}")


def create_recipe(
    model: str | ModelSpec, checkpoint: str | Path | None = None, *, runner=None
):
    from resin.recipe import get_native_recipe

    spec = get_model(model)
    path = spec.path if checkpoint is None else Path(checkpoint)
    if spec.family in {"qwen3", "deepseek_v41", "glm5_3_flash"}:
        from tokenizers import Tokenizer

        return get_native_recipe(
            spec.family, Tokenizer.from_file(str(path / "tokenizer.json"))
        )
    if spec.family == "inkling2":
        from tokenizers import Tokenizer

        # The native recipe takes the checkpoint's image settings directly.
        processor_config = path / "processor_config.json"
        options: dict[str, Any] = {}
        if processor_config.is_file():
            config = json.loads(processor_config.read_text())
            options["media_config"] = config["image_processor"]
        if spec.text_only:
            options["text_only"] = True
        return get_native_recipe(
            spec.family,
            Tokenizer.from_file(str(path / "tokenizer.json")),
            **options,
        )
    if spec.family == "gpt_oss":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        return get_native_recipe(spec.family, tokenizer, reasoning_effort="medium")
    if spec.name == "gemma4-e2b":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        options = (
            {"stop_token_ids": runner.config.eos_token_ids}
            if runner is not None
            else {}
        )
        return get_native_recipe(
            "gemma4", tokenizer, empty_thought_prefix=False, **options
        )
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    options = (
        {"stop_token_ids": runner.config.eos_token_ids}
        if spec.family == "gemma4" and runner is not None
        else {}
    )
    if spec.backend == "mlx":
        options["text_only"] = spec.text_only
    name = spec.recipe or ("qwen3_8" if spec.family == "qwen3_5" else spec.family)
    return get_native_recipe(name, processor, **options)
