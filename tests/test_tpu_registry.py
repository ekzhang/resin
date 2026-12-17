"""The TPU preset builds a workload-shaped runner and renders with the checkpoint template."""

from __future__ import annotations

import builtins
import os
import sys
from types import ModuleType
from typing import Any, cast

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from deploy.models import (  # noqa: E402
    COMPILE_CACHE_ENV,
    TPU_COMPILE_CACHE_DIR,
    TPU_WORKLOADS,
    create_recipe,
    create_runner,
    export_tpu_compile_cache_env,
    get_model,
)


def test_workloads_are_the_published_server_shapes():
    short = TPU_WORKLOADS["1k/1k"]
    long = TPU_WORKLOADS["1k/8k"]
    prefill = TPU_WORKLOADS["8k/1k"]
    assert (short.prompt, short.output, short.max_model_len, short.decode_buckets) == (
        1024,
        1024,
        2048,
        (320,),
    )
    assert (long.prompt, long.output, long.decode_buckets) == (
        1024,
        8192,
        (96, 160, 192, 224, 288, 320),
    )
    assert (prefill.prompt, prefill.output, prefill.max_model_len) == (8192, 1024, 9216)
    assert long.max_model_len == prefill.max_model_len == 9216
    spec = get_model("qwen3-32b")
    assert spec.backend == "tpu"
    assert spec.repo_id == "Qwen/Qwen3-32B"
    assert spec.revision == "9216db5781bf21249d130ec9da846c4624c16137"
    assert spec.context_length == 9216
    assert spec.max_batch_size == 320
    assert spec.prefill_chunk_size == 4096
    assert spec.gpu_memory_utilization == 0.98
    assert spec.text_only is True


def test_tpu_factory_uses_the_workload_shape(monkeypatch, tmp_path):
    calls = {}
    mesh = object()
    model = object()
    params = object()

    def load_model(checkpoint, got_mesh):
        calls["load"] = (checkpoint, got_mesh)
        return model, params

    package = ModuleType("resin_models_tpu")
    plug = ModuleType("resin_models_tpu.qwen3")
    cast(Any, plug).load_model = load_model
    monkeypatch.setitem(sys.modules, "resin_models_tpu", package)
    monkeypatch.setitem(sys.modules, "resin_models_tpu.qwen3", plug)

    class Runner:
        def __init__(self, got_model, got_params, **kwargs):
            calls["runner"] = (got_model, got_params, kwargs)

    monkeypatch.setattr("resin.backend.tpu.mesh.make_mesh", lambda: mesh)
    monkeypatch.setattr("resin.backend.tpu.runner.TpuRunner", Runner)
    spec = get_model("qwen3-32b")
    checkpoint = tmp_path / "qwen3"
    create_runner(
        spec,
        checkpoint,
        device="tpu",
        context_length=9216,
        max_batch_size=320,
        prefill_chunk_size=4096,
        draft_tokens=0,
        workload="1k/8k",
    )
    assert calls["load"] == (checkpoint, mesh)
    got_model, got_params, kwargs = calls["runner"]
    assert got_model is model and got_params is params
    assert kwargs["mesh"] is mesh
    assert kwargs["max_seq_len"] == 9216
    assert kwargs["max_num_seqs"] == 320
    assert kwargs["max_batch_tokens"] == 4096
    assert kwargs["memory_utilization"] == 0.98
    assert kwargs["buckets"].decode_seqs == (
        8,
        16,
        32,
        64,
        96,
        128,
        160,
        192,
        224,
        256,
        288,
        320,
    )
    assert kwargs["buckets"].prefill_tokens[-1] == 4096
    create_runner(
        spec,
        checkpoint,
        device="tpu",
        context_length=2048,
        max_batch_size=320,
        prefill_chunk_size=4096,
        draft_tokens=0,
        workload="1k/1k",
    )
    assert calls["runner"][2]["max_seq_len"] == 2048
    assert calls["runner"][2]["buckets"].decode_seqs == (8, 16, 32, 64, 128, 256, 320)
    with pytest.raises(ValueError, match="2048"):
        create_runner(
            spec,
            checkpoint,
            device="tpu",
            context_length=9216,
            max_batch_size=320,
            prefill_chunk_size=4096,
            draft_tokens=0,
            workload="1k/1k",
        )
    with pytest.raises(ValueError, match="draft"):
        create_runner(
            spec,
            checkpoint,
            device="tpu",
            context_length=9216,
            max_batch_size=320,
            prefill_chunk_size=4096,
            draft_tokens=1,
            workload="1k/8k",
        )
    with pytest.raises(ValueError, match="one process"):
        create_runner(
            spec,
            checkpoint,
            device="tpu",
            groups=object(),
            context_length=9216,
            max_batch_size=320,
            prefill_chunk_size=4096,
            draft_tokens=0,
            workload="1k/8k",
        )


def test_qwen3_recipe_uses_the_checkpoint_template(tmp_path):
    from test_qwen3_recipe import MARKERS
    from test_recipe import _byte_tokenizer

    from resin.recipe import Message, NativeRecipe, Role, Text

    tokenizer = _byte_tokenizer()
    tokenizer.add_special_tokens(list(MARKERS))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    recipe = create_recipe(get_model("qwen3-32b"), tmp_path)
    assert type(recipe) is NativeRecipe
    assert recipe.stop_token_ids == [
        tokenizer.token_to_id("<|im_end|>"),
        tokenizer.token_to_id("<|endoftext|>"),
    ]
    prompt = recipe.render([Message(Role.USER, [Text("Hello")])])
    text = tokenizer.decode(
        [int(token) for token in prompt.token_ids], skip_special_tokens=False
    )
    assert text == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"


def test_compile_cache_env_is_exported_and_overridable(monkeypatch):
    for name in COMPILE_CACHE_ENV:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    export_tpu_compile_cache_env()
    assert os.environ["JAX_COMPILATION_CACHE_DIR"] == TPU_COMPILE_CACHE_DIR
    assert os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "0"
    assert os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] == "-1"
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "/elsewhere")
    export_tpu_compile_cache_env()
    assert os.environ["JAX_COMPILATION_CACHE_DIR"] == "/elsewhere"


def test_bench_exports_the_compile_cache_before_importing_jax(monkeypatch):
    from scripts import bench

    class Stop(Exception):
        pass

    for name in COMPILE_CACHE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "jax", raising=False)

    seen: dict[str, str | None] = {}
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "jax":
            seen.update({key: os.environ.get(key) for key in COMPILE_CACHE_ENV})
            raise Stop
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(Stop):
        bench._rank(0, 0, None, "qwen3-32b", None, [], None, {})
    assert seen == {
        "JAX_COMPILATION_CACHE_DIR": TPU_COMPILE_CACHE_DIR,
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
    }
