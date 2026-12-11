"""The TPU serve wrapper forwards to Python or a queue and the server uses the registry."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from deploy.models import COMPILE_CACHE_ENV  # noqa: E402
from scripts import tpu_serve  # noqa: E402


def test_wrapper_execs_through_optional_queue(tmp_path):
    recorded = tmp_path / "argv"
    queue = tmp_path / "queue.sh"
    queue.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$@" > "$RESIN_TPU_ARGV"\n',
        encoding="utf-8",
    )
    queue.chmod(0o755)
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    fake_python.chmod(0o755)
    script = Path(tpu_serve.__file__).with_name("tpu_serve.sh")
    done = subprocess.run(
        [str(script), "--model", "qwen3-32b", "--workload", "8k/1k"],
        check=False,
        env={
            **os.environ,
            "RESIN_TPU_QUEUE": str(queue),
            "RESIN_TPU_PYTHON": str(fake_python),
            "RESIN_TPU_ARGV": str(recorded),
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    lines = recorded.read_text(encoding="utf-8").splitlines()
    assert lines[0] == str(fake_python)
    assert lines[1].endswith("tpu_serve.py")
    assert lines[2:] == ["--model", "qwen3-32b", "--workload", "8k/1k"]


def test_wrapper_uses_venv_python_directly_without_queue(tmp_path):
    recorded = tmp_path / "argv"
    venv = tmp_path / "venv"
    venv_bin = venv / "bin"
    venv_bin.mkdir(parents=True)
    fake_python = venv_bin / "python"
    fake_python.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$0" "$@" > "$RESIN_TPU_ARGV"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    script = Path(tpu_serve.__file__).with_name("tpu_serve.sh")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"RESIN_TPU_QUEUE", "RESIN_TPU_PYTHON"}
    }
    env["VIRTUAL_ENV"] = str(venv)
    env["RESIN_TPU_ARGV"] = str(recorded)
    done = subprocess.run(
        [str(script), "--model", "qwen3-32b", "--workload", "8k/1k"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    lines = recorded.read_text(encoding="utf-8").splitlines()
    assert lines[0] == str(fake_python)
    assert lines[1].endswith("tpu_serve.py")
    assert lines[2:] == ["--model", "qwen3-32b", "--workload", "8k/1k"]

    path_env = {key: value for key, value in env.items() if key != "VIRTUAL_ENV"}
    path_env["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"
    done = subprocess.run(
        [str(script), "--model", "qwen3-32b", "--workload", "1k/1k"],
        check=False,
        env=path_env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    lines = recorded.read_text(encoding="utf-8").splitlines()
    assert lines[0] == str(fake_python)
    assert lines[1].endswith("tpu_serve.py")
    assert lines[2:] == ["--model", "qwen3-32b", "--workload", "1k/1k"]


def test_wrapper_rejects_non_executable_queue(tmp_path):
    script = Path(tpu_serve.__file__).with_name("tpu_serve.sh")
    missing = tmp_path / "missing-queue.sh"
    done = subprocess.run(
        [str(script), "--help"],
        check=False,
        env={**os.environ, "RESIN_TPU_QUEUE": str(missing)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1
    assert "RESIN_TPU_QUEUE" in done.stderr


@pytest.fixture(autouse=True)
def _restore_compile_cache_env(monkeypatch):
    for name in COMPILE_CACHE_ENV:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_serve_builds_the_workload_and_keeps_prefix_cache(
    monkeypatch, tmp_path, capsys
):
    seen = {}

    def create_runner(*args, **kwargs):
        seen["runner"] = (args, kwargs)
        return type("Runner", (), {"benchmark_metadata": {"warmup_seconds": 1.5}})()

    def create_recipe(*args, **kwargs):
        seen["recipe"] = args
        return object()

    class Engine:
        closed = False
        cache_parent_capacity = 4868
        cache_layout = SimpleNamespace(
            groups=(SimpleNamespace(block_tokens=256, blocks_per_slab=1),)
        )

        def __init__(self, runner, **kwargs):
            seen["engine"] = kwargs

        def close(self):
            self.closed = True

    class Server:
        def __init__(self, engine, **kwargs):
            seen["server"] = kwargs

        def serve(self, *, host, port):
            seen["serve"] = (host, port)

    monkeypatch.setattr(tpu_serve, "create_runner", create_runner)
    monkeypatch.setattr(tpu_serve, "create_recipe", create_recipe)
    resin = cast(Any, ModuleType("resin"))
    resin.Engine = Engine
    resin.SchedulerConfig = lambda **kwargs: kwargs
    server = cast(Any, ModuleType("resin.server"))
    server.HttpServer = Server
    monkeypatch.setitem(sys.modules, "resin", resin)
    monkeypatch.setitem(sys.modules, "resin.server", server)
    checkpoint = tmp_path / "weights"
    tpu_serve.main(
        [
            "--model",
            "qwen3-32b",
            "--checkpoint",
            str(checkpoint),
            "--workload",
            "8k/1k",
            "--no-prefix-cache",
            "--port",
            "9",
        ]
    )
    kwargs = seen["runner"][1]
    assert kwargs["workload"] == "8k/1k"
    assert kwargs["context_length"] == 9216
    assert kwargs["max_batch_size"] == 320
    assert kwargs["prefill_chunk_size"] == 4096
    assert kwargs["draft_tokens"] == 0
    assert seen["engine"]["prefix_cache"] is False
    assert seen["engine"]["scheduler_config"] == {
        "max_batch_tokens": 4096,
        "prefill_chunk_size": 4096,
        "schedule_conservativeness": 1.0,
    }
    assert seen["engine"]["context_length"] == 9216
    assert seen["engine"]["max_running_requests"] == 320
    assert seen["serve"] == ("127.0.0.1", 9)
    out = capsys.readouterr().out
    assert "[serve] kv pool: 4868 slabs = 1246208 tokens" in out
    assert "warmup 1.5s" in out
    assert os.environ["JAX_COMPILATION_CACHE_DIR"]
    with pytest.raises(SystemExit):
        tpu_serve.main(["--model", "qwen3-32b", "--checkpoint", str(checkpoint)])


def test_serve_flags_override_the_chunk_and_conservativeness(monkeypatch, tmp_path):
    seen = {}

    def create_runner(*args, **kwargs):
        seen["runner"] = kwargs
        return type("Runner", (), {})()

    class Engine:
        closed = False
        cache_parent_capacity = 4868
        cache_layout = SimpleNamespace(
            groups=(SimpleNamespace(block_tokens=256, blocks_per_slab=1),)
        )

        def __init__(self, runner, **kwargs):
            seen["engine"] = kwargs

        def close(self):
            self.closed = True

    class Server:
        def __init__(self, engine, **kwargs):
            pass

        def serve(self, *, host, port):
            pass

    monkeypatch.setattr(tpu_serve, "create_runner", create_runner)
    monkeypatch.setattr(tpu_serve, "create_recipe", lambda *a, **k: object())
    resin = cast(Any, ModuleType("resin"))
    resin.Engine = Engine
    resin.SchedulerConfig = lambda **kwargs: kwargs
    server = cast(Any, ModuleType("resin.server"))
    server.HttpServer = Server
    monkeypatch.setitem(sys.modules, "resin", resin)
    monkeypatch.setitem(sys.modules, "resin.server", server)
    tpu_serve.main(
        [
            "--model",
            "qwen3-32b",
            "--checkpoint",
            str(tmp_path),
            "--workload",
            "8k/1k",
            "--schedule-conservativeness",
            "0.15",
            "--prefill-chunk-size",
            "8192",
        ]
    )
    assert seen["runner"]["prefill_chunk_size"] == 8192
    assert seen["engine"]["scheduler_config"] == {
        "max_batch_tokens": 8192,
        "prefill_chunk_size": 8192,
        "schedule_conservativeness": 0.15,
    }
