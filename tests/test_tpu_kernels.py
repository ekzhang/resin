"""Contract, numerical-parity, sharding and compilation-stability tests for TPU kernels."""

from __future__ import annotations

import functools
import importlib
import os
from typing import Any, Literal

import numpy as np
import pytest

if "TPU_VISIBLE_CHIPS" not in os.environ:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from resin.backend.tpu.compilation import CompilationCounter  # noqa: E402
from resin.backend.tpu.kernels import (  # noqa: E402
    half_swap_perm,
    slice_rope_cache_128,
)
from resin.backend.tpu.kernels._rpa_v3_pallas import align_to  # noqa: E402
from resin.backend.tpu.kernels.collective_fp8_matmul import (  # noqa: E402
    local_fp8_row_matmul_async_rs,
    sharded_fp8_row_matmul_async_ar,
)
from resin.backend.tpu.kernels.fp8_matmul import (  # noqa: E402
    Fp8MatmulTileSizes,
    fp8_matmul,
    fp8_matmul_prequantized,
    pallas_fp8_gate_up_swiglu,
    pallas_fp8_gate_up_swiglu_quant,
    pallas_fp8_matmul,
    quantize_fp8_act,
    quantize_fp8_weight,
    quantize_fp8_with_absmax,
    sharded_fp8_gate_up_swiglu,
    sharded_fp8_matmul,
    sharded_fp8_matmul_all_gather,
    sharded_fp8_matmul_reduce_scatter,
    xla_fp8_matmul,
)
from resin.backend.tpu.kernels.norm_rope import (  # noqa: E402
    apply_rope,
    build_rope_cache,
    fused_add_rms_norm,
    fused_add_rms_norm_fp8_quant,
    pallas_fp8_qkv_norm_rope_pack,
    pallas_qkv_norm_rope_pack,
    pallas_unpack_attn_fp8_quant,
    rms_norm,
    rms_norm_fp8_quant,
    sharded_fp8_qkv_norm_rope_pack,
)
from resin.backend.tpu.kernels.ragged_paged_attention import (  # noqa: E402
    RpaCase,
    get_default_block_sizes,
    get_kv_cache_shape,
    prepare_inputs,
    quantize_kv,
    ragged_paged_attention,
)
from resin.backend.tpu.mesh import make_mesh  # noqa: E402


def _bf16(
    rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0
) -> jax.Array:
    return jnp.asarray(rng.standard_normal(shape) * scale, dtype=jnp.bfloat16)


def _put(mesh: Mesh, x: jax.Array, spec: P) -> jax.Array:
    return jax.device_put(x, NamedSharding(mesh, spec))


def _make_poisoned_cache(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    kv_dtype: jnp.dtype,
    *,
    fill_clean: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nan_val = np.asarray(jnp.full((), jnp.nan, dtype=kv_dtype))
    if fill_clean:
        clean = np.array(
            quantize_kv(
                jnp.asarray(rng.standard_normal(shape) * 0.25, jnp.float32), kv_dtype
            ),
            copy=True,
        )
        clean[0] = 0
        poisoned = clean.copy()
        poisoned[-1] = nan_val
    else:
        clean = np.zeros(shape, dtype=kv_dtype)
        poisoned = np.full(shape, nan_val, dtype=kv_dtype)
        poisoned[0] = 0
    return clean, poisoned, nan_val


def _reference_rpa(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    kv_cache: np.ndarray,
    kv_lens: np.ndarray,
    page_indices: np.ndarray,
    cu_q_lens: np.ndarray,
    distribution: np.ndarray,
    *,
    sm_scale: float,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    use_causal_mask: bool = True,
    update_kv_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy reference for ragged paged attention v3."""
    q = np.asarray(queries, dtype=np.float32)
    _, q_heads, head_dim = q.shape
    kv_heads = keys.shape[1]
    group_size = q_heads // kv_heads
    cache = np.array(kv_cache, copy=True)
    _, page_size, rows, packing, padded_dim = cache.shape
    pages_per_seq = page_indices.shape[0] // kv_lens.shape[0]

    cache_dtype = kv_cache.dtype
    if keys.dtype != cache_dtype:
        bound = float(jnp.finfo(cache_dtype).max)
        k_stored = np.asarray(
            jnp.clip(
                jnp.asarray(keys, jnp.float32) / (k_scale or 1.0), -bound, bound
            ).astype(cache_dtype)
        )
        v_stored = np.asarray(
            jnp.clip(
                jnp.asarray(values, jnp.float32) / (v_scale or 1.0), -bound, bound
            ).astype(cache_dtype)
        )
    else:
        k_stored, v_stored = np.asarray(keys), np.asarray(values)

    out = np.zeros_like(q)
    for seq in range(int(distribution[2])):
        q_start, q_end = int(cu_q_lens[seq]), int(cu_q_lens[seq + 1])
        q_len, kv_len = q_end - q_start, int(kv_lens[seq])
        prefix_len = kv_len - q_len
        table = page_indices[seq * pages_per_seq : (seq + 1) * pages_per_seq]

        if update_kv_cache:
            for t in range(q_len):
                pos = prefix_len + t
                slot = np.zeros((rows * packing, padded_dim), dtype=cache_dtype)
                for h in range(kv_heads):
                    slot[2 * h, :head_dim] = k_stored[q_start + t, h]
                    slot[2 * h + 1, :head_dim] = v_stored[q_start + t, h]
                cache[int(table[pos // page_size]), pos % page_size] = slot.reshape(
                    rows, packing, padded_dim
                )

        hist_k = np.zeros((kv_len, kv_heads, head_dim), dtype=np.float32)
        hist_v = np.zeros((kv_len, kv_heads, head_dim), dtype=np.float32)
        for pos in range(kv_len):
            unpacked = cache[int(table[pos // page_size]), pos % page_size].reshape(
                rows * packing, padded_dim
            )
            for h in range(kv_heads):
                hist_k[pos, h] = unpacked[2 * h, :head_dim].astype(np.float32)
                hist_v[pos, h] = unpacked[2 * h + 1, :head_dim].astype(np.float32)

        q_seq = q[q_start:q_end].copy()
        if q_scale is not None:
            q_bound = float(jnp.finfo(cache_dtype).max)
            q_seq = np.asarray(
                jnp.clip(jnp.asarray(q_seq) / q_scale, -q_bound, q_bound)
                .astype(cache_dtype)
                .astype(np.float32)
            )

        k_rep, v_rep = (
            np.repeat(hist_k, group_size, axis=1),
            np.repeat(hist_v, group_size, axis=1),
        )
        scores = np.einsum("qhd,khd->hqk", q_seq, k_rep) * sm_scale
        if k_scale is not None:
            scores *= k_scale
        if q_scale is not None:
            scores *= q_scale
        if soft_cap is not None:
            scores = soft_cap * np.tanh(scores / soft_cap)
        if use_causal_mask:
            q_pos, k_pos = (
                prefix_len + np.arange(q_len)[:, None],
                np.arange(kv_len)[None, :],
            )
            mask = q_pos >= k_pos
            if sliding_window is not None:
                mask &= q_pos - k_pos < sliding_window
            scores = np.where(mask[None, :, :], scores, -1e30)

        probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)
        seq_out = np.einsum("hqk,khd->qhd", probs, v_rep)
        if v_scale is not None:
            seq_out *= v_scale
        out[q_start:q_end] = seq_out

    return np.asarray(jnp.asarray(out).astype(queries.dtype)), cache


def _run_and_check_rpa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    cache: jax.Array,
    ref_cache: np.ndarray,
    kv_lens: np.ndarray,
    flat_pages: np.ndarray,
    cu_q: np.ndarray,
    dist: np.ndarray,
    valid_tokens: int,
    *,
    sm_scale: float,
    atol: float = 3e-2,
    k_scale: float | None = None,
    v_scale: float | None = None,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    **rpa_kwargs: Any,
) -> tuple[jax.Array, np.ndarray]:
    out, new_cache = ragged_paged_attention(
        q,
        k,
        v,
        cache,
        jnp.asarray(kv_lens),
        jnp.asarray(flat_pages),
        jnp.asarray(cu_q),
        jnp.asarray(dist),
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        **rpa_kwargs,
    )
    ref_out, next_ref_cache = _reference_rpa(
        np.asarray(q),
        np.asarray(k),
        np.asarray(v),
        ref_cache,
        kv_lens,
        flat_pages,
        cu_q,
        dist,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )
    out_f32 = np.asarray(out[:valid_tokens], np.float32)
    assert not np.any(np.isnan(out_f32))
    np.testing.assert_allclose(
        out_f32, np.asarray(ref_out[:valid_tokens], np.float32), rtol=2e-2, atol=atol
    )
    return new_cache, next_ref_cache


def _qwix_reference_fp8_w8a8(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Independent Qwix symmetric absmax FP8 W8A8 reference (x: [T, K], w: [N, K])."""
    tiny, qmax = float(np.sqrt(np.finfo(np.float32).tiny)), 448.0

    def _q(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = arr.astype(np.float32)
        s = np.max(np.abs(f), axis=-1, keepdims=True) / qmax
        s = np.where(s < tiny, 1.0, s)
        return np.asarray(
            jnp.asarray(np.clip(f / s, -qmax, qmax)).astype(jnp.float8_e4m3fn),
            np.float32,
        ), s

    xq, xs = _q(x)
    wq, ws = _q(w)
    return np.asarray(jnp.asarray((xq @ wq.T) * xs * ws.T, dtype=jnp.bfloat16))


class TestRaggedPagedAttention:
    def test_kv_cache_shape_interleaves_kv_and_pads_head_dim(self) -> None:
        assert get_kv_cache_shape(37, 256, 4, 128, jnp.float8_e4m3fn) == (
            37,
            256,
            2,
            4,
            128,
        )
        assert get_kv_cache_shape(16, 128, 4, 64, jnp.bfloat16) == (16, 128, 4, 2, 128)

    @pytest.mark.parametrize("kv_dtype", [jnp.bfloat16, jnp.float8_e4m3fn])
    @pytest.mark.parametrize(
        "head_dim,interpret", [(64, False), (128, False), (128, True)]
    )
    def test_prefill_and_decode_across_page_boundaries(
        self, kv_dtype: jnp.dtype, head_dim: int, interpret: bool
    ) -> None:
        rng = np.random.default_rng(42)
        page_size, total_pages, max_seqs, pages_per_seq, max_tokens = 8, 20, 4, 4, 32
        q_heads, kv_heads = 8, 2
        sm_scale = head_dim**-0.5
        k_scale = 0.5 if kv_dtype == jnp.float8_e4m3fn else None
        v_scale = 0.25 if kv_dtype == jnp.float8_e4m3fn else None
        atol = 3e-2 if kv_dtype == jnp.float8_e4m3fn else 2e-2
        extra: dict[str, Any] = (
            {
                "d_block_sizes": (1, 8, 1, 8),
                "m_block_sizes": (4, 8, 2, 8),
                "interpret": True,
            }
            if interpret
            else {}
        )

        cache_np = np.zeros(
            get_kv_cache_shape(total_pages, page_size, kv_heads, head_dim, kv_dtype),
            dtype=kv_dtype,
        )
        q, k, v = (
            _bf16(rng, (max_tokens, q_heads, head_dim)),
            quantize_kv(
                _bf16(rng, (max_tokens, kv_heads, head_dim)), kv_dtype, k_scale
            ),
            quantize_kv(
                _bf16(rng, (max_tokens, kv_heads, head_dim)), kv_dtype, v_scale
            ),
        )
        pages = np.zeros((max_seqs, pages_per_seq), dtype=np.int32)
        pages[0, :3], pages[1, :2] = [3, 11, 14], [7, 9]
        flat_pages = pages.reshape(-1)

        cache_jax, ref_cache = _run_and_check_rpa(
            q,
            k,
            v,
            jnp.asarray(cache_np),
            cache_np,
            np.array([11, 7, 0, 0], np.int32),
            flat_pages,
            np.array([0, 11, 18, 18, 18], np.int32),
            np.array([0, 0, 2], np.int32),
            18,
            sm_scale=sm_scale,
            atol=atol,
            k_scale=k_scale,
            v_scale=v_scale,
            **extra,
        )
        np.testing.assert_array_equal(np.asarray(cache_jax[0], np.float32), 0.0)

        # Decode steps crossing page boundaries (seq 1: len 7 -> 8 -> 9 on page_size=8).
        for step in (1, 2):
            cache_jax, ref_cache = _run_and_check_rpa(
                _bf16(rng, (8, q_heads, head_dim)),
                _bf16(rng, (8, kv_heads, head_dim)),
                _bf16(rng, (8, kv_heads, head_dim)),
                cache_jax,
                ref_cache,
                np.array([11 + step, 7 + step, 0, 0], np.int32),
                flat_pages,
                np.array([0, 1, 2, 2, 2], np.int32),
                np.array([2, 2, 2], np.int32),
                2,
                sm_scale=sm_scale,
                atol=atol,
                k_scale=k_scale,
                v_scale=v_scale,
                **extra,
            )

    def test_interpret_update_kv_cache_false_reads_cached_kv_without_oob(self) -> None:
        rng = np.random.default_rng(20261207)
        q_heads, kv_heads, head_dim, page_size = 4, 2, 128, 8
        sm_scale = head_dim**-0.5
        cache_np = np.zeros(
            get_kv_cache_shape(4, page_size, kv_heads, head_dim, jnp.bfloat16),
            dtype=jnp.bfloat16,
        )
        q = _bf16(rng, (4, q_heads, head_dim))
        k = _bf16(rng, (4, kv_heads, head_dim))
        v = _bf16(rng, (4, kv_heads, head_dim))
        kv_lens = np.array([4, 0], np.int32)
        pages = np.array([1, 0, 0, 0], np.int32)
        cu_q_lens = np.array([0, 4, 4], np.int32)
        dist = np.array([0, 0, 1], np.int32)

        # Populate the cache first, then attend with update_kv_cache=False in interpret mode.
        populated_cache, ref_cache = _run_and_check_rpa(
            q,
            k,
            v,
            jnp.asarray(cache_np),
            cache_np,
            kv_lens,
            pages,
            cu_q_lens,
            dist,
            4,
            sm_scale=sm_scale,
            atol=2e-2,
            d_block_sizes=(1, 8, 1, 8),
            m_block_sizes=(4, 8, 2, 8),
            interpret=True,
        )
        out, untouched_cache = ragged_paged_attention(
            q,
            k,
            v,
            populated_cache,
            jnp.asarray(kv_lens),
            jnp.asarray(pages),
            jnp.asarray(cu_q_lens),
            jnp.asarray(dist),
            sm_scale=sm_scale,
            d_block_sizes=(1, 8, 1, 8),
            m_block_sizes=(4, 8, 2, 8),
            update_kv_cache=False,
            interpret=True,
        )
        ref_out, _ = _reference_rpa(
            np.asarray(q),
            np.asarray(k),
            np.asarray(v),
            ref_cache,
            kv_lens,
            pages,
            cu_q_lens,
            dist,
            sm_scale=sm_scale,
            update_kv_cache=False,
        )
        np.testing.assert_allclose(
            np.asarray(out, np.float32), ref_out, rtol=1e-2, atol=2e-2
        )
        np.testing.assert_array_equal(
            np.asarray(untouched_cache), np.asarray(populated_cache)
        )

    def test_nan_page_tails_sliding_window_soft_cap_and_idle_batch(self) -> None:
        rng = np.random.default_rng(7)
        q_heads, kv_heads, head_dim = 4, 2, 128
        sm_scale = head_dim**-0.5
        dirty = np.full(
            get_kv_cache_shape(8, 8, kv_heads, head_dim, jnp.bfloat16),
            np.nan,
            dtype=np.float32,
        )
        dirty[0] = 0.0
        kv_cache = jnp.asarray(dirty, dtype=jnp.bfloat16)
        q, k, v = (
            _bf16(rng, (16, q_heads, head_dim)),
            _bf16(rng, (16, kv_heads, head_dim)),
            _bf16(rng, (16, kv_heads, head_dim)),
        )

        updated, _ = _run_and_check_rpa(
            q,
            k,
            v,
            kv_cache,
            np.asarray(kv_cache),
            np.array([11, 0], np.int32),
            np.array([2, 5, 0, 0], np.int32),
            np.array([0, 11, 11], np.int32),
            np.array([0, 0, 1], np.int32),
            11,
            sm_scale=sm_scale,
            atol=2e-2,
            sliding_window=4,
            soft_cap=30.0,
            d_block_sizes=(1, 8, 1, 8),
            m_block_sizes=(4, 16, 4, 8),
            interpret=True,
        )
        idle_out, idle_cache = ragged_paged_attention(
            q,
            k,
            v,
            updated,
            jnp.zeros((2,), jnp.int32),
            jnp.zeros((4,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            sm_scale=sm_scale,
            d_block_sizes=(1, 8, 1, 8),
            m_block_sizes=(4, 16, 4, 8),
            interpret=True,
        )
        assert idle_out.shape == q.shape
        np.testing.assert_array_equal(
            np.asarray(idle_cache[2, :8], np.float32),
            np.asarray(updated[2, :8], np.float32),
        )

    def test_no_recompilation_when_request_lengths_and_pages_change(self) -> None:
        @functools.partial(jax.jit, donate_argnums=(3,))
        def step(q, k, v, cache, kv_lens, pages, cu_q_lens, dist):
            return ragged_paged_attention(
                q,
                k,
                v,
                cache,
                kv_lens,
                pages,
                cu_q_lens,
                dist,
                sm_scale=128**-0.5,
                d_block_sizes=(1, 16, 1, 16),
                m_block_sizes=(4, 16, 4, 16),
                interpret=True,
            )

        cache = jnp.zeros(
            get_kv_cache_shape(16, 16, 2, 128, jnp.float8_e4m3fn), jnp.float8_e4m3fn
        )
        q, k, v = (
            jnp.ones((8, 4, 128), jnp.bfloat16),
            jnp.ones((8, 2, 128), jnp.float8_e4m3fn),
            jnp.ones((8, 2, 128), jnp.float8_e4m3fn),
        )
        pages = np.zeros((4, 2), dtype=np.int32)
        pages[0], pages[1], pages[2] = [1, 2], [3, 4], [5, 6]
        flat_pages = jnp.asarray(pages.reshape(-1))
        batches = [
            (
                jnp.asarray(lens, jnp.int32),
                jnp.asarray([0] + [min(i, n) for i in range(1, 5)], jnp.int32),
                jnp.array([n, n, n], jnp.int32),
            )
            for n, lens in [(1, [5, 0, 0, 0]), (3, [12, 19, 3, 0]), (2, [31, 8, 0, 0])]
        ]

        counter = CompilationCounter()
        try:
            warm = None
            for kv_lens, cu, dist in batches:
                out, cache = step(q, k, v, cache, kv_lens, flat_pages, cu, dist)
                out.block_until_ready()
                warm = counter.count if warm is None else warm
                assert warm > 0 and counter.count == warm
        finally:
            counter.close()

    def test_shard_map_across_mesh_matches_single_device_oracle(self) -> None:
        devices = jax.devices()
        tp = min(len(devices), 2)
        mesh = Mesh(np.array(devices[:tp]), ("tp",))
        rng = np.random.default_rng(99)
        q_heads, kv_heads, head_dim = 8, 4, 128
        loc = get_kv_cache_shape(12, 16, kv_heads // tp, head_dim, jnp.float8_e4m3fn)
        cache_np = np.zeros(
            (loc[0], loc[1], loc[2] * tp, loc[3], loc[4]), dtype=jnp.float8_e4m3fn
        )
        q_bf, k_bf, v_bf = (
            _bf16(rng, (16, q_heads, head_dim)),
            _bf16(rng, (16, kv_heads, head_dim)),
            _bf16(rng, (16, kv_heads, head_dim)),
        )

        h_sh, c_sh = (
            NamedSharding(mesh, P(None, "tp", None)),
            NamedSharding(mesh, P(None, None, "tp", None, None)),
        )
        kv_lens, pages, cu_q, dist = (
            jnp.array([9, 5], jnp.int32),
            jnp.array([1, 0, 2, 0], jnp.int32),
            jnp.array([0, 9, 14], jnp.int32),
            jnp.array([0, 0, 2], jnp.int32),
        )
        sharded_fn = jax.jit(
            jax.shard_map(
                functools.partial(
                    ragged_paged_attention,
                    sm_scale=head_dim**-0.5,
                    k_scale=0.5,
                    v_scale=0.5,
                ),
                mesh=mesh,
                in_specs=(
                    P(None, "tp", None),
                    P(None, "tp", None),
                    P(None, "tp", None),
                    P(None, None, "tp", None, None),
                    P(),
                    P(),
                    P(),
                    P(),
                ),
                out_specs=(P(None, "tp", None), P(None, None, "tp", None, None)),
                check_vma=False,
            ),
            donate_argnums=(3,),
        )
        out, _ = sharded_fn(
            jax.device_put(q_bf, h_sh),
            jax.device_put(k_bf, h_sh),
            jax.device_put(v_bf, h_sh),
            jax.device_put(jnp.asarray(cache_np), c_sh),
            kv_lens,
            pages,
            cu_q,
            dist,
        )
        ref_out, _ = _reference_rpa(
            np.asarray(q_bf),
            np.asarray(k_bf),
            np.asarray(v_bf),
            cache_np,
            np.asarray(kv_lens),
            np.asarray(pages),
            np.asarray(cu_q),
            np.asarray(dist),
            sm_scale=head_dim**-0.5,
            k_scale=0.5,
            v_scale=0.5,
        )
        np.testing.assert_allclose(
            np.asarray(out[:14], np.float32),
            np.asarray(ref_out[:14], np.float32),
            rtol=2e-2,
            atol=3e-2,
        )

    @pytest.mark.parametrize("pages_per_seq", [1, 9, 37])
    @pytest.mark.parametrize("page_size", [16, 128, 256])
    def test_default_block_sizes_are_always_page_aligned_and_divisible(
        self, pages_per_seq: int, page_size: int
    ) -> None:
        for case in (RpaCase.DECODE, RpaCase.PREFILL, RpaCase.MIXED):
            b = get_default_block_sizes(
                jnp.bfloat16,
                jnp.float8_e4m3fn,
                actual_num_q_heads=32,
                actual_num_kv_heads=4,
                head_dim=128,
                page_size=page_size,
                max_num_tokens=4096,
                max_num_seqs=320,
                pages_per_seq=pages_per_seq,
                case=case,
                tpu_version=7,
            )
            assert b["bq_sz"] % b["bq_csz"] == 0 and b["bkv_sz"] % b["bkv_csz"] == 0
            assert b["bkv_sz"] % page_size == 0 and b["bkv_csz"] % page_size == 0


class TestBatchedRpa:
    @pytest.mark.parametrize("kv_dtype", [jnp.bfloat16, jnp.float8_e4m3fn])
    def test_batched_decode_ragged_batches_and_page_boundaries(
        self, kv_dtype: jnp.dtype
    ) -> None:
        rng = np.random.default_rng(4242)
        fp8 = kv_dtype == jnp.float8_e4m3fn
        k_scale, v_scale = (0.5, 0.25) if fp8 else (None, None)
        atol = 3e-2 if fp8 else 2e-2
        page_size, pages_per_seq, max_seqs = 8, 4, 64
        total_pages = max_seqs * pages_per_seq + 4
        q_heads, kv_heads, head_dim = 8, 2, 128
        sm_scale = head_dim**-0.5

        cache_shape = get_kv_cache_shape(
            total_pages, page_size, kv_heads, head_dim, kv_dtype
        )
        clean_cache, poisoned, nan_val = _make_poisoned_cache(
            rng, cache_shape, kv_dtype
        )

        pages = np.full((max_seqs, pages_per_seq), total_pages - 1, dtype=np.int32)
        full_kv_lens = np.zeros(max_seqs, dtype=np.int32)
        next_page = 1
        for s in range(max_seqs):
            kv_l = int(1 + (s * 7 + 5) % 29)
            full_kv_lens[s] = kv_l
            used_p = (kv_l + page_size - 1) // page_size
            pages[s, :used_p] = np.arange(next_page, next_page + used_p, dtype=np.int32)
            if kv_l % page_size != 0:
                poisoned[next_page + used_p - 1, kv_l % page_size :] = nan_val
            next_page += used_p

        q, k, v = (
            _bf16(rng, (max_seqs, q_heads, head_dim)),
            _bf16(rng, (max_seqs, kv_heads, head_dim)),
            _bf16(rng, (max_seqs, kv_heads, head_dim)),
        )
        flat_pages_jax, cache_jax = (
            jnp.asarray(pages.reshape(-1)),
            jnp.asarray(poisoned),
        )
        steps = []
        for b_live in (1, 9, 32, 64, 0):
            kv_lens = np.zeros(max_seqs, dtype=np.int32)
            kv_lens[:b_live] = full_kv_lens[:b_live]
            cu_q = np.array(
                [min(i, b_live) for i in range(max_seqs + 1)], dtype=np.int32
            )
            dist = np.array([b_live, b_live, b_live], dtype=np.int32)
            steps.append(
                (
                    b_live,
                    kv_lens,
                    cu_q,
                    dist,
                    jnp.asarray(kv_lens),
                    jnp.asarray(cu_q),
                    jnp.asarray(dist),
                )
            )

        outputs = []
        counter = CompilationCounter()
        try:
            warm = None
            for b_live, kv_lens, cu_q, dist, kvl_j, cu_j, dist_j in steps:
                out, upd_cache = ragged_paged_attention(
                    q,
                    k,
                    v,
                    cache_jax,
                    kvl_j,
                    flat_pages_jax,
                    cu_j,
                    dist_j,
                    sm_scale=sm_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    d_block_sizes=(1, 8, 1, 8),
                    use_batched_decode=True,
                    disable_bounds_checks=False,
                    disable_semaphore_checks=False,
                    interpret=True,
                )
                out.block_until_ready()
                warm = counter.count if warm is None else warm
                assert counter.count == warm
                outputs.append((b_live, kv_lens, cu_q, dist, out, upd_cache))
        finally:
            counter.close()

        for b_live, kv_lens, cu_q, dist, out, upd_cache in outputs:
            if b_live == 0:
                np.testing.assert_array_equal(np.asarray(upd_cache[0], np.float32), 0.0)
                continue
            ref_out, ref_cache = _reference_rpa(
                np.asarray(q),
                np.asarray(k),
                np.asarray(v),
                clean_cache,
                kv_lens,
                pages.reshape(-1),
                cu_q,
                dist,
                sm_scale=sm_scale,
                k_scale=k_scale,
                v_scale=v_scale,
            )
            out_f32 = np.asarray(out[:b_live], np.float32)
            assert not np.any(np.isnan(out_f32))
            np.testing.assert_allclose(
                out_f32, np.asarray(ref_out[:b_live], np.float32), rtol=2e-2, atol=atol
            )
            for s in (0, b_live // 2, b_live - 1):
                pos = int(kv_lens[s]) - 1
                pg, off = int(pages[s, pos // page_size]), pos % page_size
                np.testing.assert_array_equal(
                    np.asarray(upd_cache[pg, off], np.float32),
                    np.asarray(ref_cache[pg, off], np.float32),
                )

    def test_batched_decode_runtime_switch_zero_recompile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rpa_mod = importlib.import_module(
            "resin.backend.tpu.kernels.ragged_paged_attention"
        )
        monkeypatch.setattr(rpa_mod, "get_tpu_version", lambda: 7)
        monkeypatch.setattr(
            rpa_mod.pltpu,
            "get_tpu_info",
            lambda: type(
                "I",
                (),
                {
                    "smem_capacity_bytes": 1024 * 1024,
                    "vmem_capacity_bytes": 64 * 1024 * 1024,
                },
            )(),
        )
        rng = np.random.default_rng(2030)
        seq_bucket, pps, page_size = 32, 18, 256
        total_pages = seq_bucket * pps + 4
        q_heads, kv_heads, head_dim = 32, 4, 128
        sm_scale, k_scale, v_scale = head_dim**-0.5, 0.5, 0.25

        cache_shape = get_kv_cache_shape(
            total_pages, page_size, kv_heads, head_dim, jnp.float8_e4m3fn
        )
        clean_cache, poisoned, nan_fp8 = _make_poisoned_cache(
            rng, cache_shape, jnp.float8_e4m3fn
        )
        pages = np.full((seq_bucket, pps), total_pages - 1, dtype=np.int32)
        for s in range(seq_bucket):
            pages[s, :17] = np.arange(1 + s * pps, 1 + s * pps + 17, dtype=np.int32)
            poisoned[1 + s * pps + 16, 104:] = nan_fp8
        flat_pages, cache_dev = jnp.asarray(pages.reshape(-1)), jnp.asarray(poisoned)

        @jax.jit
        def jit_switched_decode(
            q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist
        ):
            return rpa_mod.ragged_paged_attention(
                q,
                k,
                v,
                kv_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                dist,
                sm_scale=sm_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                use_batched_mixed=False,
                disable_bounds_checks=False,
                disable_semaphore_checks=False,
                interpret=True,
            )

        for active, kv_val in ((0, 0), (32, 1024), (32, 2300), (32, 4200)):
            q = _bf16(rng, (seq_bucket, q_heads, head_dim), 0.2)
            k = quantize_kv(
                _bf16(rng, (seq_bucket, kv_heads, head_dim), 0.2),
                jnp.float8_e4m3fn,
                k_scale,
            )
            v = quantize_kv(
                _bf16(rng, (seq_bucket, kv_heads, head_dim), 0.2),
                jnp.float8_e4m3fn,
                v_scale,
            )
            kv_lens = jnp.where(jnp.arange(seq_bucket) < active, kv_val, 0).astype(
                jnp.int32
            )
            cu_q = jnp.array(
                [min(i, active) for i in range(seq_bucket + 1)], dtype=jnp.int32
            )
            dist = jnp.array([active, active, active], dtype=jnp.int32)

            out, new_cache = jit_switched_decode(
                q, k, v, cache_dev, kv_lens, flat_pages, cu_q, dist
            )
            assert jit_switched_decode._cache_size() == 1
            if active == 0:
                assert jnp.array_equal(out, q) and jnp.array_equal(
                    new_cache, cache_dev, equal_nan=True
                )
            else:
                ref_out, _ = _reference_rpa(
                    np.asarray(q),
                    np.asarray(k),
                    np.asarray(v),
                    clean_cache,
                    np.asarray(kv_lens),
                    pages.reshape(-1),
                    np.asarray(cu_q),
                    np.asarray(dist),
                    sm_scale=sm_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                )
                out_f32 = np.asarray(out[:active], np.float32)
                assert not np.any(np.isnan(out_f32))
                np.testing.assert_allclose(
                    out_f32,
                    np.asarray(ref_out[:active], np.float32),
                    rtol=2e-2,
                    atol=2e-2,
                )

    @pytest.mark.parametrize("kv_dtype", [jnp.bfloat16, jnp.float8_e4m3fn])
    def test_batched_mixed_continuation_and_page_boundaries(
        self, kv_dtype: jnp.dtype
    ) -> None:
        rng = np.random.default_rng(5150)
        fp8 = kv_dtype == jnp.float8_e4m3fn
        k_scale, v_scale = (0.5, 0.25) if fp8 else (None, None)
        atol = 3e-2 if fp8 else 2e-2
        page_size, pages_per_seq, max_seqs, max_tokens = 8, 6, 8, 40
        total_pages = max_seqs * pages_per_seq + 4
        q_heads, kv_heads, head_dim = 8, 2, 128
        sm_scale = head_dim**-0.5

        cache_shape = get_kv_cache_shape(
            total_pages, page_size, kv_heads, head_dim, kv_dtype
        )
        ref_cache_np, poisoned, _ = _make_poisoned_cache(
            rng, cache_shape, kv_dtype, fill_clean=False
        )
        cache_jax = jnp.asarray(poisoned)

        seq_pages = np.full((max_seqs, pages_per_seq), total_pages - 1, dtype=np.int32)
        for s in range(max_seqs):
            seq_pages[s, :5] = np.arange(1 + s * 5, 1 + (s + 1) * 5, dtype=np.int32)

        plans = [
            ([2, 0, 1], [1, 11, 6], [1, 11, 6], [1, 1, 3]),
            ([0, 1], [18, 13], [29, 19], [0, 0, 2]),
            ([0, 1, 3], [1, 1, 19], [30, 20, 19], [2, 2, 3]),
            ([], [], [], [0, 0, 0]),
        ]
        prepared = []
        for seq_order, q_lens_step, kv_lens_step, dist_step in plans:
            step_pages = np.full(
                (max_seqs, pages_per_seq), total_pages - 1, dtype=np.int32
            )
            kv_lens = np.zeros(max_seqs, dtype=np.int32)
            cu_q = np.zeros(max_seqs + 1, dtype=np.int32)
            cur = 0
            for i, (orig_s, ql, kvl) in enumerate(
                zip(seq_order, q_lens_step, kv_lens_step, strict=True)
            ):
                step_pages[i], kv_lens[i] = seq_pages[orig_s], kvl
                cur += ql
                cu_q[i + 1] = cur
            cu_q[len(seq_order) :] = cur
            dist = np.array(dist_step, dtype=np.int32)
            prepared.append(
                (
                    _bf16(rng, (max_tokens, q_heads, head_dim), 0.3),
                    _bf16(rng, (max_tokens, kv_heads, head_dim), 0.3),
                    _bf16(rng, (max_tokens, kv_heads, head_dim), 0.3),
                    cur,
                    kv_lens,
                    step_pages,
                    cu_q,
                    dist,
                    jnp.asarray(kv_lens),
                    jnp.asarray(step_pages.reshape(-1)),
                    jnp.asarray(cu_q),
                    jnp.asarray(dist),
                )
            )

        results = []
        counter = CompilationCounter()
        try:
            warm = None
            for (
                q,
                k,
                v,
                cur,
                kv_lens,
                step_pages,
                cu_q,
                dist,
                kvl_j,
                pg_j,
                cu_j,
                dist_j,
            ) in prepared:
                out, cache_jax = ragged_paged_attention(
                    q,
                    k,
                    v,
                    cache_jax,
                    kvl_j,
                    pg_j,
                    cu_j,
                    dist_j,
                    sm_scale=sm_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    d_block_sizes=(1, 8, 1, 8),
                    m_block_sizes=(8, 16, 4, 16),
                    use_batched_decode=True,
                    use_batched_mixed=True,
                    disable_bounds_checks=False,
                    disable_semaphore_checks=False,
                    interpret=True,
                )
                out.block_until_ready()
                warm = counter.count if warm is None else warm
                assert counter.count == warm
                results.append((q, k, v, cur, kv_lens, step_pages, cu_q, dist, out))
        finally:
            counter.close()

        for q, k, v, cur, kv_lens, step_pages, cu_q, dist, out in results:
            if cur == 0:
                np.testing.assert_array_equal(np.asarray(cache_jax[0], np.float32), 0.0)
                continue
            ref_out, ref_cache_np = _reference_rpa(
                np.asarray(q),
                np.asarray(k),
                np.asarray(v),
                ref_cache_np,
                kv_lens,
                step_pages.reshape(-1),
                cu_q,
                dist,
                sm_scale=sm_scale,
                k_scale=k_scale,
                v_scale=v_scale,
            )
            out_f32 = np.asarray(out[:cur], np.float32)
            assert not np.any(np.isnan(out_f32))
            np.testing.assert_allclose(
                out_f32, np.asarray(ref_out[:cur], np.float32), rtol=2e-2, atol=atol
            )

        for s, final_len in ((0, 30), (1, 20), (2, 1), (3, 19)):
            for pos in range(final_len):
                pg, off = int(seq_pages[s, pos // page_size]), pos % page_size
                np.testing.assert_array_equal(
                    np.asarray(cache_jax[pg, off], np.float32),
                    np.asarray(ref_cache_np[pg, off], np.float32),
                )


class TestFp8Matmul:
    def test_matches_qwix_contract_and_handles_zero_padded_rows(self) -> None:
        rng = np.random.default_rng(101)
        x_np = rng.standard_normal((20, 256)).astype(np.float32)
        x_np[16:], x_np[0, 0] = 0.0, 448.0
        w_np = rng.standard_normal((300, 256)).astype(np.float32)
        w_np[5] = 0.0
        x, w = jnp.asarray(x_np, jnp.bfloat16), jnp.asarray(w_np, jnp.bfloat16)
        fw = quantize_fp8_weight(w)
        assert (
            fw.qvalue.shape == (300, 256)
            and fw.qvalue.dtype == jnp.float8_e4m3fn
            and fw.scale.shape == (300,)
        )

        expected = _qwix_reference_fp8_w8a8(np.asarray(x), np.asarray(w))
        y_xla = xla_fp8_matmul(x, fw.qvalue, fw.scale)
        y_pallas = [
            fp8_matmul(
                x,
                fw.qvalue,
                fw.scale,
                backend="pallas",
                tile_sizes=Fp8MatmulTileSizes(24, 128, bk),
                interpret=True,
            )
            for bk in (256, 128)
        ]
        for cand in (y_xla, *y_pallas):
            arr = np.asarray(cand, np.float32)
            assert not np.any(np.isnan(arr))
            np.testing.assert_allclose(arr[16:], 0.0, atol=0.0)
            np.testing.assert_allclose(
                arr, np.asarray(expected, np.float32), rtol=5e-2, atol=0.55
            )
        for p_out in y_pallas:
            np.testing.assert_allclose(
                np.asarray(p_out, np.float32),
                np.asarray(y_xla, np.float32),
                rtol=1e-3,
                atol=1e-2,
            )

    def test_tp2_column_and_row_parallel_match_single_device_qwix(self) -> None:
        devices = jax.devices()
        if len(devices) < 2:
            pytest.skip("needs 2 host devices")  # ty: ignore[too-many-positional-arguments]
        mesh = Mesh(np.array(devices[:2]), ("tp",))
        rng = np.random.default_rng(202)
        x = _bf16(rng, (16, 256)).at[:, 128:].multiply(10.0)
        fw = quantize_fp8_weight(_bf16(rng, (256, 256), 0.02))
        single = np.asarray(xla_fp8_matmul(x, fw.qvalue, fw.scale), np.float32)

        cases: tuple[tuple[Literal["xla", "pallas"], bool], ...] = (
            ("xla", False),
            ("pallas", True),
        )
        for backend, interpret in cases:
            col = sharded_fp8_matmul(
                jax.device_put(x, NamedSharding(mesh, P(None, None))),
                jax.device_put(fw.qvalue, NamedSharding(mesh, P("tp", None))),
                jax.device_put(fw.scale, NamedSharding(mesh, P("tp"))),
                P("tp", None),
                mesh=mesh,
                backend=backend,
                interpret=interpret,
            )
            row = sharded_fp8_matmul(
                jax.device_put(x, NamedSharding(mesh, P(None, "tp"))),
                jax.device_put(fw.qvalue, NamedSharding(mesh, P(None, "tp"))),
                jax.device_put(fw.scale, NamedSharding(mesh, P())),
                P(None, "tp"),
                mesh=mesh,
                reduce_dtype=jnp.float32,
                backend=backend,
                interpret=interpret,
            )
            np.testing.assert_allclose(
                np.asarray(col, np.float32), single, rtol=1e-2, atol=2e-2
            )
            np.testing.assert_allclose(
                np.asarray(row, np.float32), single, rtol=1e-2, atol=2e-2
            )

    def test_prequantized_gate_up_swiglu_and_sequence_parallel(self) -> None:
        from jax._src.pallas.mosaic.interpret import interpret_pallas_call
        from jax.experimental.pallas import tpu as pltpu

        rng = np.random.default_rng(707)
        x = _bf16(rng, (32, 256), 0.5).at[24:].set(0.0)
        xq, xs = quantize_fp8_act(x)
        w_gate = quantize_fp8_weight(_bf16(rng, (256, 256), 0.02))
        w_up = quantize_fp8_weight(_bf16(rng, (256, 256), 0.02).at[128:].multiply(10.0))
        w_gu_q, w_gu_s = (
            jnp.concatenate([w_gate.qvalue, w_up.qvalue], axis=0),
            jnp.concatenate([w_gate.scale, w_up.scale], axis=0),
        )

        gated_pal, local_abs = pallas_fp8_gate_up_swiglu(
            xq,
            xs,
            w_gu_q,
            w_gu_s,
            tile_sizes=Fp8MatmulTileSizes(32, 128, 128),
            interpret=True,
        )
        ref_gated = (
            jax.nn.silu(xla_fp8_matmul(x, w_gate.qvalue, w_gate.scale))
            * xla_fp8_matmul(x, w_up.qvalue, w_up.scale)
        ).astype(jnp.bfloat16)
        np.testing.assert_allclose(
            np.asarray(gated_pal, np.float32)[24:], 0.0, atol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(gated_pal, np.float32),
            np.asarray(ref_gated, np.float32),
            rtol=2e-2,
            atol=5e-2,
        )

        gq, gs = pallas_fp8_gate_up_swiglu_quant(
            xq,
            jnp.transpose(xs),
            w_gu_q,
            w_gu_s,
            transposed_scale=True,
            interpret=pltpu.InterpretParams(detect_races=True),
        )
        assert (
            interpret_pallas_call.races is not None
            and not interpret_pallas_call.races.races_found
        )
        unfused_q, unfused_s = quantize_fp8_with_absmax(
            gated_pal,
            jnp.max(local_abs, axis=0, keepdims=True),
            dtype=w_gu_q.dtype,
            transposed_scale=True,
            interpret=True,
        )
        np.testing.assert_array_equal(np.asarray(gq), np.asarray(unfused_q))
        np.testing.assert_allclose(
            np.asarray(gs), np.asarray(unfused_s), rtol=1e-6, atol=0.0
        )

        if len(jax.devices()) >= 2:
            mesh = Mesh(np.array(jax.devices()[:2]), ("tp",))
            xq_sh, xs_sh = _put(mesh, xq, P("tp", None)), _put(mesh, xs, P("tp", None))
            w_col = quantize_fp8_weight(_bf16(rng, (256, 256), 0.02))
            w_down = quantize_fp8_weight(_bf16(rng, (256, 256), 0.02))
            w_gu_sh_q = _put(
                mesh,
                jnp.concatenate(
                    [
                        w_gate.qvalue[:128],
                        w_up.qvalue[:128],
                        w_gate.qvalue[128:],
                        w_up.qvalue[128:],
                    ],
                    axis=0,
                ),
                P("tp", None),
            )
            w_gu_sh_s = _put(
                mesh,
                jnp.concatenate(
                    [
                        w_gate.scale[:128],
                        w_up.scale[:128],
                        w_gate.scale[128:],
                        w_up.scale[128:],
                    ],
                    axis=0,
                ),
                P("tp"),
            )
            ref_col = np.asarray(
                xla_fp8_matmul(x, w_col.qvalue, w_col.scale), np.float32
            )
            ref_down = np.asarray(
                xla_fp8_matmul(ref_gated, w_down.qvalue, w_down.scale), np.float32
            )

            sp_cases: tuple[tuple[Literal["xla", "pallas"], bool], ...] = (
                ("xla", False),
                ("pallas", True),
            )
            for backend, interp in sp_cases:
                ag_out = sharded_fp8_matmul_all_gather(
                    xq_sh,
                    xs_sh,
                    _put(mesh, w_col.qvalue, P("tp", None)),
                    _put(mesh, w_col.scale, P("tp")),
                    mesh=mesh,
                    backend=backend,
                    interpret=interp,
                )
                np.testing.assert_allclose(
                    np.asarray(ag_out, np.float32), ref_col, rtol=2e-2, atol=3e-2
                )
                g_sh, abs_sh = sharded_fp8_gate_up_swiglu(
                    xq_sh,
                    xs_sh,
                    w_gu_sh_q,
                    w_gu_sh_s,
                    mesh=mesh,
                    backend=backend,
                    interpret=interp,
                )
                rs_out = sharded_fp8_matmul_reduce_scatter(
                    g_sh,
                    _put(mesh, w_down.qvalue, P(None, "tp")),
                    _put(mesh, w_down.scale, P()),
                    mesh=mesh,
                    x_abs_max=abs_sh,
                    backend=backend,
                    interpret=interp,
                )
                assert isinstance(
                    rs_out.sharding, NamedSharding
                ) and rs_out.sharding.spec == P("tp", None)
                np.testing.assert_allclose(
                    np.asarray(rs_out, np.float32), ref_down, rtol=2e-2, atol=3e-2
                )


class TestCollectiveFp8Matmul:
    @pytest.mark.parametrize("batch", [8, 128])
    def test_async_row_all_reduce_and_fused_norm_quant_match_reference(
        self, batch: int
    ) -> None:
        from jax._src.pallas.mosaic.interpret import interpret_pallas_call
        from jax.experimental.pallas import tpu as pltpu

        devices = jax.devices("cpu")
        if len(devices) < 2:
            pytest.skip("requires at least 2 CPU devices")  # ty: ignore[too-many-positional-arguments]
        mesh = make_mesh(2, devices)
        row_sh, rep_sh = NamedSharding(mesh, P(None, "tp")), NamedSharding(mesh, P())
        rng = np.random.default_rng(1400 + batch)
        n_dim, k_global = 256, 256
        x_bf16 = jax.device_put(_bf16(rng, (batch, k_global), 0.4), row_sh)
        res_bf16 = jax.device_put(_bf16(rng, (batch, n_dim), 0.4), rep_sh)
        norm_w = jax.device_put(
            jnp.asarray(rng.uniform(0.5, 1.5, size=(n_dim,)), jnp.bfloat16), rep_sh
        )
        w = quantize_fp8_weight(_bf16(rng, (n_dim, k_global), 0.03))
        wq, ws = jax.device_put(w.qvalue, row_sh), jax.device_put(w.scale, rep_sh)

        def _quant_per_die(xl: jax.Array) -> tuple[jax.Array, jax.Array]:
            ql, sl = quantize_fp8_act(xl, tp_axis="tp", sync_tp_scale=False)
            return ql, jnp.transpose(sl.reshape(batch, 1))

        xq, xs = jax.shard_map(
            _quant_per_die,
            mesh=mesh,
            in_specs=P(None, "tp"),
            out_specs=(P(None, "tp"), P("tp", None)),
            check_vma=False,
        )(x_bf16)
        tiles = Fp8MatmulTileSizes(align_to(max(8, batch), 8), 128, 128, 2)
        xq_got, xs_got, res_got = sharded_fp8_row_matmul_async_ar(
            xq,
            wq,
            ws,
            mesh=mesh,
            x_scale=xs,
            sync_tp_scale=False,
            residual=res_bf16,
            norm_weight=norm_w,
            eps=1e-6,
            quantize_output_dtype=jnp.float8_e4m3fn,
            transposed_scale=True,
            tile_sizes=tiles,
            backend="pallas",
            interpret=pltpu.InterpretParams(detect_races=True),
        )
        assert (
            interpret_pallas_call.races is not None
            and not interpret_pallas_call.races.races_found
        )

        k_half = k_global // 2
        d0 = fp8_matmul_prequantized(
            xq[:, :k_half], xs[0].reshape(batch, 1), w.qvalue[:, :k_half], w.scale
        )
        d1 = fp8_matmul_prequantized(
            xq[:, k_half:], xs[1].reshape(batch, 1), w.qvalue[:, k_half:], w.scale
        )
        exact_delta = (d0.astype(jnp.float32) + d1.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        xq_ref, xs_ref, res_ref = fused_add_rms_norm_fp8_quant(
            exact_delta, res_bf16, norm_w, 1e-6, transposed_scale=True, interpret=True
        )
        np.testing.assert_array_equal(
            np.asarray(res_got.addressable_shards[0].data),
            np.asarray(res_got.addressable_shards[1].data),
        )
        np.testing.assert_allclose(
            np.asarray(res_got, np.float32),
            np.asarray(res_ref, np.float32),
            rtol=1e-2,
            atol=2e-3,
        )
        np.testing.assert_allclose(
            np.asarray(xq_got.astype(jnp.float32) * xs_got.T),
            np.asarray(xq_ref.astype(jnp.float32) * xs_ref.T),
            rtol=2e-2,
            atol=2e-2,
        )

    def test_async_reduce_scatter_and_fused_add2_norm_match_reference(self) -> None:
        from jax._src import tpu_info
        from jax._src.pallas.mosaic.interpret import interpret_pallas_call
        from jax.experimental.pallas import tpu as pltpu

        devices = jax.devices("cpu")
        if len(devices) < 2:
            pytest.skip("requires at least 2 CPU devices")  # ty: ignore[too-many-positional-arguments]
        mesh = make_mesh(2, devices)
        row_sh, sp_sh, rep_sh = (
            NamedSharding(mesh, P(None, "tp")),
            NamedSharding(mesh, P("tp", None)),
            NamedSharding(mesh, P()),
        )
        v7x_info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion("7x"), 1)
        tiles = Fp8MatmulTileSizes(8, 128, 128, 2)
        rng = np.random.default_rng(20261121)

        old_cpu = tpu_info.registry.get("cpu")
        tpu_info.registry["cpu"] = lambda: v7x_info
        try:
            ip = pltpu.InterpretParams(detect_races=True, dma_execution_mode="on_wait")
            for quantize_act in (False, True):
                t_total, k_full, n_out = 32, 512, 256
                res = jax.device_put(_bf16(rng, (t_total, n_out)), sp_sh)
                norm_w = jax.device_put(
                    jnp.asarray(rng.uniform(0.5, 1.5, size=(n_out,)), jnp.bfloat16),
                    rep_sh,
                )
                w = quantize_fp8_weight(_bf16(rng, (n_out, k_full), 0.05))
                wq, ws = (
                    jax.device_put(w.qvalue, row_sh),
                    jax.device_put(w.scale, rep_sh),
                )
                if quantize_act:
                    x_in = jax.device_put(_bf16(rng, (t_total, k_full), 0.3), row_sh)
                    x_aux = jax.device_put(
                        jnp.max(
                            jnp.abs(
                                x_in.reshape(t_total, 2, k_full // 2).astype(
                                    jnp.float32
                                )
                            ),
                            axis=-1,
                        ).T,
                        sp_sh,
                    )
                    rs_kw: dict[str, Any] = {"x_abs_max": x_aux}
                else:
                    x_in = jax.device_put(
                        jnp.asarray(
                            rng.standard_normal((t_total, k_full)), jnp.float8_e4m3fn
                        ),
                        row_sh,
                    )
                    x_aux = jax.device_put(
                        jnp.asarray(
                            rng.uniform(0.01, 0.05, size=(2, t_total)), jnp.float32
                        ),
                        sp_sh,
                    )
                    rs_kw = {"x_scale": x_aux}

                ref_rs = sharded_fp8_matmul_reduce_scatter(
                    x_in,
                    wq,
                    ws,
                    mesh=mesh,
                    sync_tp_scale=False,
                    out_dtype=jnp.bfloat16,
                    backend="pallas",
                    interpret=True,
                    **rs_kw,
                )
                ref_q, ref_s, ref_next_res = jax.shard_map(
                    lambda d, r, nw: fused_add_rms_norm_fp8_quant(
                        d, r, nw, 1e-6, interpret=True
                    ),
                    mesh=mesh,
                    in_specs=(P("tp", None), P("tp", None), P()),
                    out_specs=(P("tp", None), P("tp", None), P("tp", None)),
                    check_vma=False,
                )(ref_rs, res, norm_w)

                def _rs_local(xl, aux_l, wl, ws_rep, _qa=quantize_act):
                    kw = {"x_abs_max_local": aux_l} if _qa else {"x_scale_local": aux_l}
                    return local_fp8_row_matmul_async_rs(
                        xl,
                        wl,
                        ws_rep,
                        tp_axis="tp",
                        out_dtype=jnp.bfloat16,
                        tile_sizes=tiles,
                        return_partials_pair=True,
                        interpret=ip,
                        **kw,
                    )

                y_pair, y_peer = jax.block_until_ready(
                    jax.jit(
                        jax.shard_map(
                            _rs_local,
                            mesh=mesh,
                            in_specs=(P(None, "tp"), P("tp", None), P(None, "tp"), P()),
                            out_specs=(P("tp", None, None), P("tp", None)),
                            check_vma=False,
                        )
                    )(x_in, x_aux, wq, ws)
                )
                assert (
                    interpret_pallas_call.races is not None
                    and not interpret_pallas_call.races.races_found
                )

                cand_q, cand_s, cand_next_res = jax.block_until_ready(
                    jax.jit(
                        jax.shard_map(
                            lambda yp, ypr, rl, nw: fused_add_rms_norm_fp8_quant(
                                yp,
                                rl,
                                nw,
                                1e-6,
                                extra_x=ypr,
                                x_pair_index=1,
                                interpret=ip,
                            ),
                            mesh=mesh,
                            in_specs=(
                                P("tp", None, None),
                                P("tp", None),
                                P("tp", None),
                                P(),
                            ),
                            out_specs=(P("tp", None), P("tp", None), P("tp", None)),
                            check_vma=False,
                        )
                    )(y_pair, y_peer, res, norm_w)
                )
                np.testing.assert_allclose(
                    np.asarray(cand_next_res, np.float32),
                    np.asarray(ref_next_res, np.float32),
                    rtol=1e-2,
                    atol=1e-2,
                )
                np.testing.assert_allclose(
                    np.asarray(cand_q.astype(jnp.float32) * cand_s),
                    np.asarray(ref_q.astype(jnp.float32) * ref_s),
                    rtol=2e-2,
                    atol=2e-2,
                )
        finally:
            if old_cpu is None:
                tpu_info.registry.pop("cpu", None)
            else:
                tpu_info.registry["cpu"] = old_cpu


class TestNormRopeAndPack:
    def test_rms_norm_fused_add_and_fp8_quant_preserve_rounding(self) -> None:
        rng = np.random.default_rng(303)
        x, res = (
            _bf16(rng, (20, 256)).at[16:].set(0.0),
            _bf16(rng, (20, 256)).at[16:].set(0.0),
        )
        weight = jnp.asarray(rng.uniform(0.5, 1.5, size=(256,)), jnp.bfloat16)
        fw = quantize_fp8_weight(_bf16(rng, (64, 256)))

        normed, next_res = fused_add_rms_norm(x, res, weight, eps=1e-6)
        ref_f32 = np.asarray((x + res).astype(jnp.bfloat16), np.float32)
        ref_norm = (
            ref_f32
            / np.sqrt(np.mean(ref_f32**2, axis=-1, keepdims=True) + 1e-6)
            * np.asarray(weight, np.float32)
        )
        np.testing.assert_allclose(
            np.asarray(normed, np.float32), ref_norm, rtol=1e-2, atol=1e-2
        )

        xq, xs, fused_res = fused_add_rms_norm_fp8_quant(
            x, res, weight, eps=1e-6, interpret=True
        )
        exp_q, exp_s = rms_norm_fp8_quant(next_res, weight, eps=1e-6, interpret=True)
        np.testing.assert_array_equal(np.asarray(fused_res), np.asarray(next_res))
        np.testing.assert_array_equal(np.asarray(xq), np.asarray(exp_q))
        np.testing.assert_array_equal(np.asarray(xs), np.asarray(exp_s))
        np.testing.assert_array_equal(
            np.asarray(fp8_matmul_prequantized(xq, xs, fw.qvalue, fw.scale)),
            np.asarray(
                xla_fp8_matmul(
                    rms_norm(next_res, weight, eps=1e-6), fw.qvalue, fw.scale
                )
            ),
        )

    def test_apply_rope_cache_matches_on_the_fly_without_recompiling_on_positions(
        self,
    ) -> None:
        rng = np.random.default_rng(404)
        x = _bf16(rng, (8, 4, 128))
        cache = build_rope_cache(512, 128, rope_theta=1000000.0)
        roped_fn = jax.jit(
            lambda inp, pos: apply_rope(
                inp, pos, 128, rope_theta=1000000.0, cos_sin_cache=cache
            )
        )
        pos1 = jnp.array([0, 1, 2, 3, 10, 11, 12, 0], jnp.int32)
        pos2 = jnp.array([100, 205, 310, 411, 5, 6, 7, 8], jnp.int32)

        counter = CompilationCounter()
        try:
            roped_fn(x, pos1).block_until_ready()
            warm = counter.count
            out2 = roped_fn(x, pos2)
            out2.block_until_ready()
            assert counter.count == warm
        finally:
            counter.close()
        direct = apply_rope(x, pos2, 128, rope_theta=1000000.0)
        np.testing.assert_allclose(
            np.asarray(out2, np.float32),
            np.asarray(direct, np.float32),
            rtol=1e-2,
            atol=1e-2,
        )

    @pytest.mark.parametrize("kv_dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
    @pytest.mark.parametrize("mode", ["reshape", "bitcast_u32"])
    def test_pallas_qkv_norm_rope_pack_and_unpack_attn_match_reference(
        self, kv_dtype: jnp.dtype, mode: Literal["reshape", "bitcast_u32"]
    ) -> None:
        rng = np.random.default_rng(606)
        tokens, q_heads, kv_heads, head_dim = 20, 8, 2, 128
        q, k, v = (
            _bf16(rng, (tokens, q_heads, head_dim)).at[15:].set(0.0),
            _bf16(rng, (tokens, kv_heads, head_dim)).at[15:].set(0.0),
            _bf16(rng, (tokens, kv_heads, head_dim)).at[15:].set(0.0),
        )
        positions = jnp.array(
            [0, 3, 17, 128, 511, 42, 43, 44, 1, 2, 99, 100, 101, 102, 7] + [0] * 5,
            jnp.int32,
        )
        rope_cache = build_rope_cache(1024, head_dim, rope_theta=1000000.0)
        q_norm_w = jnp.asarray(rng.uniform(0.5, 1.5, size=(head_dim,)), jnp.bfloat16)
        k_norm_w = jnp.asarray(rng.uniform(0.5, 1.5, size=(head_dim,)), jnp.bfloat16)
        k_scale = 0.5 if kv_dtype == jnp.float8_e4m3fn else None
        v_scale = 0.25 if kv_dtype == jnp.float8_e4m3fn else None

        qkv = jnp.concatenate(
            [q.reshape(tokens, -1), k.reshape(tokens, -1), v.reshape(tokens, -1)],
            axis=-1,
        )
        qp, kvm = pallas_qkv_norm_rope_pack(
            qkv,
            positions,
            rope_cache,
            q_norm_w,
            k_norm_w,
            kv_dtype,
            num_q_heads=q_heads,
            num_kv_heads=kv_heads,
            k_scale=k_scale,
            v_scale=v_scale,
            eps=1e-6,
            pack_mode=mode,
            interpret=True,
        )
        exp_qp, exp_kvm = prepare_inputs(
            apply_rope(
                rms_norm(q, q_norm_w, 1e-6),
                positions,
                head_dim,
                cos_sin_cache=rope_cache,
            ),
            quantize_kv(
                apply_rope(
                    rms_norm(k, k_norm_w, 1e-6),
                    positions,
                    head_dim,
                    cos_sin_cache=rope_cache,
                ),
                kv_dtype,
                k_scale,
            ),
            quantize_kv(v, kv_dtype, v_scale),
        )
        np.testing.assert_allclose(
            np.asarray(qp, np.float32),
            np.asarray(exp_qp, np.float32),
            rtol=1e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(kvm, np.float32),
            np.asarray(exp_kvm, np.float32),
            rtol=1e-2,
            atol=2e-2,
        )

        ref_q, ref_s = quantize_fp8_act(q.reshape(tokens, q_heads * head_dim))
        out_packed, _ = prepare_inputs(q, k, v)
        att_q, att_s = pallas_unpack_attn_fp8_quant(
            out_packed, q_heads // kv_heads, head_dim, unpack_mode=mode, interpret=True
        )
        np.testing.assert_array_equal(np.asarray(att_q), np.asarray(ref_q))
        np.testing.assert_allclose(np.asarray(att_s.T), np.asarray(ref_s), rtol=1e-6)

    def test_sharded_fp8_qkv_norm_rope_pack_matches_unfused_reference(self) -> None:
        from jax.experimental.pallas import tpu as pltpu

        rng = np.random.default_rng(20261124)
        k_dim, num_q_total, num_kv_total, head_dim, max_seq = 512, 16, 4, 128, 256
        out_total = (num_q_total + 2 * num_kv_total) * head_dim
        w_q = jnp.asarray(
            rng.standard_normal((out_total, k_dim)).astype(np.float32) * 0.15,
            jnp.float8_e4m3fn,
        )
        w_scale = jnp.asarray(
            np.abs(rng.standard_normal((out_total,)).astype(np.float32)) * 0.03 + 1e-3,
            jnp.float32,
        )
        q_norm_w = jnp.asarray(rng.uniform(0.5, 1.5, size=(head_dim,)), jnp.bfloat16)
        k_norm_w = jnp.asarray(rng.uniform(0.5, 1.5, size=(head_dim,)), jnp.bfloat16)
        rope_cache = build_rope_cache(max_seq, head_dim, rope_theta=1000000.0)

        for batch in (1, 7, 16):
            x_q = jnp.asarray(
                rng.standard_normal((batch, k_dim)).astype(np.float32) * 0.5,
                jnp.float8_e4m3fn,
            )
            x_scale = jnp.asarray(
                np.abs(rng.standard_normal((1, batch)).astype(np.float32)) * 0.04
                + 1e-3,
                jnp.float32,
            )
            positions = jnp.asarray(
                rng.integers(0, max_seq, size=(batch,), dtype=np.int32)
            )
            q_fused, kv_fused = pallas_fp8_qkv_norm_rope_pack(
                x_q,
                x_scale,
                w_q,
                w_scale,
                positions,
                rope_cache,
                q_norm_w,
                k_norm_w,
                jnp.float8_e4m3fn,
                num_q_heads=num_q_total,
                num_kv_heads=num_kv_total,
                eps=1e-6,
                interpret=pltpu.InterpretParams(detect_races=True),
            )
            qkv_ref = pallas_fp8_matmul(
                x_q,
                w_q,
                w_scale,
                x_scale=x_scale,
                out_dtype=jnp.bfloat16,
                interpret=True,
            )
            q_ref, kv_ref = pallas_qkv_norm_rope_pack(
                qkv_ref,
                positions,
                rope_cache,
                q_norm_w,
                k_norm_w,
                jnp.float8_e4m3fn,
                num_q_heads=num_q_total,
                num_kv_heads=num_kv_total,
                eps=1e-6,
                interpret=True,
            )
            np.testing.assert_array_equal(np.asarray(q_fused), np.asarray(q_ref))
            np.testing.assert_array_equal(np.asarray(kv_fused), np.asarray(kv_ref))

        devs = jax.devices()
        if len(devs) >= 2:
            mesh = Mesh(np.array(devs[:2]), ("tp",))
            rep_sh = NamedSharding(mesh, P())
            w_q_sh, w_s_sh = (
                jax.device_put(w_q, NamedSharding(mesh, P("tp", None))),
                jax.device_put(w_scale, NamedSharding(mesh, P("tp"))),
            )
            q_norm_rep, k_norm_rep = (
                jax.device_put(q_norm_w, rep_sh),
                jax.device_put(k_norm_w, rep_sh),
            )
            rope_rep = (
                jax.device_put(rope_cache[0], rep_sh),
                jax.device_put(rope_cache[1], rep_sh),
            )
            for batch in (1, 8, 16):
                x_q_rep = jax.device_put(
                    jnp.asarray(
                        rng.standard_normal((batch, k_dim)).astype(np.float32) * 0.5,
                        jnp.float8_e4m3fn,
                    ),
                    rep_sh,
                )
                x_s_rep = jax.device_put(
                    jnp.asarray(
                        np.abs(rng.standard_normal((1, batch)).astype(np.float32))
                        * 0.04
                        + 1e-3,
                        jnp.float32,
                    ),
                    rep_sh,
                )
                pos_rep = jax.device_put(
                    jnp.asarray(
                        rng.integers(0, max_seq, size=(batch,), dtype=np.int32)
                    ),
                    rep_sh,
                )
                q_sh, kv_sh = sharded_fp8_qkv_norm_rope_pack(
                    x_q_rep,
                    x_s_rep,
                    w_q_sh,
                    w_s_sh,
                    pos_rep,
                    rope_rep,
                    q_norm_rep,
                    k_norm_rep,
                    jnp.float8_e4m3fn,
                    mesh=mesh,
                    num_q_heads=num_q_total,
                    num_kv_heads=num_kv_total,
                    eps=1e-6,
                    cos_sin_pos=slice_rope_cache_128(pos_rep, rope_rep),
                    perm_128=half_swap_perm(128, dtype=jnp.bfloat16),
                    backend="pallas",
                    interpret=True,
                    pack_interpret=True,
                )
                qkv_sh_ref = sharded_fp8_matmul(
                    x_q_rep,
                    w_q_sh,
                    w_s_sh,
                    P("tp", None),
                    mesh=mesh,
                    x_scale=x_s_rep,
                    out_dtype=jnp.bfloat16,
                    backend="pallas",
                    interpret=True,
                )
                q_sh_ref, kv_sh_ref = jax.shard_map(
                    lambda ql, p, c, s, qw, kw: pallas_qkv_norm_rope_pack(
                        ql,
                        p,
                        (c, s),
                        qw,
                        kw,
                        jnp.float8_e4m3fn,
                        num_q_heads=num_q_total // 2,
                        num_kv_heads=num_kv_total // 2,
                        eps=1e-6,
                        interpret=True,
                    ),
                    mesh=mesh,
                    in_specs=(P(None, "tp"), P(), P(), P(), P(), P()),
                    out_specs=(
                        P("tp", None, None, None, None),
                        P(None, "tp", None, None),
                    ),
                    check_vma=False,
                )(qkv_sh_ref, pos_rep, rope_rep[0], rope_rep[1], q_norm_rep, k_norm_rep)
                np.testing.assert_array_equal(np.asarray(q_sh), np.asarray(q_sh_ref))
                np.testing.assert_array_equal(np.asarray(kv_sh), np.asarray(kv_sh_ref))
