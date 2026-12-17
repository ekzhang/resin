# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Ragged Paged Attention v3 and batched RPA kernels for the Resin TPU backend.

Adapted from vllm-project/tpu-inference (Apache-2.0):
- Stock RPA v3 at revision d9c7e19da8c497ec63b9381bb0bc9b2a5e0d4bb2:
  tpu_inference/kernels/ragged_paged_attention/v3/kernel.py.
- Batched decode and mixed RPA at revision da76a6a40bf4cc8fd32c0d07b471c0b4ae32754c:
  tpu_inference/kernels/experimental/batched_rpa/{tuned_params,wrapper}.py.
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from resin.backend.tpu import reference
from resin.backend.tpu.kernels._rpa_v3_pallas import (
    BatchedDecodeConfig,
    BatchedMixedConfig,
    RpaCase,
    _ragged_paged_attention_kernel,
    align_to,
    cdiv,
    generate_batched_decode_schedule,
    generate_batched_mixed_schedule,
    generate_switched_batched_decode_schedule,
    get_dtype_packing,
    get_tpu_version,
    has_bank_conflicts,
    next_power_of_2,
    run_batched_decode_rpa,
    run_batched_mixed_rpa,
)

DEFAULT_INTERPRET_VMEM_BYTES = 64 * 1024 * 1024
_DEFAULT_SMEM_BYTES = 1024 * 1024
_TPU7X_VMEM_BYTES = 64 * 1024 * 1024
_DEVICE_VMEM_BYTES = {
    4: 16 * 1024 * 1024,
    5: 64 * 1024 * 1024,
    6: 128 * 1024 * 1024,
    7: _TPU7X_VMEM_BYTES,
    8: 128 * 1024 * 1024,
}
_DECODE_VMEM_SCRATCH_FRACTION = 0.375
_MIXED_VMEM_SCRATCH_FRACTION = 0.45
_TUNED_VMEM_CAP_FRACTION = 0.75
_BATCHED_DECODE_VMEM_FRACTION = 0.90
_BATCHED_DECODE_SELECT_VMEM_FRACTION = 50.0 / 64.0
_BATCHED_DECODE_MIN_SCOPED_VMEM_BYTES = 20 * 1024 * 1024
_BATCHED_DECODE_SCOPED_VMEM_HEADROOM_BYTES = 8 * 1024 * 1024
_BATCHED_DECODE_MIN_HIGH_BATCH_STEPS_UB = 256
_BATCHED_DECODE_DEFAULT_BATCH_SIZE = 8
_BATCHED_DECODE_MIN_SEQS = 16
_BATCHED_MIXED_VMEM_FRACTION = 0.80
_BATCHED_MIXED_DEFAULT_BATCH_SIZE = 2
_BATCHED_MIXED_STEP2B_MAX_BKV_SZ = 512
_BATCHED_MIXED_COMPUTE_THRESHOLD = 1500
_BATCHED_MIXED_MIN_TOKENS = 128


class RpaBlockSizes(NamedTuple):
    """Fetch and compute block sizes ``(bq_sz, bkv_sz, bq_csz, bkv_csz)`` for RPA v3."""

    bq_sz: int
    bkv_sz: int
    bq_csz: int
    bkv_csz: int

    def as_dict(self) -> dict[str, int]:
        return self._asdict()


def get_vmem_estimate_bytes(
    actual_num_kv_heads: int,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    bq_sz: int,
    bkv_sz: int,
    q_dtype: Any,
    kv_dtype: Any,
) -> int:
    """Estimate VMEM scratch bytes allocated by ``run_rpa_case`` for a given block shape."""
    q_packing = get_dtype_packing(q_dtype)
    kv_packing = get_dtype_packing(kv_dtype)
    num_q_per_kv = align_to(actual_num_q_heads_per_kv_head, q_packing)
    bkv_stride = int(cdiv(actual_num_kv_heads * 2, kv_packing))
    if has_bank_conflicts(bkv_stride):
        bkv_stride += 1
    head_dim = align_to(actual_head_dim, 128)
    q_itemsize = jnp.dtype(q_dtype).itemsize
    kv_itemsize = jnp.dtype(kv_dtype).itemsize

    bkv_bytes = 2 * bkv_sz * bkv_stride * kv_packing * head_dim * kv_itemsize
    bq_bo_bytes = 4 * actual_num_kv_heads * bq_sz * num_q_per_kv * head_dim * q_itemsize
    lm_bytes = 2 * actual_num_kv_heads * bq_sz * num_q_per_kv * 128 * 4
    acc_bytes = actual_num_kv_heads * bq_sz * num_q_per_kv * head_dim * 4
    return bkv_bytes + bq_bo_bytes + lm_bytes + acc_bytes


def get_kv_cache_shape(
    total_num_pages: int,
    page_size: int,
    actual_num_kv_heads: int,
    actual_head_dim: int,
    kv_dtype: Any,
) -> tuple[int, int, int, int, int]:
    """Return the TPU-tiled per-die KV cache shape for RPA v3."""
    kv_packing = get_dtype_packing(kv_dtype)
    return (
        total_num_pages,
        page_size,
        align_to(actual_num_kv_heads * 2, kv_packing) // kv_packing,
        kv_packing,
        align_to(actual_head_dim, 128),
    )


def quantize_kv(x: jax.Array, dtype: Any, scale: float | None = None) -> jax.Array:
    """Cast K or V to ``dtype``, saturating 8-bit floats instead of overflowing to NaN."""
    target = jnp.dtype(dtype)
    if x.dtype == target and scale is None:
        return x
    if target.itemsize != 1:
        return x.astype(target)
    bound = float(jnp.finfo(target).max)
    scaled = x.astype(jnp.float32) / (1.0 if scale is None else scale)
    return jnp.clip(scaled, -bound, bound).astype(target)


def merge_kv(k: jax.Array, v: jax.Array) -> jax.Array:
    max_num_tokens, actual_num_kv_heads, actual_head_dim = k.shape
    kv_packing = get_dtype_packing(k.dtype)
    actual_num_kv_heads_x2 = actual_num_kv_heads * 2
    num_kv_heads_x2 = align_to(actual_num_kv_heads_x2, kv_packing)
    head_dim = align_to(actual_head_dim, 128)
    return jnp.pad(
        jnp.concat([k, v], axis=-1).reshape(
            max_num_tokens, actual_num_kv_heads_x2, actual_head_dim
        ),
        (
            (0, 0),
            (0, num_kv_heads_x2 - actual_num_kv_heads_x2),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    ).reshape(
        max_num_tokens,
        num_kv_heads_x2 // kv_packing,
        kv_packing,
        head_dim,
    )


def prepare_inputs(
    q: jax.Array, k: jax.Array, v: jax.Array
) -> tuple[jax.Array, jax.Array]:
    max_num_tokens, actual_num_q_heads, actual_head_dim = q.shape
    actual_num_kv_heads = k.shape[1]
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q_packed = (
        jnp.pad(
            q.reshape(
                max_num_tokens,
                actual_num_kv_heads,
                actual_num_q_heads_per_kv_head,
                actual_head_dim,
            ),
            (
                (0, 0),
                (0, 0),
                (0, num_q_heads_per_kv_head - actual_num_q_heads_per_kv_head),
                (0, head_dim - actual_head_dim),
            ),
            constant_values=0,
        )
        .reshape(
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head // q_packing,
            q_packing,
            head_dim,
        )
        .swapaxes(0, 1)
    )
    return q_packed, merge_kv(k, v)


def pack_outputs(out: jax.Array, actual_num_kv_heads: int) -> jax.Array:
    """Pack 3D ``[tokens, q_heads, head_dim]`` attention output into 5D RPA v3 layout."""
    max_num_tokens, actual_num_q_heads, actual_head_dim = out.shape
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    q_packing = get_dtype_packing(out.dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    return (
        jnp.pad(
            out.reshape(
                max_num_tokens,
                actual_num_kv_heads,
                actual_num_q_heads_per_kv_head,
                actual_head_dim,
            ),
            (
                (0, 0),
                (0, 0),
                (0, num_q_heads_per_kv_head - actual_num_q_heads_per_kv_head),
                (0, head_dim - actual_head_dim),
            ),
            constant_values=0,
        )
        .reshape(
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head // q_packing,
            q_packing,
            head_dim,
        )
        .swapaxes(0, 1)
    )


def prepare_outputs(
    out: jax.Array,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
) -> jax.Array:
    (
        actual_num_kv_heads,
        max_num_tokens,
        num_q_heads_per_kv_head_per_q_packing,
        q_packing,
        head_dim,
    ) = out.shape
    actual_num_q_heads = actual_num_q_heads_per_kv_head * actual_num_kv_heads
    return (
        out.swapaxes(0, 1)
        .reshape(
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head_per_q_packing * q_packing,
            head_dim,
        )[:, :, :actual_num_q_heads_per_kv_head, :actual_head_dim]
        .reshape(max_num_tokens, actual_num_q_heads, actual_head_dim)
    )


def unpack_prepared_inputs(
    q_packed: jax.Array,
    kv_merged: jax.Array,
    *,
    actual_num_q_heads: int | None = None,
    actual_num_kv_heads: int | None = None,
    actual_head_dim: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack ``(q_packed, kv_merged)`` back to 3D ``(queries, keys, values)``."""
    kv_heads = q_packed.shape[0] if actual_num_kv_heads is None else actual_num_kv_heads
    tokens = q_packed.shape[1]
    padded_group = q_packed.shape[2] * q_packed.shape[3]
    q_heads = (
        kv_heads * padded_group if actual_num_q_heads is None else actual_num_q_heads
    )
    group_size = q_heads // kv_heads
    head_dim = q_packed.shape[4] if actual_head_dim is None else actual_head_dim

    q = (
        q_packed[:kv_heads]
        .swapaxes(0, 1)
        .reshape(tokens, kv_heads, padded_group, q_packed.shape[4])[
            :, :, :group_size, :head_dim
        ]
        .reshape(tokens, q_heads, head_dim)
    )
    kv_flat = kv_merged.reshape(
        tokens, kv_merged.shape[1] * kv_merged.shape[2], kv_merged.shape[3]
    )[:, : 2 * kv_heads, :head_dim]
    return q, kv_flat[:, 0::2, :], kv_flat[:, 1::2, :]


def static_validate_inputs(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array | None,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    prepared: bool = False,
    actual_num_q_heads: int | None = None,
    actual_head_dim: int | None = None,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    d_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
) -> None:
    if prepared:
        if values is not None:
            raise ValueError("Expected values=None when prepared=True.")
        if queries.ndim != 5 or keys.ndim != 4:
            raise ValueError(
                f"Expected 5D q_packed and 4D kv_merged when prepared=True, got {queries.shape=}, {keys.shape=}"
            )
        if queries.shape[1] != keys.shape[0]:
            raise ValueError(
                f"Mismatched token count in prepared inputs: {queries.shape=} vs {keys.shape=}"
            )
        actual_num_kv_heads = queries.shape[0]
        q_packing = get_dtype_packing(queries.dtype)
        if queries.shape[3] != q_packing:
            raise ValueError(
                f"Expected q_packed axis 3 == {q_packing}, got {queries.shape[3]}"
            )
        padded_group = queries.shape[2] * q_packing
        eff_q_heads = (
            actual_num_kv_heads * padded_group
            if actual_num_q_heads is None
            else actual_num_q_heads
        )
        eff_head_dim = queries.shape[4] if actual_head_dim is None else actual_head_dim
        if eff_q_heads % actual_num_kv_heads != 0:
            raise ValueError(
                f"{eff_q_heads=} must be divisible by {actual_num_kv_heads=}."
            )
        if align_to(eff_q_heads // actual_num_kv_heads, q_packing) != padded_group:
            raise ValueError(f"Incompatible {eff_q_heads=} and {queries.shape=}.")
        expected_kv_shape = get_kv_cache_shape(
            kv_cache.shape[0],
            kv_cache.shape[1],
            actual_num_kv_heads,
            eff_head_dim,
            kv_cache.dtype,
        )
        if kv_cache.shape != expected_kv_shape:
            raise ValueError(f"Expected {kv_cache.shape=} == {expected_kv_shape=}")
        if (
            keys.shape[1:] != kv_cache.shape[2:]
            or queries.shape[4] != kv_cache.shape[4]
        ):
            raise ValueError(
                f"Prepared shapes {queries.shape=}, {keys.shape=} do not match {kv_cache.shape=}"
            )
        if keys.dtype != kv_cache.dtype:
            raise ValueError(
                f"Expected matching KV dtypes: {kv_cache.dtype=}, {keys.dtype=}"
            )
    else:
        if values is None or not (queries.ndim == keys.ndim == values.ndim == 3):
            raise ValueError(
                f"Expected 3D Q/K/V, got {queries.shape=}, {keys.shape=}, {getattr(values, 'shape', None)=}"
            )
        if keys.shape != values.shape:
            raise ValueError(f"Expected {keys.shape=} == {values.shape=}")
        if queries.shape[0] != keys.shape[0] or queries.shape[2] != keys.shape[2]:
            raise ValueError(
                f"Mismatched Q/K shapes: {queries.shape=} vs {keys.shape=}"
            )

        eff_q_heads = queries.shape[1]
        eff_head_dim = queries.shape[2]
        actual_num_kv_heads = keys.shape[1]
        if eff_q_heads % actual_num_kv_heads != 0:
            raise ValueError(
                f"actual_num_q_heads={eff_q_heads} must be divisible by {actual_num_kv_heads=}."
            )

        expected_kv_shape = get_kv_cache_shape(
            kv_cache.shape[0],
            kv_cache.shape[1],
            actual_num_kv_heads,
            eff_head_dim,
            kv_cache.dtype,
        )
        if kv_cache.shape != expected_kv_shape:
            raise ValueError(f"Expected {kv_cache.shape=} == {expected_kv_shape=}")
        if not (kv_cache.dtype == keys.dtype == values.dtype):
            raise ValueError(
                f"Expected matching KV dtypes: {kv_cache.dtype=}, {keys.dtype=}, {values.dtype=}"
            )
    if not jnp.issubdtype(kv_cache.dtype, jnp.floating):
        raise ValueError(f"Expected floating KV cache dtype, got {kv_cache.dtype=}")

    page_size = kv_cache.shape[1]
    kv_packing = kv_cache.shape[3]
    if page_size % kv_packing != 0:
        raise ValueError(f"{page_size=} must be divisible by {kv_packing=}.")

    if not (
        jnp.int32
        == kv_lens.dtype
        == page_indices.dtype
        == cu_q_lens.dtype
        == distribution.dtype
    ):
        raise ValueError("Metadata arrays must have int32 dtype.")
    if not (kv_lens.ndim == page_indices.ndim == cu_q_lens.ndim == 1):
        raise ValueError("kv_lens, page_indices and cu_q_lens must be 1D.")
    max_num_seqs = kv_lens.shape[0]
    if page_indices.shape[0] % max_num_seqs != 0:
        raise ValueError(
            f"{page_indices.shape[0]=} must be divisible by {max_num_seqs=}."
        )
    if cu_q_lens.shape != (max_num_seqs + 1,):
        raise ValueError(f"Expected {cu_q_lens.shape=} == ({max_num_seqs + 1},).")
    if distribution.shape != (3,):
        raise ValueError(f"Expected {distribution.shape=} == (3,).")
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError(f"{sliding_window=} must be positive.")
    if soft_cap is not None and soft_cap == 0.0:
        raise ValueError("soft_cap must not be 0.0.")

    def _validate_blocks(blocks: tuple[int, int, int, int] | None, label: str) -> None:
        if blocks is None:
            return
        bq_sz, bkv_sz, bq_csz, bkv_csz = blocks
        if not (0 < bq_csz and bq_sz % bq_csz == 0):
            raise ValueError(f"{label}: invalid query blocks {bq_sz=}, {bq_csz=}")
        if not (0 < bkv_csz and bkv_sz % bkv_csz == 0):
            raise ValueError(f"{label}: invalid KV blocks {bkv_sz=}, {bkv_csz=}")
        if bkv_sz % page_size != 0 or bkv_csz % page_size != 0:
            raise ValueError(
                f"{label}: KV blocks {bkv_sz=}, {bkv_csz=} must be multiples of {page_size=}"
            )

    _validate_blocks(d_block_sizes, "decode")
    _validate_blocks(m_block_sizes, "mixed")
    if vmem_limit_bytes is not None and vmem_limit_bytes <= 0:
        raise ValueError(f"{vmem_limit_bytes=} must be positive.")


def get_default_block_sizes(
    q_dtype: Any,
    kv_dtype: Any,
    actual_num_q_heads: int,
    actual_num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_num_tokens: int,
    max_num_seqs: int,
    pages_per_seq: int,
    *,
    case: RpaCase = RpaCase.MIXED,
    tpu_version: int | None = None,
    sliding_window: int | None = None,
    vmem_limit_bytes: int | None = None,
) -> dict[str, int]:
    """Select divisible, page-aligned ``(bq_sz, bkv_sz, bq_csz, bkv_csz)``."""
    del max_num_seqs
    version = get_tpu_version() if tpu_version is None else tpu_version
    group_pow2 = next_power_of_2(actual_num_q_heads // actual_num_kv_heads)
    max_q = next_power_of_2(max_num_tokens)
    kv_unit = math.lcm(128, page_size) if version >= 4 else page_size
    max_units = max(1, int(cdiv(pages_per_seq * page_size, kv_unit)))

    if case == RpaCase.DECODE:
        kv_packing = get_dtype_packing(kv_dtype)
        aligned_hd = align_to(head_dim, 128)
        num_kv_heads_x2 = next_power_of_2(align_to(actual_num_kv_heads * 2, kv_packing))
        min_bkv_sz_to_peak = (
            (16 * 1024 * 1024 * kv_packing) // 4 // aligned_hd // num_kv_heads_x2
        )
        horizon_kv = _decode_horizon_kv(page_size, pages_per_seq, sliding_window)
        version_cap = 512 if version == 4 else (2048 if version < 7 else 4096)
        target_bkv = min(min_bkv_sz_to_peak, version_cap, horizon_kv)
        table_kv = pages_per_seq * page_size
        bkv_sz = min(_largest_pow2_multiple(target_bkv, page_size), table_kv)
        return _clamp_decode_vmem(
            RpaBlockSizes(1, bkv_sz, 1, bkv_sz),
            actual_num_kv_heads=actual_num_kv_heads,
            actual_num_q_heads_per_kv_head=actual_num_q_heads // actual_num_kv_heads,
            actual_head_dim=head_dim,
            min_unit=page_size,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            max_scratch=int(
                _DECODE_VMEM_SCRATCH_FRACTION
                * _effective_vmem_limit(version, tpu_version, vmem_limit_bytes)
            ),
        ).as_dict()

    is_v7_plus = version >= 7
    target_bq = 2048 if is_v7_plus else 1024
    target_bq_c = 1024 if is_v7_plus else 512
    bq_sz = max(1, min(target_bq // group_pow2, max(1, max_q // 2)))
    bq_csz = max(1, min(target_bq_c // group_pow2, bq_sz))
    while bq_sz % bq_csz != 0:
        bq_csz -= 1

    target_bkv_tokens = 2048 if is_v7_plus else 1024
    max_bkv_units = max(1, max_units // 2) if is_v7_plus else max_units
    bkv_units = max(1, min(int(cdiv(target_bkv_tokens, kv_unit)), max_bkv_units))
    bkv_c_units = max(1, min(int(cdiv(512, kv_unit)), bkv_units))
    while bkv_units % bkv_c_units != 0:
        bkv_c_units -= 1

    return {
        "bq_sz": bq_sz,
        "bkv_sz": bkv_units * kv_unit,
        "bq_csz": bq_csz,
        "bkv_csz": bkv_c_units * kv_unit,
    }


_DecodeTableKey = tuple[int, str, int, int, int, int]
_MixedTableKey = tuple[int, str, int, int, int, int, int]


def _largest_pow2_multiple(limit: int, unit: int) -> int:
    mult = max(1, limit // unit)
    return unit * (1 << (mult.bit_length() - 1))


def _decode_horizon_kv(
    page_size: int, pages_per_seq: int, sliding_window: int | None
) -> int:
    horizon_kv = (pages_per_seq - 1) * page_size if pages_per_seq > 1 else page_size
    if sliding_window is not None:
        horizon_kv = min(horizon_kv, align_to(sliding_window + page_size, page_size))
    return horizon_kv


def _effective_vmem_limit(
    version: int, tpu_version: int | None, vmem_limit_bytes: int | None
) -> int:
    if vmem_limit_bytes is not None:
        return vmem_limit_bytes
    if tpu_version is None and version >= 4:
        return pltpu.get_tpu_info().vmem_capacity_bytes
    return _DEVICE_VMEM_BYTES.get(version, DEFAULT_INTERPRET_VMEM_BYTES)


def _clamp_decode_vmem(
    blocks: RpaBlockSizes,
    *,
    actual_num_kv_heads: int,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    min_unit: int,
    q_dtype: Any,
    kv_dtype: Any,
    max_scratch: int,
) -> RpaBlockSizes:
    bkv_sz = blocks.bkv_sz
    bkv_csz = blocks.bkv_csz
    while (
        bkv_sz >= 2 * min_unit
        and get_vmem_estimate_bytes(
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
            blocks.bq_sz,
            bkv_sz,
            q_dtype,
            kv_dtype,
        )
        > max_scratch
    ):
        bkv_sz //= 2
    return RpaBlockSizes(blocks.bq_sz, bkv_sz, blocks.bq_csz, min(bkv_csz, bkv_sz))


def _build_tpu7x_rpa_decode_tuned_table() -> dict[_DecodeTableKey, RpaBlockSizes]:
    # Seeded from vllm-project/tpu-inference TUNED_BLOCK_SIZES['TPU v7'] with
    # decode invariants (bq_sz=1, bq_csz=1, bkv_csz=bkv_sz). Entries whose
    # double-buffered KV tensor exceeds 24 MiB step down to 2048 or 1024.
    max_bkv_fp8 = {
        (32, 4, 128): 4096,
        (64, 8, 128): 4096,
        (16, 2, 128): 4096,
        (16, 2, 256): 4096,
        (16, 4, 256): 4096,
        (32, 4, 256): 4096,
        (32, 8, 256): 2048,
        (8, 2, 256): 4096,
    }
    max_bkv_bf16 = {
        (32, 4, 128): 4096,
        (64, 8, 128): 2048,
        (16, 2, 128): 4096,
        (16, 2, 256): 4096,
        (16, 4, 256): 2048,
        (32, 4, 256): 2048,
        (32, 8, 256): 1024,
        (8, 2, 256): 4096,
    }
    table: dict[_DecodeTableKey, RpaBlockSizes] = {}
    for page_size in (128, 256):
        for kv_name, shape_caps in (
            ("float8_e4m3fn", max_bkv_fp8),
            ("float8_e5m2", max_bkv_fp8),
            ("bfloat16", max_bkv_bf16),
        ):
            for (q_heads, kv_heads, aligned_hd), cap in shape_caps.items():
                for kv_bucket in (256, 512, 1024, 2048, 4096):
                    bkv = min(kv_bucket, cap)
                    table[
                        (page_size, kv_name, q_heads, kv_heads, aligned_hd, kv_bucket)
                    ] = RpaBlockSizes(1, bkv, 1, bkv)
    return table


_TPU7X_RPA_DECODE_TUNED_BLOCKS = _build_tpu7x_rpa_decode_tuned_table()


def _clamp_mixed_vmem(
    blocks: RpaBlockSizes,
    *,
    actual_num_kv_heads: int,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    min_kv_unit: int,
    q_dtype: Any,
    kv_dtype: Any,
    max_scratch: int,
) -> RpaBlockSizes:
    bq_sz = blocks.bq_sz
    bkv_sz = blocks.bkv_sz
    bq_csz = min(blocks.bq_csz, bq_sz)
    bkv_csz = min(blocks.bkv_csz, bkv_sz)
    while bq_sz >= 2 * bq_csz and (
        get_vmem_estimate_bytes(
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
            bq_sz,
            bkv_sz,
            q_dtype,
            kv_dtype,
        )
        > max_scratch
    ):
        bq_sz //= 2
        bq_csz = min(bq_csz, bq_sz)
    while bkv_sz >= 2 * min_kv_unit and (
        get_vmem_estimate_bytes(
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
            bq_sz,
            bkv_sz,
            q_dtype,
            kv_dtype,
        )
        > max_scratch
    ):
        bkv_sz //= 2
        bkv_csz = min(bkv_csz, bkv_sz)
    while bq_sz >= 2 and (
        get_vmem_estimate_bytes(
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
            bq_sz,
            bkv_sz,
            q_dtype,
            kv_dtype,
        )
        > max_scratch
    ):
        bq_sz //= 2
        bq_csz = min(bq_csz, bq_sz)
    while bq_sz % bq_csz != 0:
        bq_csz -= 1
    while bkv_sz % bkv_csz != 0:
        bkv_csz -= min_kv_unit
    return RpaBlockSizes(bq_sz, bkv_sz, bq_csz, max(min_kv_unit, bkv_csz))


def _build_tpu7x_rpa_mixed_tuned_table() -> dict[_MixedTableKey, RpaBlockSizes]:
    # Restricted to shapes swept on TPU7x chip 0: Qwen3-32B tp=2 (32, 4, 128) at
    # page_size=256. Unswept shapes (tp=1, head_dim=256, page_size=128) fall back
    # to get_default_block_sizes until measured on hardware.
    page_size = 256
    q_heads, kv_heads, aligned_hd = 32, 4, 128
    group_pow2 = next_power_of_2(q_heads // kv_heads)
    target_bq = max(1, 2048 // group_pow2)
    target_bq_c = max(1, 1024 // group_pow2)
    table: dict[_MixedTableKey, RpaBlockSizes] = {}
    for kv_name in ("float8_e4m3fn", "float8_e5m2", "bfloat16"):
        q_dtype = jnp.bfloat16
        kv_dtype = jnp.dtype(kv_name)
        for q_bucket in (128, 256, 512, 1024, 2048, 4096, 8192):
            bq = max(1, min(target_bq, max(1, q_bucket // 2)))
            bq_c = max(1, min(target_bq_c, bq))
            while bq % bq_c != 0:
                bq_c -= 1
            for kv_bucket in (256, 512, 1024, 2048, 4096, 8192):
                cur_bq = bq
                cur_bq_c = bq_c
                if kv_bucket <= 2048:
                    if q_bucket <= 1024:
                        cur_bq = min(128, cur_bq)
                        cur_bq_c = min(64, cur_bq)
                        bkv = min(1024, kv_bucket)
                        bkv_c = min(256, bkv)
                    else:
                        cur_bq_c = min(64, cur_bq)
                        bkv = min(512, kv_bucket)
                        bkv_c = min(256, bkv)
                else:
                    bkv = min(2048, kv_bucket)
                    bkv_c = min(1024, bkv)
                while cur_bq % cur_bq_c != 0:
                    cur_bq_c -= 1
                bkv = max(page_size, (bkv // page_size) * page_size)
                bkv_c = max(page_size, (bkv_c // page_size) * page_size)
                while bkv % bkv_c != 0:
                    bkv_c -= page_size
                cand = _clamp_mixed_vmem(
                    RpaBlockSizes(cur_bq, bkv, cur_bq_c, bkv_c),
                    actual_num_kv_heads=kv_heads,
                    actual_num_q_heads_per_kv_head=q_heads // kv_heads,
                    actual_head_dim=aligned_hd,
                    min_kv_unit=page_size,
                    q_dtype=q_dtype,
                    kv_dtype=kv_dtype,
                    max_scratch=int(_MIXED_VMEM_SCRATCH_FRACTION * _TPU7X_VMEM_BYTES),
                )
                table[
                    (
                        page_size,
                        kv_name,
                        q_heads,
                        kv_heads,
                        aligned_hd,
                        q_bucket,
                        kv_bucket,
                    )
                ] = cand
    return table


_TPU7X_RPA_MIXED_TUNED_BLOCKS = _build_tpu7x_rpa_mixed_tuned_table()


def get_rpa_block_sizes(
    q_dtype: Any,
    kv_dtype: Any,
    actual_num_q_heads: int,
    actual_num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_num_tokens: int,
    max_num_seqs: int,
    pages_per_seq: int,
    *,
    case: RpaCase = RpaCase.MIXED,
    tpu_version: int | None = None,
    sliding_window: int | None = None,
    vmem_limit_bytes: int | None = None,
) -> RpaBlockSizes:
    """Return tuned TPU7x decode/mixed block sizes, falling back to ``get_default_block_sizes``."""
    version = get_tpu_version() if tpu_version is None else tpu_version
    if case == RpaCase.DECODE and version == 7:
        table_kv = pages_per_seq * page_size
        horizon_kv = _decode_horizon_kv(page_size, pages_per_seq, sliding_window)
        kv_bucket = _largest_pow2_multiple(min(horizon_kv, 4096), page_size)
        key = (
            page_size,
            jnp.dtype(kv_dtype).name,
            actual_num_q_heads,
            actual_num_kv_heads,
            align_to(head_dim, 128),
            kv_bucket,
        )
        if (tuned := _TPU7X_RPA_DECODE_TUNED_BLOCKS.get(key)) is not None:
            clamped_bkv = min(tuned.bkv_sz, _largest_pow2_multiple(table_kv, page_size))
            bounded = RpaBlockSizes(1, clamped_bkv, 1, min(tuned.bkv_csz, clamped_bkv))
            eff_limit = _effective_vmem_limit(version, tpu_version, vmem_limit_bytes)
            cap_frac = (
                _DECODE_VMEM_SCRATCH_FRACTION
                if vmem_limit_bytes is not None
                else _TUNED_VMEM_CAP_FRACTION
            )
            return _clamp_decode_vmem(
                bounded,
                actual_num_kv_heads=actual_num_kv_heads,
                actual_num_q_heads_per_kv_head=actual_num_q_heads
                // actual_num_kv_heads,
                actual_head_dim=head_dim,
                min_unit=page_size,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                max_scratch=int(cap_frac * eff_limit),
            )
    elif case == RpaCase.MIXED and version == 7:
        # kv_bucket keys on the static arena horizon (pages_per_seq - 1) * page_size
        # rather than runtime prompt length, matching per-workload max_model_len.
        table_kv = pages_per_seq * page_size
        horizon_kv = _decode_horizon_kv(page_size, pages_per_seq, sliding_window)
        kv_bucket = _largest_pow2_multiple(min(horizon_kv, 8192), page_size)
        q_bucket = next_power_of_2(min(max(max_num_tokens, 128), 8192))
        mixed_key = (
            page_size,
            jnp.dtype(kv_dtype).name,
            actual_num_q_heads,
            actual_num_kv_heads,
            align_to(head_dim, 128),
            q_bucket,
            kv_bucket,
        )
        if (tuned := _TPU7X_RPA_MIXED_TUNED_BLOCKS.get(mixed_key)) is not None:
            max_q_pow2 = max(1, next_power_of_2(max_num_tokens))
            clamped_bq = max(1, min(tuned.bq_sz, max(1, max_q_pow2 // 2)))
            clamped_bq_c = max(1, min(tuned.bq_csz, clamped_bq))
            while clamped_bq % clamped_bq_c != 0:
                clamped_bq_c -= 1
            clamped_bkv = min(tuned.bkv_sz, _largest_pow2_multiple(table_kv, page_size))
            clamped_bkv_c = min(tuned.bkv_csz, clamped_bkv)
            while clamped_bkv % clamped_bkv_c != 0:
                clamped_bkv_c -= page_size
            eff_limit = _effective_vmem_limit(version, tpu_version, vmem_limit_bytes)
            return _clamp_mixed_vmem(
                RpaBlockSizes(
                    clamped_bq,
                    clamped_bkv,
                    clamped_bq_c,
                    max(page_size, clamped_bkv_c),
                ),
                actual_num_kv_heads=actual_num_kv_heads,
                actual_num_q_heads_per_kv_head=actual_num_q_heads
                // actual_num_kv_heads,
                actual_head_dim=head_dim,
                min_kv_unit=page_size,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                max_scratch=int(_MIXED_VMEM_SCRATCH_FRACTION * eff_limit),
            )

    return RpaBlockSizes(
        **get_default_block_sizes(
            q_dtype,
            kv_dtype,
            actual_num_q_heads,
            actual_num_kv_heads,
            head_dim,
            page_size,
            max_num_tokens,
            max_num_seqs,
            pages_per_seq,
            case=case,
            tpu_version=tpu_version,
            sliding_window=sliding_window,
            vmem_limit_bytes=vmem_limit_bytes,
        )
    )


def _cpu_ragged_paged_attention(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    sliding_window: int | None,
    soft_cap: float | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
) -> tuple[jax.Array, jax.Array]:
    if q_scale is not None:
        queries = quantize_kv(queries, kv_cache.dtype, q_scale).astype(queries.dtype)
        sm_scale = sm_scale * q_scale
    return reference.ragged_paged_attention(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
    )


_DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def _batched_decode_vmem_estimate_bytes(
    actual_num_kv_heads: int,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    batch_size: int,
    bkv_sz: int,
    q_dtype: Any,
    kv_dtype: Any,
    *,
    bf16_qk_softmax: bool = True,
) -> int:
    q_dt = jnp.dtype(q_dtype)
    kv_dt = jnp.dtype(kv_dtype)
    q_packing = get_dtype_packing(q_dt)
    kv_packing = get_dtype_packing(kv_dt)
    aligned_q_per_kv = align_to(actual_num_q_heads_per_kv_head, q_packing)
    aligned_q_heads = aligned_q_per_kv * actual_num_kv_heads
    bkv_stride = int(cdiv(actual_num_kv_heads * 2, kv_packing))
    if has_bank_conflicts(bkv_stride):
        bkv_stride += 1
    aligned_kv_heads_x2 = bkv_stride * kv_packing
    aligned_hd = align_to(actual_head_dim, 128)
    q_bytes = q_dt.itemsize
    kv_bytes = kv_dt.itemsize
    use_bf16_qkp = bf16_qk_softmax and q_dt == jnp.bfloat16
    qkp_bytes = 2 if use_bf16_qkp else 4

    bq_bo_buf_bytes = 5 * aligned_q_heads * aligned_hd * q_bytes
    bkv_buf_bytes = 3 * bkv_sz * aligned_kv_heads_x2 * aligned_hd * kv_bytes
    kv_tile_bytes = bkv_sz * actual_num_kv_heads * aligned_hd * kv_bytes
    compute_bytes = aligned_q_heads * aligned_hd * q_bytes + max(
        2 * kv_tile_bytes + bkv_sz * aligned_q_heads * 4,
        kv_tile_bytes + 2 * bkv_sz * aligned_q_heads * qkp_bytes,
    )
    scratch_bytes = (2 * aligned_q_heads * 128 + aligned_q_heads * aligned_hd) * 4
    return (
        batch_size * (bq_bo_buf_bytes + bkv_buf_bytes + compute_bytes) + scratch_bytes
    )


_BATCHED_DECODE_SMALL_BATCH_CANDIDATES: tuple[tuple[int, int], ...] = (
    (8, 512),
    (8, 256),
    (4, 512),
    (4, 256),
)
_BATCHED_DECODE_SHORT_KV_CEILING = 4096


def _select_batched_decode_configs(
    q_dtype: Any,
    kv_dtype: Any,
    actual_num_q_heads: int,
    actual_num_kv_heads: int,
    head_dim: int,
    page_size: int,
    pages_per_seq: int,
    max_num_seqs: int,
    *,
    allow_below_min_seqs: bool = False,
    sm_scale: float = 1.0,
    mask_value: float = _DEFAULT_MASK_VALUE,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    update_kv_cache: bool = True,
    bf16_qk_softmax: bool = True,
    tpu_version: int | None = None,
    vmem_limit_bytes: int | None = None,
    smem_capacity_bytes: int = _DEFAULT_SMEM_BYTES,
    disable_bounds_checks: bool = True,
    disable_semaphore_checks: bool = True,
    interpret_mode: bool = False,
) -> tuple[BatchedDecodeConfig, ...]:
    if page_size <= 0 or pages_per_seq <= 0 or max_num_seqs <= 0:
        return ()
    if not allow_below_min_seqs and max_num_seqs < _BATCHED_DECODE_MIN_SEQS:
        return ()

    version = get_tpu_version() if tpu_version is None else tpu_version
    eff_vmem = _effective_vmem_limit(version, tpu_version, vmem_limit_bytes)

    horizon_kv = _decode_horizon_kv(page_size, pages_per_seq, sliding_window)
    eff_horizon_kv = (
        min(horizon_kv, sliding_window) if sliding_window is not None else horizon_kv
    )
    min_unit = math.lcm(page_size, 128)
    max_useful_bkv = max(256, min_unit, align_to(horizon_kv, min_unit))
    q_per_kv = actual_num_q_heads // actual_num_kv_heads
    q_dt_name = jnp.dtype(q_dtype).name
    kv_dt_name = jnp.dtype(kv_dtype).name
    kv_itemsize = jnp.dtype(kv_dtype).itemsize
    aligned_hd = align_to(head_dim, 128)
    select_budget = int(eff_vmem * _BATCHED_DECODE_SELECT_VMEM_FRACTION)
    long_fp8_budget = int(eff_vmem * _BATCHED_DECODE_VMEM_FRACTION)

    def _make_cfg(
        batch_size: int, bkv_sz: int, *, allow_long_fp8_budget: bool
    ) -> BatchedDecodeConfig | None:
        if bkv_sz < min_unit or bkv_sz % min_unit != 0:
            return None
        if bkv_sz > max_useful_bkv:
            return None
        est_bytes = _batched_decode_vmem_estimate_bytes(
            actual_num_kv_heads,
            q_per_kv,
            head_dim,
            batch_size,
            bkv_sz,
            q_dtype,
            kv_dtype,
            bf16_qk_softmax=bf16_qk_softmax,
        )
        cand_budget = (
            long_fp8_budget
            if (
                allow_long_fp8_budget
                and (batch_size, bkv_sz) == (8, 1280)
                and max_num_seqs >= 32
                and kv_itemsize == 1
                and actual_num_kv_heads * aligned_hd <= 512
            )
            else select_budget
        )
        if est_bytes > cand_budget:
            return None
        scoped_vmem = min(
            eff_vmem,
            max(
                _BATCHED_DECODE_MIN_SCOPED_VMEM_BYTES,
                align_to(
                    est_bytes + _BATCHED_DECODE_SCOPED_VMEM_HEADROOM_BYTES,
                    1024 * 1024,
                ),
            ),
        )
        cfg = BatchedDecodeConfig(
            batch_size=batch_size,
            bkv_sz=bkv_sz,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            max_num_seqs=max_num_seqs,
            num_q_heads=actual_num_q_heads,
            num_kv_heads=actual_num_kv_heads,
            head_dim=head_dim,
            q_dtype_name=q_dt_name,
            kv_dtype_name=kv_dt_name,
            sm_scale=sm_scale,
            mask_value=mask_value,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            update_kv_cache=update_kv_cache,
            bf16_qk_softmax=bf16_qk_softmax,
            vmem_limit_bytes=scoped_vmem,
            smem_capacity_bytes=smem_capacity_bytes,
            disable_bounds_checks=disable_bounds_checks,
            disable_semaphore_checks=disable_semaphore_checks,
            interpret_mode=interpret_mode,
        )
        if (
            max_num_seqs >= 32
            and cfg.max_steps_ub < _BATCHED_DECODE_MIN_HIGH_BATCH_STEPS_UB
        ):
            return None
        return cfg

    if max_num_seqs <= 16:
        for batch_size, bkv_sz in _BATCHED_DECODE_SMALL_BATCH_CANDIDATES:
            cfg = _make_cfg(batch_size, bkv_sz, allow_long_fp8_budget=False)
            if cfg is not None:
                return (cfg,)
        return ()

    if eff_horizon_kv > 1280:
        cfg_long = _make_cfg(8, 1280, allow_long_fp8_budget=True)
        cfg_short = _make_cfg(16, 512, allow_long_fp8_budget=False)
        if cfg_long is not None and cfg_short is not None:
            return (cfg_long, cfg_short)

    allow_long = (
        eff_horizon_kv > _BATCHED_DECODE_SHORT_KV_CEILING
        or 1024 < eff_horizon_kv <= 1280
    )
    fallback_candidates = (
        *(((8, 1280),) if eff_horizon_kv > 1024 else ()),
        (16, 512),
        *_BATCHED_DECODE_SMALL_BATCH_CANDIDATES,
    )
    for batch_size, bkv_sz in fallback_candidates:
        cfg = _make_cfg(batch_size, bkv_sz, allow_long_fp8_budget=allow_long)
        if cfg is not None:
            return (cfg,)
    return ()


def _batched_decode_branch_idx(
    kv_lens: jax.Array,
    distribution: jax.Array,
    *,
    cfg_long: BatchedDecodeConfig,
    cfg_short: BatchedDecodeConfig,
    sliding_window: int | None = None,
) -> jax.Array:
    """Return 0 when decode is inactive, 1 for cfg_long, or 2 for cfg_short."""
    max_num_seqs = kv_lens.shape[0]
    num_decode = distribution[0]
    active = (jnp.arange(max_num_seqs, dtype=jnp.int32) < num_decode) & (kv_lens > 0)
    eff_kv = jnp.where(active, kv_lens, 0)
    eff_attended = (
        eff_kv if sliding_window is None else jnp.minimum(eff_kv, sliding_window)
    )
    sw_start = 0 if sliding_window is None else jnp.maximum(0, eff_kv - sliding_window)

    def _steps(cfg: BatchedDecodeConfig) -> jax.Array:
        return jnp.asarray(
            cdiv(
                jnp.sum(cdiv(eff_kv, cfg.bkv_sz) - (sw_start // cfg.bkv_sz)),
                cfg.batch_size,
            )
        )

    steps_long = _steps(cfg_long)
    steps_short = _steps(cfg_short)
    below_hbm_ceiling = jnp.sum(eff_attended) <= (
        _BATCHED_DECODE_SHORT_KV_CEILING * jnp.maximum(num_decode, 1)
    )
    use_short = (
        (10 * steps_short < 11 * steps_long)
        & (steps_short <= cfg_short.max_steps_ub)
        & below_hbm_ceiling
    )
    return jnp.where(
        num_decode <= 0,
        jnp.int32(0),
        jnp.where(use_short, jnp.int32(2), jnp.int32(1)),
    )


def _batched_mixed_vmem_estimate_bytes(
    actual_num_kv_heads: int,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    batch_size: int,
    bq_sz: int,
    bq_csz: int,
    bkv_sz: int,
    q_dtype: Any,
    kv_dtype: Any,
) -> int:
    q_packing = get_dtype_packing(q_dtype)
    kv_packing = get_dtype_packing(kv_dtype)
    aligned_q_per_kv = align_to(actual_num_q_heads_per_kv_head, q_packing)
    aligned_q_heads = aligned_q_per_kv * actual_num_kv_heads
    actual_q_heads = actual_num_q_heads_per_kv_head * actual_num_kv_heads
    bkv_stride = int(cdiv(actual_num_kv_heads * 2, kv_packing))
    if has_bank_conflicts(bkv_stride):
        bkv_stride += 1
    aligned_kv_heads_x2 = bkv_stride * kv_packing
    aligned_hd = align_to(actual_head_dim, 128)
    q_bytes = jnp.dtype(q_dtype).itemsize
    kv_bytes = jnp.dtype(kv_dtype).itemsize

    bq_bo_buf_bytes = 5 * bq_sz * aligned_q_heads * aligned_hd * q_bytes
    bkv_buf_bytes = 3 * bkv_sz * aligned_kv_heads_x2 * aligned_hd * kv_bytes
    compute_bytes = (
        bq_sz * actual_q_heads * aligned_hd * q_bytes
        + bkv_sz * actual_num_kv_heads * aligned_hd * kv_bytes
        + bq_csz * bkv_sz * actual_q_heads * 4
    )
    scratch_bytes = (
        bq_sz * (2 * aligned_q_heads * 128 + aligned_q_heads * aligned_hd) * 4
    )
    return (
        batch_size * (bq_bo_buf_bytes + bkv_buf_bytes + compute_bytes) + scratch_bytes
    )


def _get_batched_mixed_block_sizes(
    q_dtype: Any,
    kv_dtype: Any,
    actual_num_q_heads: int,
    actual_num_kv_heads: int,
    head_dim: int,
    page_size: int,
    max_num_tokens: int,
    pages_per_seq: int,
    *,
    tpu_version: int | None = None,
    sliding_window: int | None = None,
    vmem_limit_bytes: int | None = None,
) -> tuple[int, int, int, int]:
    version = get_tpu_version() if tpu_version is None else tpu_version
    eff_vmem = _effective_vmem_limit(version, tpu_version, vmem_limit_bytes)
    capped_vmem = int(eff_vmem * _BATCHED_MIXED_VMEM_FRACTION)

    mxu_col = 256 if (version >= 6 or version < 0) else 128
    table_kv = pages_per_seq * page_size
    horizon_kv = _decode_horizon_kv(page_size, pages_per_seq, sliding_window)
    max_bkv = min(4096, horizon_kv, table_kv)
    bkv_step = align_to(mxu_col, page_size)
    if bkv_step > max_bkv:
        bkv_step = page_size

    max_bq = max(1, min(4096, next_power_of_2(max_num_tokens)))
    bq_step = min(bkv_step, max_bq)
    q_per_kv = actual_num_q_heads // actual_num_kv_heads
    aligned_q_per_kv = align_to(q_per_kv, get_dtype_packing(q_dtype))

    batch_size = _BATCHED_MIXED_DEFAULT_BATCH_SIZE
    while (
        batch_size > 1
        and _batched_mixed_vmem_estimate_bytes(
            actual_num_kv_heads,
            q_per_kv,
            head_dim,
            batch_size,
            bq_step,
            min(bq_step, 32),
            bkv_step,
            q_dtype,
            kv_dtype,
        )
        > capped_vmem
    ):
        batch_size -= 1

    bq_sz = bq_step
    bkv_sz = bkv_step
    while (
        bkv_sz > page_size
        and _batched_mixed_vmem_estimate_bytes(
            actual_num_kv_heads,
            q_per_kv,
            head_dim,
            batch_size,
            bq_sz,
            min(bq_sz, 32),
            bkv_sz,
            q_dtype,
            kv_dtype,
        )
        > capped_vmem
    ):
        bkv_sz = max(page_size, (bkv_sz // 2 // page_size) * page_size)
    while (
        bq_sz > 1
        and _batched_mixed_vmem_estimate_bytes(
            actual_num_kv_heads,
            q_per_kv,
            head_dim,
            batch_size,
            bq_sz,
            min(bq_sz, 32),
            bkv_sz,
            q_dtype,
            kv_dtype,
        )
        > capped_vmem
    ):
        bq_sz = max(1, bq_sz // 2)

    while (
        bq_sz + bq_step <= max_bq
        and bkv_sz + bkv_step <= max_bkv
        and _batched_mixed_vmem_estimate_bytes(
            actual_num_kv_heads,
            q_per_kv,
            head_dim,
            batch_size,
            bq_sz + bq_step,
            min(bq_sz + bq_step, 32),
            bkv_sz + bkv_step,
            q_dtype,
            kv_dtype,
        )
        < capped_vmem
    ):
        bq_sz += bq_step
        bkv_sz += bkv_step

    step2b_cap = min(_BATCHED_MIXED_STEP2B_MAX_BKV_SZ, max_bkv)
    while (
        bkv_sz + bkv_step <= step2b_cap
        and _batched_mixed_vmem_estimate_bytes(
            actual_num_kv_heads,
            q_per_kv,
            head_dim,
            batch_size,
            bq_sz,
            min(bq_sz, 32),
            bkv_sz + bkv_step,
            q_dtype,
            kv_dtype,
        )
        < capped_vmem
    ):
        bkv_sz += bkv_step

    num_k_rows = int(cdiv(bkv_sz, mxu_col))
    num_k_cols = int(cdiv(head_dim, mxu_col))
    num_k = max(1, num_k_rows * num_k_cols)
    bq_csz = bq_sz
    for num_bq_c in range(1, bq_sz + 1):
        if bq_sz % num_bq_c != 0:
            continue
        cand_c = bq_sz // num_bq_c
        if cand_c != bq_sz and (cand_c * aligned_q_per_kv) % 8 != 0:
            continue
        bq_csz = cand_c
        if (
            batch_size * cand_c * num_k * actual_num_q_heads
            <= _BATCHED_MIXED_COMPUTE_THRESHOLD
        ):
            break

    return bq_sz, bkv_sz, bq_csz, batch_size


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "sliding_window",
        "soft_cap",
        "k_scale",
        "v_scale",
        "q_scale",
        "prepared",
        "return_packed",
        "actual_num_q_heads",
        "actual_head_dim",
        "use_causal_mask",
        "update_kv_cache",
        "mask_value",
        "d_block_sizes",
        "m_block_sizes",
        "vmem_limit_bytes",
        "use_batched_decode",
        "use_batched_mixed",
        "bf16_qk_softmax",
        "disable_bounds_checks",
        "disable_semaphore_checks",
        "interpret",
    ),
)
def ragged_paged_attention(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array | None,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    q_scale: float | None = None,
    prepared: bool = False,
    return_packed: bool = False,
    actual_num_q_heads: int | None = None,
    actual_head_dim: int | None = None,
    use_causal_mask: bool = True,
    update_kv_cache: bool = True,
    mask_value: float | None = None,
    d_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
    use_batched_decode: bool | None = None,
    use_batched_mixed: bool | None = None,
    bf16_qk_softmax: bool = True,
    disable_bounds_checks: bool = True,
    disable_semaphore_checks: bool = True,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run Ragged Paged Attention v3 over per-die ``(queries, keys, values, kv_cache)``.

    Uses the Pallas Mosaic kernel on TPU (and on CPU when ``interpret=True``),
    and a jit-traceable pure-JAX fallback on CPU otherwise. On TPU7x with
    ``bfloat16`` queries, ``bf16_qk_softmax=True`` (default) uses ``bfloat16``
    QK/softmax probabilities and single-pass PV in both batched decode
    (``RPAd``) and batched mixed/prefill (``RPAm``): batched ``RPAm`` also uses
    ``bfloat16`` ``(m, l, acc)`` scratch, whereas batched ``RPAd`` keeps
    ``float32`` cross-block ``(m, l, acc)`` scratch. Ignored on non-``bfloat16``
    queries, stock ``RPAd``/``RPAm``, and CPU fallback. Outputs match
    ``queries.dtype``.
    """
    if not prepared:
        if values is None:
            raise ValueError("values is required when prepared=False.")
        if keys.dtype != kv_cache.dtype:
            keys = quantize_kv(keys, kv_cache.dtype, k_scale)
        if values.dtype != kv_cache.dtype:
            values = quantize_kv(values, kv_cache.dtype, v_scale)

    if mask_value is None:
        mask_value = _DEFAULT_MASK_VALUE

    tpu_version = get_tpu_version()
    use_pallas = tpu_version >= 4 or interpret

    if use_pallas and vmem_limit_bytes is None:
        vmem_limit_bytes = _effective_vmem_limit(tpu_version, None, None)

    static_validate_inputs(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        prepared=prepared,
        actual_num_q_heads=actual_num_q_heads,
        actual_head_dim=actual_head_dim,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        d_block_sizes=d_block_sizes,
        m_block_sizes=m_block_sizes,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    if not use_pallas:
        if not use_causal_mask or not update_kv_cache:
            raise NotImplementedError(
                "Non-causal or KV-share RPA on CPU requires interpret=True."
            )
        if prepared:
            cpu_q, cpu_k, cpu_v = unpack_prepared_inputs(
                queries,
                keys,
                actual_num_q_heads=actual_num_q_heads,
                actual_num_kv_heads=queries.shape[0],
                actual_head_dim=actual_head_dim,
            )
        else:
            assert values is not None
            cpu_q, cpu_k, cpu_v = queries, keys, values
        cpu_out, cpu_cache = _cpu_ragged_paged_attention(
            cpu_q,
            cpu_k,
            cpu_v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        if return_packed:
            return pack_outputs(cpu_out, cpu_k.shape[1]), cpu_cache
        return cpu_out, cpu_cache

    if prepared:
        actual_num_kv_heads = queries.shape[0]
        eff_q_heads = (
            actual_num_kv_heads * queries.shape[2] * queries.shape[3]
            if actual_num_q_heads is None
            else actual_num_q_heads
        )
        eff_head_dim = queries.shape[4] if actual_head_dim is None else actual_head_dim
        actual_num_q_heads_per_kv_head = eff_q_heads // actual_num_kv_heads
        q, kv = queries, keys
    else:
        assert values is not None
        eff_q_heads = queries.shape[1]
        eff_head_dim = queries.shape[2]
        actual_num_kv_heads = keys.shape[1]
        actual_num_q_heads_per_kv_head = eff_q_heads // actual_num_kv_heads
        q, kv = prepare_inputs(queries, keys, values)

    (
        _,
        max_num_tokens,
        num_q_heads_per_kv_head_per_q_packing,
        q_packing,
        head_dim,
    ) = q.shape
    page_size = kv_cache.shape[1]
    num_kv_heads_x2_per_kv_packing = kv_cache.shape[2]
    max_num_seqs = kv_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_q_packing * q_packing

    init_sem_ids = jnp.zeros((3,), jnp.int32)
    init_bo_ids = jnp.full((4,), -1, jnp.int32)
    init_bkv_update_ids = jnp.full((6,), -1, jnp.int32)
    interpret_params = pltpu.InterpretParams() if interpret else False

    def run_rpa_case(
        cur_q: jax.Array,
        cur_cache: jax.Array,
        *,
        bq_sz: int,
        bkv_sz: int,
        bq_csz: int,
        bkv_csz: int,
        static_q_len: int | None,
        case: RpaCase,
    ) -> tuple[jax.Array, jax.Array]:
        bkv_stride = num_kv_heads_x2_per_kv_packing
        if has_bank_conflicts(bkv_stride):
            bkv_stride += 1

        bkv_double_buf = pltpu.VMEM(
            (2, bkv_sz, bkv_stride, *cur_cache.shape[3:]),
            cur_cache.dtype,
        )
        bq_double_buf = pltpu.VMEM(
            (2, actual_num_kv_heads, bq_sz, *cur_q.shape[2:]),
            cur_q.dtype,
        )
        l_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128),
            jnp.float32,
        )
        acc_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, head_dim),
            jnp.float32,
        )
        scalar_prefetches = (
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            init_sem_ids,
            init_bo_ids,
            init_bkv_update_ids,
        )
        scope_name = (
            f"RPA{case.symbol}-p_{page_size}-bq_{bq_sz}_{bq_csz}-bkv_{bkv_sz}_{bkv_csz}"
        )
        if sliding_window is not None:
            scope_name += f"-sw_{sliding_window}"

        pin_hbm = tpu_version >= 7 and not interpret
        scratch_est = get_vmem_estimate_bytes(
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            eff_head_dim,
            bq_sz,
            bkv_sz,
            cur_q.dtype,
            cur_cache.dtype,
        )
        case_vmem_limit = (
            min(
                vmem_limit_bytes,
                max(16 * 1024 * 1024, 2 * scratch_est + 4 * 1024 * 1024),
            )
            if vmem_limit_bytes is not None
            else None
        )
        kernel = pl.pallas_call(
            functools.partial(
                _ragged_paged_attention_kernel,
                use_causal_mask=use_causal_mask,
                update_kv_cache=update_kv_cache,
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                soft_cap=soft_cap,
                mask_value=mask_value,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                static_q_len=static_q_len,
                bq_sz=bq_sz,
                bkv_sz=bkv_sz,
                bq_csz=bq_csz,
                bkv_csz=bkv_csz,
                case=case,
                tpu_version=tpu_version,
                interpret_mode=interpret,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_prefetches),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
                grid=(1,),
                scratch_shapes=[
                    bkv_double_buf,
                    bq_double_buf,
                    bq_double_buf,
                    pltpu.SemaphoreType.DMA((4, 2)),
                    l_scratch,
                    l_scratch,
                    acc_scratch,
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=case_vmem_limit,
                disable_bounds_checks=disable_bounds_checks,
                disable_semaphore_checks=disable_semaphore_checks,
            ),
            out_shape=(
                [
                    pltpu.HBM(shape=cur_q.shape, dtype=cur_q.dtype),
                    pltpu.HBM(shape=cur_cache.shape, dtype=cur_cache.dtype),
                ]
                if pin_hbm
                else [
                    jax.ShapeDtypeStruct(shape=cur_q.shape, dtype=cur_q.dtype),
                    jax.ShapeDtypeStruct(shape=cur_cache.shape, dtype=cur_cache.dtype),
                ]
            ),
            input_output_aliases={7: 0, 9: 1},
            interpret=interpret_params,
            name=scope_name,
        )

        if pin_hbm:
            return kernel(
                *scalar_prefetches,
                pltpu.with_memory_space_constraint(cur_q, pltpu.HBM),
                pltpu.with_memory_space_constraint(kv, pltpu.HBM),
                pltpu.with_memory_space_constraint(cur_cache, pltpu.HBM),
            )
        return kernel(*scalar_prefetches, cur_q, kv, cur_cache)

    def _blocks_for(
        override: tuple[int, int, int, int] | None, case: RpaCase
    ) -> dict[str, int]:
        if override is not None:
            return RpaBlockSizes(*override).as_dict()
        return get_rpa_block_sizes(
            q.dtype,
            kv_cache.dtype,
            eff_q_heads,
            actual_num_kv_heads,
            eff_head_dim,
            page_size,
            max_num_tokens,
            max_num_seqs,
            pages_per_seq,
            case=case,
            tpu_version=tpu_version,
            sliding_window=sliding_window,
            vmem_limit_bytes=vmem_limit_bytes,
        ).as_dict()

    try_batched_decode = (
        (
            tpu_version >= 7
            and d_block_sizes is None
            and max_num_seqs >= _BATCHED_DECODE_MIN_SEQS
        )
        if use_batched_decode is None
        else use_batched_decode
    )
    batched_cfgs: tuple[BatchedDecodeConfig, ...] = ()
    if try_batched_decode:
        assert vmem_limit_bytes is not None
        smem_bytes = (
            pltpu.get_tpu_info().smem_capacity_bytes
            if tpu_version >= 4
            else _DEFAULT_SMEM_BYTES
        )
        decode_common: dict[str, Any] = dict(
            sm_scale=sm_scale,
            mask_value=mask_value,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            update_kv_cache=update_kv_cache,
            bf16_qk_softmax=bf16_qk_softmax,
            smem_capacity_bytes=smem_bytes,
            disable_bounds_checks=disable_bounds_checks,
            disable_semaphore_checks=disable_semaphore_checks,
            interpret_mode=interpret,
        )
        if d_block_sizes is not None:
            if d_block_sizes[0] != 1 or d_block_sizes[2] != 1:
                raise ValueError(
                    f"batched decode requires bq_sz == bq_csz == 1, got {d_block_sizes=}"
                )
            batched_cfgs = (
                BatchedDecodeConfig(
                    batch_size=_BATCHED_DECODE_DEFAULT_BATCH_SIZE,
                    bkv_sz=d_block_sizes[1],
                    page_size=page_size,
                    pages_per_seq=pages_per_seq,
                    max_num_seqs=max_num_seqs,
                    num_q_heads=eff_q_heads,
                    num_kv_heads=actual_num_kv_heads,
                    head_dim=eff_head_dim,
                    q_dtype_name=jnp.dtype(q.dtype).name,
                    kv_dtype_name=jnp.dtype(kv_cache.dtype).name,
                    vmem_limit_bytes=vmem_limit_bytes,
                    **decode_common,
                ),
            )
        else:
            batched_cfgs = _select_batched_decode_configs(
                q.dtype,
                kv_cache.dtype,
                eff_q_heads,
                actual_num_kv_heads,
                eff_head_dim,
                page_size,
                pages_per_seq,
                max_num_seqs,
                allow_below_min_seqs=bool(use_batched_decode),
                tpu_version=tpu_version,
                vmem_limit_bytes=vmem_limit_bytes,
                **decode_common,
            )
            if not batched_cfgs and use_batched_decode is True:
                raise ValueError(
                    "no batched decode config fits VMEM and alignment constraints"
                )

    if len(batched_cfgs) == 1:
        single_cfg = batched_cfgs[0]
        # Emit schedule generation outside lax.cond so XLA CSE shares one
        # schedule call across all layers of the forward step.
        decode_schedule = generate_batched_decode_schedule(
            kv_lens,
            cu_q_lens,
            distribution,
            cfgs=single_cfg,
        )
        q, kv_cache = jax.lax.cond(
            distribution[0] > 0,
            lambda args: run_batched_decode_rpa(
                kv_lens,
                page_indices,
                decode_schedule,
                args[0],
                kv,
                args[1],
                cfgs=single_cfg,
                tpu_version=tpu_version,
            ),
            lambda args: args,
            (q, kv_cache),
        )
    elif len(batched_cfgs) == 2:
        cfg_long, cfg_short = batched_cfgs
        branch_idx = _batched_decode_branch_idx(
            kv_lens,
            distribution,
            cfg_long=cfg_long,
            cfg_short=cfg_short,
            sliding_window=sliding_window,
        )
        sched_long, sched_short = generate_switched_batched_decode_schedule(
            branch_idx,
            kv_lens,
            cu_q_lens,
            distribution,
            cfg_long=cfg_long,
            cfg_short=cfg_short,
        )
        q, kv_cache = jax.lax.switch(
            branch_idx,
            (
                lambda args: args,
                *(
                    lambda args, _s=sched, _c=cfg: run_batched_decode_rpa(
                        kv_lens,
                        page_indices,
                        _s,
                        args[0],
                        kv,
                        args[1],
                        cfgs=_c,
                        tpu_version=tpu_version,
                    )
                    for sched, cfg in ((sched_long, cfg_long), (sched_short, cfg_short))
                ),
            ),
            (q, kv_cache),
        )
    else:
        d_blocks = _blocks_for(d_block_sizes, RpaCase.DECODE)
        q, kv_cache = jax.lax.cond(
            distribution[0] > 0,
            lambda args: run_rpa_case(
                args[0],
                args[1],
                **d_blocks,
                static_q_len=1,
                case=RpaCase.DECODE,
            ),
            lambda args: args,
            (q, kv_cache),
        )
    dispatch_batched_mixed = (
        (
            tpu_version >= 7
            and m_block_sizes is None
            and max_num_tokens >= _BATCHED_MIXED_MIN_TOKENS
        )
        if use_batched_mixed is None
        else use_batched_mixed
    )

    if dispatch_batched_mixed:
        assert vmem_limit_bytes is not None
        if m_block_sizes is not None:
            if m_block_sizes[3] != m_block_sizes[1]:
                raise ValueError(
                    f"batched mixed requires bkv_csz == bkv_sz, got {m_block_sizes=}"
                )
            if (
                m_block_sizes[2] != m_block_sizes[0]
                and (m_block_sizes[2] * num_q_heads_per_kv_head) % 8 != 0
                and not interpret
            ):
                raise ValueError(
                    f"batched mixed requires (bq_csz * aligned_q_per_kv) % 8 == 0 when bq_csz < bq_sz, got {m_block_sizes=}"
                )
            mixed_bq_sz, mixed_bkv_sz, mixed_bq_csz, _ = m_block_sizes
            mixed_bsz = _BATCHED_MIXED_DEFAULT_BATCH_SIZE
        else:
            mixed_bq_sz, mixed_bkv_sz, mixed_bq_csz, mixed_bsz = (
                _get_batched_mixed_block_sizes(
                    q.dtype,
                    kv_cache.dtype,
                    eff_q_heads,
                    actual_num_kv_heads,
                    eff_head_dim,
                    page_size,
                    max_num_tokens,
                    pages_per_seq,
                    tpu_version=tpu_version,
                    sliding_window=sliding_window,
                    vmem_limit_bytes=vmem_limit_bytes,
                )
            )
        mixed_smem_bytes = (
            pltpu.get_tpu_info().smem_capacity_bytes
            if tpu_version >= 4
            else _DEFAULT_SMEM_BYTES
        )
        mixed_cfgs = BatchedMixedConfig(
            batch_size=mixed_bsz,
            bq_sz=mixed_bq_sz,
            bq_csz=mixed_bq_csz,
            bkv_sz=mixed_bkv_sz,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            max_num_seqs=max_num_seqs,
            max_num_tokens=max_num_tokens,
            num_q_heads=eff_q_heads,
            num_kv_heads=actual_num_kv_heads,
            head_dim=eff_head_dim,
            q_dtype_name=jnp.dtype(q.dtype).name,
            kv_dtype_name=jnp.dtype(kv_cache.dtype).name,
            sm_scale=sm_scale,
            mask_value=mask_value,
            use_causal_mask=use_causal_mask,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            update_kv_cache=update_kv_cache,
            bf16_qk_softmax=bf16_qk_softmax,
            vmem_limit_bytes=vmem_limit_bytes,
            smem_capacity_bytes=mixed_smem_bytes,
            disable_bounds_checks=disable_bounds_checks,
            disable_semaphore_checks=disable_semaphore_checks,
            interpret_mode=interpret,
        )
        # Emit schedule generation outside lax.cond so XLA CSE shares one
        # schedule call across all layers of the forward step.
        mixed_schedule = generate_batched_mixed_schedule(
            kv_lens,
            cu_q_lens,
            distribution,
            cfgs=mixed_cfgs,
        )
        q, kv_cache = jax.lax.cond(
            distribution[2] > distribution[1],
            lambda args: run_batched_mixed_rpa(
                kv_lens,
                cu_q_lens,
                page_indices,
                mixed_schedule,
                args[0],
                kv,
                args[1],
                cfgs=mixed_cfgs,
                tpu_version=tpu_version,
            ),
            lambda args: args,
            (q, kv_cache),
        )
    else:
        m_blocks = _blocks_for(m_block_sizes, RpaCase.MIXED)
        q, kv_cache = jax.lax.cond(
            distribution[2] > distribution[1],
            lambda args: run_rpa_case(
                args[0],
                args[1],
                **m_blocks,
                static_q_len=None,
                case=RpaCase.MIXED,
            ),
            lambda args: args,
            (q, kv_cache),
        )
    if return_packed:
        return q, kv_cache
    return (
        prepare_outputs(q, actual_num_q_heads_per_kv_head, eff_head_dim),
        kv_cache,
    )


__all__ = [
    "RpaBlockSizes",
    "RpaCase",
    "get_default_block_sizes",
    "get_kv_cache_shape",
    "get_rpa_block_sizes",
    "get_vmem_estimate_bytes",
    "merge_kv",
    "pack_outputs",
    "prepare_inputs",
    "prepare_outputs",
    "quantize_kv",
    "ragged_paged_attention",
    "static_validate_inputs",
    "unpack_prepared_inputs",
]
