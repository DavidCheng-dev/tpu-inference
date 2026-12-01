# Copyright 2025 Google LLC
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
"""Utility functions for ragged paged attention."""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax._src import dtypes
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def cdiv(a, b):
    assert b != 0
    return (a + b - 1) // b


def align_to(x, a):
    return cdiv(x, a) * a


def get_dtype_bitwidth(dtype):
    return dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype):
    bits = get_dtype_bitwidth(dtype)
    return 32 // bits


def next_power_of_2(x: int):
    """Finds the smallest power of 2 >= x using bit manipulation.

  Args:
    x: The input number (should be an integer).

  Returns:
    The smallest integer power of 2 that is >= x.
  """
    assert x > 0
    if x == 1:
        return 1
    return 1 << (x - 1).bit_length()


def get_tpu_version() -> int:
    """Returns the numeric version of the TPU, or -1 if not on TPU."""
    kind = jax.devices()[0].device_kind
    if 'TPU' not in kind:
        return -1
    if kind.endswith(' lite'):
        kind = kind[:-len(' lite')]
    if kind.endswith('p') or kind.endswith('e') or kind.endswith('i'):
        kind = kind[:-1]
    if kind.startswith('TPU7'):
        return 7
    if kind.startswith('TPU8'):
        return 8
    assert kind[:-1] == 'TPU v', kind
    return int(kind[-1])


def _write_new_kv_kernel(
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    distribution_ref,
    kv_hbm_ref,
    _cache_in_ref,
    cache_hbm_ref,
    sem,
    *,
    page_size: int,
    pages_per_seq: int,
):
    """Pallas kernel that DMAs contiguous per-page KV runs into cache."""
    num_seqs = distribution_ref[2]
    page_size_i32 = jnp.int32(page_size)
    pages_per_seq_i32 = jnp.int32(pages_per_seq)
    zero_i32 = jnp.int32(0)

    def seq_loop_body(seq_idx, total_copied):
        q_start = cu_q_lens_ref[seq_idx]
        q_end = cu_q_lens_ref[seq_idx + 1]
        q_len = q_end - q_start
        kv_len = kv_lens_ref[seq_idx]
        kv_start = kv_len - q_len

        p_start = lax.div(kv_start, page_size_i32)
        p_end = lax.div(kv_len + page_size_i32 - jnp.int32(1), page_size_i32)
        num_seq_pages = lax.select(q_len > zero_i32, p_end - p_start, zero_i32)
        init_page_offset = lax.rem(kv_start, page_size_i32)
        page_indices_offset = seq_idx * pages_per_seq_i32 + p_start

        def page_loop_body(_p_idx, state):
            src_pos, remaining, page_offset, logical_page = state
            run_len = jnp.minimum(page_size_i32 - page_offset, remaining)
            page_id = page_indices_ref[logical_page]
            dst_pos = page_id * page_size_i32 + page_offset
            pltpu.make_async_copy(
                kv_hbm_ref.at[pl.ds(src_pos, run_len)],
                cache_hbm_ref.at[pl.ds(dst_pos, run_len)],
                sem,
            ).start()
            return (
                src_pos + run_len,
                remaining - run_len,
                zero_i32,
                logical_page + jnp.int32(1),
            )

        lax.fori_loop(
            0,
            num_seq_pages,
            page_loop_body,
            (q_start, q_len, init_page_offset, page_indices_offset),
            unroll=False,
        )
        return total_copied + q_len

    total_copied = lax.fori_loop(
        0,
        num_seqs,
        seq_loop_body,
        zero_i32,
        unroll=False,
    )

    @pl.when(total_copied > zero_i32)
    def _wait():
        wait_ref = cache_hbm_ref.at[pl.ds(0, total_copied)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


def write_new_kv_to_cache(
    kv: jax.Array,  # [max_num_tokens, *kv_trailing]
    kv_cache: jax.Array,  # [total_num_pages, page_size, *kv_trailing]
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    disable_bounds_checks: bool = True,
    disable_semaphore_checks: bool = False,
    debug_mode: bool = False,
) -> jax.Array:
    """DMA all new K/V tokens into paged cache slots before attention runs.

    Coalesces contiguous token runs within each KV page into a single DMA per
    page. Running this barriered pre-write before attention avoids the race
    where another sequence in the same step reads a same-step prefix cache hit
    before the writer sequence flushes those pages to HBM.
    """
    if debug_mode:
        return kv_cache

    assert kv.shape[1:] == kv_cache.shape[2:]
    assert kv.dtype == kv_cache.dtype

    num_pages, page_size = kv_cache.shape[:2]
    max_num_seqs = kv_lens.shape[0]
    assert page_indices.shape[0] % max_num_seqs == 0
    pages_per_seq = page_indices.shape[0] // max_num_seqs

    flat_cache = kv_cache.reshape(num_pages * page_size, *kv_cache.shape[2:])
    tpu_version = get_tpu_version()
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    out_shape = (
        pltpu.HBM(shape=flat_cache.shape, dtype=flat_cache.dtype)
        if tpu_version >= 7 else jax.ShapeDtypeStruct(
            shape=flat_cache.shape, dtype=flat_cache.dtype))
    kernel = pl.pallas_call(
        functools.partial(
            _write_new_kv_kernel,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[hbm_spec, hbm_spec],
            out_specs=hbm_spec,
            grid=(1, ),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=out_shape,
        input_output_aliases={5: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", ),
            disable_bounds_checks=disable_bounds_checks,
            disable_semaphore_checks=disable_semaphore_checks,
        ),
        name="rpa_v3_write_new_kv",
    )

    scalar_prefetches = (kv_lens, page_indices, cu_q_lens, distribution)
    if tpu_version >= 7:
        flat_cache = kernel(
            *scalar_prefetches,
            pltpu.with_memory_space_constraint(kv, pltpu.HBM),
            pltpu.with_memory_space_constraint(flat_cache, pltpu.HBM),
        )
    else:
        flat_cache = kernel(*scalar_prefetches, kv, flat_cache)
    return flat_cache.reshape(kv_cache.shape)
