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

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax._src import dtypes
from jax._src import test_util as jtu

from tpu_inference.kernels.ragged_paged_attention.v3.kernel_hd64 import (
    merge_kv, ragged_paged_attention_hd64, ref_ragged_paged_attention_hd64)
from tpu_inference.kernels.ragged_paged_attention.v3.util import (
    align_to, cdiv, get_dtype_packing)

jax.config.parse_flags_with_absl()


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class RaggedPagedAttentionHeadDim64KernelTest(jtu.JaxTestCase):

    def _test_ragged_paged_attention_hd64(
        self,
        seq_lens,  # List[(q_len, kv_len)]
        num_heads,  # [num_q_heads, num_kv_heads]
        head_dim,
        page_size,
        q_dtype,
        kv_dtype,
        num_pages,
        *,
        num_kv_pages_per_block=8,
        num_queries_per_block=64,
        vmem_limit_bytes=100 * 1024 * 1024,
        max_num_batched_tokens=512,
        max_num_seq=8,
        sliding_window: int | None = None,
        soft_cap: float | None = None,
        q_scale: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        use_attention_sink: bool = False,
    ):
        assert head_dim == 64
        rng = np.random.default_rng(1234)

        def gen_random(shape, dtype):
            return jnp.array(rng.random(size=shape,
                                        dtype=np.float32)).astype(dtype)

        if not jtu.is_device_tpu_at_least(version=4):
            self.skipTest("Expect TPUv4+")
        cu_q_lens = [0]
        kv_lens = []
        seq_lens = sorted(seq_lens, key=lambda x: x[0])
        num_decoding_seqs = sum(q_len for q_len, _ in seq_lens if q_len == 1)
        for q_len, kv_len in seq_lens:
            assert q_len <= kv_len
            cu_q_lens.append(cu_q_lens[-1] + q_len)
            kv_lens.append(kv_len)

        max_num_batched_tokens = max(align_to(cu_q_lens[-1], 128),
                                     max_num_batched_tokens)
        max_num_seq = max(align_to(len(seq_lens), 8), max_num_seq)
        max_kv_len = max(kv_lens)
        pages_per_seq = cdiv(max_kv_len, page_size)
        num_q_heads, num_kv_heads = num_heads

        q = gen_random((max_num_batched_tokens, num_q_heads, head_dim),
                       q_dtype)
        k = gen_random((max_num_batched_tokens, num_kv_heads, head_dim),
                       kv_dtype)
        v = gen_random((max_num_batched_tokens, num_kv_heads, head_dim),
                       kv_dtype)
        attention_sink = gen_random(
            (num_q_heads), jnp.float32) * 10**2 if use_attention_sink else None

        page_cnt = 0
        page_indices_list = []
        kv_pages_list = []
        kv_packing = get_dtype_packing(kv_dtype)
        padded_head_dim = align_to(head_dim, 128)
        padded_num_kv_heads = align_to(num_kv_heads, kv_packing)
        for kv_len in kv_lens:
            kv = gen_random(
                (
                    kv_len,
                    padded_num_kv_heads // kv_packing,
                    kv_packing,
                    padded_head_dim,
                ),
                kv_dtype,
            )
            kv = jnp.pad(
                kv,
                (
                    (
                        0,
                        cdiv(kv_len, page_size) * page_size - kv_len,
                    ),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ),
                constant_values=jnp.nan,
            ).reshape(
                -1,
                page_size,
                padded_num_kv_heads // kv_packing,
                kv_packing,
                padded_head_dim,
            )
            indices = page_cnt + jnp.arange(kv.shape[0], dtype=jnp.int32)
            indices = jnp.pad(
                indices,
                ((0, pages_per_seq - indices.shape[0]), ),
                constant_values=jnp.nan,
            )
            page_indices_list.append(indices)
            page_cnt += kv.shape[0]
            kv_pages_list.append(kv)

        kv_cache = jnp.concatenate(kv_pages_list, axis=0)
        kv_cache = jnp.pad(
            kv_cache,
            ((0, num_pages - kv_cache.shape[0]), (0, 0), (0, 0), (0, 0),
             (0, 0)),
            constant_values=jnp.nan,
        )
        page_indices = jnp.stack(page_indices_list, axis=0)
        page_indices = jnp.pad(
            page_indices,
            ((0, max_num_seq - page_indices.shape[0]), (0, 0)),
            constant_values=jnp.nan,
        )
        page_indices = page_indices.reshape(-1)

        cu_q_lens = jnp.array(cu_q_lens, dtype=jnp.int32)
        cu_q_lens = jnp.pad(cu_q_lens,
                            (0, max_num_seq + 1 - cu_q_lens.shape[0]))
        kv_lens = jnp.array(kv_lens, dtype=jnp.int32)
        kv_lens = jnp.pad(kv_lens, (0, max_num_seq - kv_lens.shape[0]))
        distribution = jnp.array(
            [num_decoding_seqs, num_decoding_seqs,
             len(seq_lens)],
            dtype=jnp.int32)

        args = (
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            attention_sink,
        )

        kwargs = {
            "sliding_window": sliding_window,
            "soft_cap": soft_cap,
            "q_scale": q_scale,
            "k_scale": k_scale,
            "v_scale": v_scale,
        }

        expected, expected_kv_cache = ref_ragged_paged_attention_hd64(
            *args,
            **kwargs,
        )

        output, updated_kv_cache = ragged_paged_attention_hd64(
            *args,
            **kwargs,
            num_kv_pages_per_block=num_kv_pages_per_block,
            num_queries_per_block=num_queries_per_block,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        output = output[:cu_q_lens[distribution[-1]]]

        dtype_bits = dtypes.itemsize_bits(jnp.dtype(kv_dtype))
        tols = {
            32: 0.15,
            16: 0.2,
            8: 0.2,
            4: 0.2,
        }
        tol = tols[dtype_bits]
        self.assertAllClose(output, expected, atol=tol, rtol=tol)
        mask = ~jnp.isnan(expected_kv_cache)
        self.assertArraysEqual(updated_kv_cache[mask], expected_kv_cache[mask])
        self.assertEqual(output.shape[-1], head_dim)

    @parameterized.product(dtype=[jnp.float32, jnp.bfloat16], )
    def test_ragged_paged_attention_basic(self, dtype):
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    # TODO: support integer (int8, int4) and fp4 kv cache
    @parameterized.product(
        q_dtype=[jnp.bfloat16],
        kv_dtype=[jnp.float8_e5m2, jnp.float8_e4m3fn],
        kv_scales=[(0.5, 0.5), (None, None)],
    )
    def test_ragged_paged_attention_quantized_kv_cache(self, q_dtype, kv_dtype,
                                                       kv_scales):
        if not jtu.is_device_tpu_at_least(version=5):
            self.skipTest("Expect TPUv5+")
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000
        k_scale, v_scale = kv_scales

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            q_dtype,
            kv_dtype,
            num_pages,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    @parameterized.product(
        q_dtype=[jnp.bfloat16],
        kv_dtype=[jnp.float8_e5m2, jnp.float8_e4m3fn],
        q_scale=[0.5],
        kv_scales=[(0.5, 0.5), (None, None)],
    )
    def test_ragged_paged_attention_quantized_attention(
            self, q_dtype, kv_dtype, q_scale, kv_scales):
        if not jtu.is_device_tpu_at_least(version=5):
            self.skipTest("Expect TPUv5+")
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000
        k_scale, v_scale = kv_scales

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            q_dtype,
            kv_dtype,
            num_pages,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    @parameterized.product(dtype=[jnp.float32, jnp.bfloat16], )
    def test_ragged_paged_attention_decode_only(self, dtype):
        seq_lens = [
            (1, 18),
            (1, 129),
            (1, 597),
            (1, 122),
            (1, 64),
            (1, 322),
            (1, 463),
            (1, 181),
            (1, 1107),
            (1, 123),
            (1, 31),
            (1, 18),
            (1, 1229),
            (1, 229),
            (1, 87),
            (1, 1328),
        ]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    @parameterized.product(dtype=[jnp.float32, jnp.bfloat16], )
    def test_ragged_paged_attention_prefill_only(self, dtype):
        seq_lens = [
            (5, 18),
            (15, 129),
            (120, 597),
            (100, 122),
            (21, 64),
            (32, 322),
            (251, 463),
            (40, 181),
            (64, 1107),
            (99, 123),
            (10, 31),
            (5, 18),
            (3, 1229),
            (120, 229),
            (9, 87),
            (2, 1328),
        ]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    @parameterized.product(dtype=[jnp.float32, jnp.bfloat16], )
    def test_ragged_paged_attention_mixed(self, dtype):
        seq_lens = [
            (5, 18),
            (1, 129),
            (120, 597),
            (1, 122),
            (1, 64),
            (32, 322),
            (251, 463),
            (1, 181),
            (1, 1107),
            (99, 123),
            (1, 31),
            (5, 18),
            (3, 1229),
            (117, 229),
            (1, 87),
            (1, 1328),
        ]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
        )

    @parameterized.product(
        num_seqs=[1, 17],
        num_heads=[(32, 8), (12, 2), (5, 1), (3, 3)],
        head_dim=[64],
        dtype=[jnp.float32, jnp.bfloat16],
        # num_kv_pages_per_block=[8, 16],
        # num_queries_per_block=[16, 32],
    )
    def test_ragged_paged_attention_complex(
        self,
        num_seqs,
        num_heads,
        head_dim,
        dtype,
        # num_kv_pages_per_block,
        # num_queries_per_block,
    ):
        rng = np.random.default_rng(1234)
        q_lens = rng.integers(1, 100, num_seqs)
        kv_lens = q_lens + rng.integers(0, 50, num_seqs)
        seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            # num_kv_pages_per_block=num_kv_pages_per_block,
            # num_queries_per_block=num_queries_per_block,
        )

    @parameterized.product(sliding_window=[None, 5, 128], )
    def test_ragged_paged_attention_sliding_window(
        self,
        sliding_window: int | None,
    ):
        num_seqs = 5
        num_heads = (4, 4)
        dtype = jnp.float32
        rng = np.random.default_rng(1234)
        q_lens = rng.integers(1, 100, num_seqs)
        kv_lens = q_lens + rng.integers(0, 50, num_seqs)
        seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
        head_dim = 64
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            sliding_window=sliding_window,
        )

    @parameterized.product(
        sliding_window=[5, 128],
        num_heads=[(4, 4), (8, 4), (64, 8)],
    )
    def test_ragged_paged_attention_sliding_window_with_attention_sink_hd64(
        self,
        sliding_window: int | None,
        num_heads: tuple[int, int],
    ):
        num_seqs = 5
        dtype = jnp.float32
        rng = np.random.default_rng(1234)
        q_lens = rng.integers(1, 100, num_seqs)
        kv_lens = q_lens + rng.integers(0, 50, num_seqs)
        seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
        head_dim = 64
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            sliding_window=sliding_window,
            use_attention_sink=True,
        )

    @parameterized.product(soft_cap=[None, 50.0], )
    def test_ragged_paged_attention_logit_soft_capping(
        self,
        soft_cap: float | None,
    ):
        num_heads = (16, 2)
        num_seqs = 2
        dtype = jnp.float32
        rng = np.random.default_rng(1234)
        q_lens = rng.integers(1, 100, num_seqs)
        kv_lens = q_lens + rng.integers(0, 50, num_seqs)
        seq_lens = list(zip(q_lens.tolist(), kv_lens.tolist()))
        head_dim = 64
        page_size = 16
        num_pages = 1000

        self._test_ragged_paged_attention_hd64(
            seq_lens,
            num_heads,
            head_dim,
            page_size,
            dtype,
            dtype,
            num_pages,
            soft_cap=soft_cap,
        )

    def test_ragged_paged_attention_sliding_window_should_be_positive(self):
        dtype = jnp.float32
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000

        with self.assertRaisesRegex(ValueError, "must be positive"):
            self._test_ragged_paged_attention_hd64(
                seq_lens,
                num_heads,
                head_dim,
                page_size,
                dtype,
                dtype,
                num_pages,
                sliding_window=0,
            )

        with self.assertRaisesRegex(ValueError, "must be positive"):
            self._test_ragged_paged_attention_hd64(
                seq_lens,
                num_heads,
                head_dim,
                page_size,
                dtype,
                dtype,
                num_pages,
                sliding_window=-1,
            )

    def test_ragged_paged_attention_soft_cap_cannot_be_zero(self):
        dtype = jnp.float32
        seq_lens = [(192, 328), (128, 180), (64, 255)]
        num_heads = (32, 8)
        head_dim = 64
        page_size = 16
        num_pages = 1000

        with self.assertRaisesRegex(ValueError, "must not be 0.0"):
            self._test_ragged_paged_attention_hd64(
                seq_lens,
                num_heads,
                head_dim,
                page_size,
                dtype,
                dtype,
                num_pages,
                soft_cap=0.0,
            )

    def _run_same_step_prefix_cache_race_case_hd64(
        self,
        *,
        order: str,
        kv_dtype,
        b_is_decode: bool,
        k_scale: float | None = None,
        v_scale: float | None = None,
    ):
        page_size = 16
        num_q_heads = 8
        num_kv_heads = 2
        head_dim = 64
        prefix_pages = 4
        prefix_len = prefix_pages * page_size
        b_q_len = 1 if b_is_decode else 16
        b_kv_len = prefix_len + b_q_len
        a_q_len = prefix_len
        a_kv_len = prefix_len

        max_num_seqs = 8
        pages_per_seq = 6
        num_pages = 16
        max_num_tokens = 256

        k_poison = jnp.full((num_pages * page_size, num_kv_heads, head_dim),
                            2.0,
                            dtype=kv_dtype)
        v_poison = jnp.full((num_pages * page_size, num_kv_heads, head_dim),
                            -16.0,
                            dtype=kv_dtype)
        merged_poison = merge_kv(k_poison, v_poison)
        kv_cache = merged_poison.reshape(num_pages, page_size,
                                         *merged_poison.shape[1:])

        q_dtype = jnp.bfloat16
        q = jnp.zeros((max_num_tokens, num_q_heads, head_dim), dtype=q_dtype)
        k = jnp.zeros((max_num_tokens, num_kv_heads, head_dim), dtype=kv_dtype)
        v = jnp.zeros((max_num_tokens, num_kv_heads, head_dim), dtype=kv_dtype)

        q_a = jnp.full((a_q_len, num_q_heads, head_dim), 1.0, dtype=q_dtype)
        k_a = jnp.full((a_q_len, num_kv_heads, head_dim), 1.0, dtype=kv_dtype)
        v_a = jnp.full((a_q_len, num_kv_heads, head_dim), 3.0, dtype=kv_dtype)

        q_b = jnp.full((b_q_len, num_q_heads, head_dim), 0.25, dtype=q_dtype)
        k_b = jnp.full((b_q_len, num_kv_heads, head_dim), -1.0, dtype=kv_dtype)
        v_b = jnp.full((b_q_len, num_kv_heads, head_dim), -1.0, dtype=kv_dtype)

        page_table = np.full((max_num_seqs, pages_per_seq),
                             -999,
                             dtype=np.int32)
        kv_lens_np = np.full((max_num_seqs, ), -999, dtype=np.int32)
        cu_q_np = np.full((max_num_seqs + 1, ), -999, dtype=np.int32)
        cu_q_np[0] = 0

        a_pages = np.array([0, 1, 2, 3], dtype=np.int32)
        b_pages = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)

        if order == "b_before_a":
            q = q.at[0:b_q_len].set(q_b).at[b_q_len:b_q_len + a_q_len].set(q_a)
            k = k.at[0:b_q_len].set(k_b).at[b_q_len:b_q_len + a_q_len].set(k_a)
            v = v.at[0:b_q_len].set(v_b).at[b_q_len:b_q_len + a_q_len].set(v_a)
            kv_lens_np[0], kv_lens_np[1] = b_kv_len, a_kv_len
            cu_q_np[1], cu_q_np[2] = b_q_len, b_q_len + a_q_len
            page_table[0, :len(b_pages)] = b_pages
            page_table[1, :len(a_pages)] = a_pages
            decode_end = 1 if b_is_decode else 0
            distribution = jnp.array([decode_end, decode_end, 2],
                                     dtype=jnp.int32)
        elif order == "a_before_b":
            assert not b_is_decode
            q = q.at[0:a_q_len].set(q_a).at[a_q_len:a_q_len + b_q_len].set(q_b)
            k = k.at[0:a_q_len].set(k_a).at[a_q_len:a_q_len + b_q_len].set(k_b)
            v = v.at[0:a_q_len].set(v_a).at[a_q_len:a_q_len + b_q_len].set(v_b)
            kv_lens_np[0], kv_lens_np[1] = a_kv_len, b_kv_len
            cu_q_np[1], cu_q_np[2] = a_q_len, a_q_len + b_q_len
            page_table[0, :len(a_pages)] = a_pages
            page_table[1, :len(b_pages)] = b_pages
            distribution = jnp.array([0, 0, 2], dtype=jnp.int32)
        else:
            raise ValueError(order)

        kv_lens = jnp.array(kv_lens_np)
        cu_q_lens = jnp.array(cu_q_np)
        page_indices = jnp.array(page_table.reshape(-1))
        total_tokens = a_q_len + b_q_len
        kwargs = {
            "sm_scale": head_dim**-0.5,
            "k_scale": k_scale,
            "v_scale": v_scale,
        }

        expected, expected_kv_cache = ref_ragged_paged_attention_hd64(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            **kwargs,
        )
        output, updated_kv_cache = ragged_paged_attention_hd64(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            **kwargs,
        )
        self.assertAllClose(output[:total_tokens],
                            expected,
                            atol=0.2,
                            rtol=0.2)
        self.assertArraysEqual(updated_kv_cache, expected_kv_cache)

    @parameterized.product(
        order_and_decode=[
            ("b_before_a", True),
            ("b_before_a", False),
            ("a_before_b", False),
        ],
        kv_cfg=[
            (jnp.bfloat16, None, None),
            (jnp.float8_e4m3fn, 0.5, 0.5),
            (jnp.float8_e5m2, 0.5, 0.5),
        ],
    )
    def test_same_step_prefix_cache_hit_no_race_hd64(
        self,
        order_and_decode,
        kv_cfg,
    ):
        kv_dtype, k_scale, v_scale = kv_cfg
        min_tpu = 5 if kv_dtype != jnp.bfloat16 else 4
        if not jtu.is_device_tpu_at_least(version=min_tpu):
            self.skipTest(f"Expect TPUv{min_tpu}+")
        order, b_is_decode = order_and_decode
        self._run_same_step_prefix_cache_race_case_hd64(
            order=order,
            kv_dtype=kv_dtype,
            b_is_decode=b_is_decode,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def test_coalesced_kv_prewrite_page_boundaries_and_padded_seqs_hd64(self):
        if not jtu.is_device_tpu_at_least(version=4):
            self.skipTest("Expect TPUv4+")
        rng = np.random.default_rng(77)
        dtype = jnp.bfloat16
        page_size = 16
        num_q_heads, num_kv_heads, head_dim = 8, 2, 64
        seq_lens = [(1, 17), (1, 25), (8, 8), (25, 35), (37, 40)]
        max_num_seqs = 8
        pages_per_seq = 4
        num_pages = 24
        total_q = sum(q_len for q_len, _ in seq_lens)
        max_num_tokens = 128

        q = jnp.array(
            rng.random((max_num_tokens, num_q_heads, head_dim),
                       dtype=np.float32)).astype(dtype)
        k = jnp.array(
            rng.random((max_num_tokens, num_kv_heads, head_dim),
                       dtype=np.float32)).astype(dtype)
        v = jnp.array(
            rng.random((max_num_tokens, num_kv_heads, head_dim),
                       dtype=np.float32)).astype(dtype)

        kv_packing = get_dtype_packing(dtype)
        padded_kv_heads = align_to(num_kv_heads, kv_packing)
        kv_cache = jnp.array(
            rng.random((num_pages, page_size, padded_kv_heads // kv_packing,
                        kv_packing, head_dim * 2),
                       dtype=np.float32)).astype(dtype)

        cu_q_np = np.full((max_num_seqs + 1, ), -999, dtype=np.int32)
        cu_q_np[0] = 0
        kv_lens_np = np.full((max_num_seqs, ), -999, dtype=np.int32)
        page_table = np.full((max_num_seqs, pages_per_seq),
                             -999,
                             dtype=np.int32)
        next_page = 0
        for s_idx, (q_len, kv_len) in enumerate(seq_lens):
            cu_q_np[s_idx + 1] = cu_q_np[s_idx] + q_len
            kv_lens_np[s_idx] = kv_len
            p_cnt = cdiv(kv_len, page_size)
            page_table[s_idx, :p_cnt] = np.arange(next_page,
                                                  next_page + p_cnt,
                                                  dtype=np.int32)
            next_page += p_cnt

        kv_lens = jnp.array(kv_lens_np)
        cu_q_lens = jnp.array(cu_q_np)
        page_indices = jnp.array(page_table.reshape(-1))
        distribution = jnp.array([2, 3, len(seq_lens)], dtype=jnp.int32)

        expected, expected_kv_cache = ref_ragged_paged_attention_hd64(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=head_dim**-0.5,
        )
        output, updated_kv_cache = ragged_paged_attention_hd64(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=head_dim**-0.5,
            chunk_prefill_size=8,
        )
        self.assertAllClose(output[:total_q], expected, atol=0.2, rtol=0.2)
        self.assertArraysEqual(updated_kv_cache, expected_kv_cache)

    def test_empty_batch_zero_tokens_leaves_cache_unchanged_hd64(self):
        if not jtu.is_device_tpu_at_least(version=4):
            self.skipTest("Expect TPUv4+")
        dtype = jnp.bfloat16
        page_size = 16
        num_pages = 4
        max_num_seqs = 8
        pages_per_seq = 2
        num_q_heads, num_kv_heads, head_dim = 8, 2, 64
        kv_packing = get_dtype_packing(dtype)
        padded_kv_heads = align_to(num_kv_heads, kv_packing)

        q = jnp.zeros((128, num_q_heads, head_dim), dtype=dtype)
        k = jnp.ones((128, num_kv_heads, head_dim), dtype=dtype)
        v = jnp.ones((128, num_kv_heads, head_dim), dtype=dtype)
        kv_cache = jnp.full(
            (num_pages, page_size, padded_kv_heads // kv_packing, kv_packing,
             head_dim * 2),
            3.5,
            dtype=dtype,
        )
        cache_before = np.asarray(kv_cache).copy()
        kv_lens = jnp.full((max_num_seqs, ), -1, dtype=jnp.int32)
        page_indices = jnp.full((max_num_seqs * pages_per_seq, ),
                                -1,
                                dtype=jnp.int32)
        cu_q_lens = jnp.zeros((max_num_seqs + 1, ), dtype=jnp.int32)
        distribution = jnp.zeros((3, ), dtype=jnp.int32)

        output, updated_kv_cache = ragged_paged_attention_hd64(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
        )
        self.assertEqual(output.shape, q.shape)
        np.testing.assert_array_equal(np.asarray(updated_kv_cache),
                                      cache_before)

    def test_kv_share_update_kv_cache_false_hd64(self):
        if not jtu.is_device_tpu_at_least(version=4):
            self.skipTest("Expect TPUv4+")
        rng_q = np.random.default_rng(123)
        rng_cache = np.random.default_rng(42)
        rng_k1 = np.random.default_rng(11)
        rng_k2 = np.random.default_rng(99)
        dtype = jnp.bfloat16
        page_size, num_pages, max_num_seqs = 16, 4, 8
        num_q_heads, num_kv_heads, head_dim = 8, 2, 64
        q_len, kv_len = 8, 24
        pages_per_seq = cdiv(kv_len, page_size)
        kv_packing = get_dtype_packing(dtype)
        padded_kv_heads = align_to(num_kv_heads, kv_packing)

        q = jnp.array(
            rng_q.random((128, num_q_heads, head_dim),
                         dtype=np.float32)).astype(dtype)
        k1 = jnp.array(
            rng_k1.random((128, num_kv_heads, head_dim),
                          dtype=np.float32)).astype(dtype)
        v1 = jnp.array(
            rng_k1.random((128, num_kv_heads, head_dim),
                          dtype=np.float32)).astype(dtype)
        k2 = jnp.array(
            rng_k2.random((128, num_kv_heads, head_dim),
                          dtype=np.float32)).astype(dtype)
        v2 = jnp.array(
            rng_k2.random((128, num_kv_heads, head_dim),
                          dtype=np.float32)).astype(dtype)
        kv_cache_np = rng_cache.random(
            (num_pages, page_size, padded_kv_heads // kv_packing, kv_packing,
             head_dim * 2),
            dtype=np.float32)
        kv_cache1 = jnp.array(kv_cache_np).astype(dtype)
        kv_cache2 = jnp.array(kv_cache_np).astype(dtype)
        cache_before = np.asarray(kv_cache1).copy()
        kv_lens = jnp.zeros((max_num_seqs, ), dtype=jnp.int32).at[0].set(
            kv_len)
        cu_q_lens = jnp.zeros((max_num_seqs + 1, ), dtype=jnp.int32).at[1].set(
            q_len)
        page_indices = jnp.zeros((max_num_seqs * pages_per_seq, ),
                                 dtype=jnp.int32)
        page_indices = page_indices.at[:pages_per_seq].set(
            jnp.arange(pages_per_seq, dtype=jnp.int32))
        distribution = jnp.array([0, 1, 1], dtype=jnp.int32)

        out1, cache1 = ragged_paged_attention_hd64(
            q,
            k1,
            v1,
            kv_cache1,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            update_kv_cache=False,
            sm_scale=head_dim**-0.5,
        )
        out2, cache2 = ragged_paged_attention_hd64(
            q,
            k2,
            v2,
            kv_cache2,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            update_kv_cache=False,
            sm_scale=head_dim**-0.5,
        )
        self.assertArraysEqual(out1[:q_len], out2[:q_len])
        np.testing.assert_array_equal(np.asarray(cache1), cache_before)
        np.testing.assert_array_equal(np.asarray(cache2), cache_before)


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
