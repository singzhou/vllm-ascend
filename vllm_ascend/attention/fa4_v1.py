#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# This file is a part of the vllm-ascend project.
#
"""FA4 AICPU tiling for parallel drafting and causal verification.

Metadata and attention are captured together so replay reads the rejected-token
adjusted KV lengths on device. Physical page strides are encoded in FA4 page
IDs without repacking the shared cache, preserving cache-group isolation.
"""

import importlib
from functools import lru_cache
from types import ModuleType

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendMetadata,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window

_FA4_META_CACHE_ATTR = "_ascend_fa4_meta_cache"
_FA4_PAGE_TABLE_CACHE_ATTR = "_ascend_fa4_page_table_cache"


@lru_cache(maxsize=1)
def _load_fa4() -> ModuleType:
    # Lazy import: the package inspects the NPU and loads its extension. Do not
    # initialize it in the driver merely to select a backend.
    try:
        module = importlib.import_module("flash_attn_npu_4")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "The Ascend FA4 backend requires flash-attention-npu with FA4 AICPU "
            "scheduler metadata support. Install its wheel on the NPU worker."
        ) from exc
    if not all(callable(getattr(module, name, None)) for name in ("get_scheduler_metadata", "flash_attn_varlen_func")):
        raise RuntimeError(
            "flash_attn_npu_4 must provide get_scheduler_metadata and flash_attn_varlen_func (Ascend910)."
        )
    return module


def _build_fa4_seq_tensors(num_tokens: int, seq_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = seq_lens.shape[0]
    if num_reqs <= 0 or num_tokens <= 0 or num_tokens % num_reqs:
        raise RuntimeError(
            f"Parallel-drafting FA4 requires a non-empty uniform query batch: {num_tokens=}, {num_reqs=}"
        )
    # Graph buckets include dummy requests with zero KV lengths. Give them one
    # KV token and a full uniform query; their outputs are discarded downstream.
    # FA4 wants int32 cumulative Q offsets INCLUDING the initial zero, unlike FIA.
    cu_seqlens_q = torch.arange(num_reqs + 1, dtype=torch.int32, device=seq_lens.device) * (num_tokens // num_reqs)
    return cu_seqlens_q, seq_lens.to(torch.int32).clamp_min(1)


def _fa4_cache_views(
    key: torch.Tensor,
    value: torch.Tensor,
    block_table: torch.Tensor,
    *,
    forward_context: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode block strides as virtual FA4 page IDs without moving shared KV.

    FA4 ignores tensor page strides. A physical page holding [K, V, padding]
    can instead be addressed as several dense K-sized pages: block b becomes
    page b * stride_factor. K/V retain their own base pointers, and gap pages
    are never referenced. Writers keep the original block-strided views.
    """
    if key.ndim != 4 or key.shape != value.shape or key.dtype != value.dtype:
        raise RuntimeError("FA4 requires matching four-dimensional NHD K/V caches.")
    if key.is_contiguous() and value.is_contiguous():
        return key, value, block_table.contiguous()
    num_blocks, block_size, num_heads, head_size = key.shape
    page_elements = block_size * num_heads * head_size
    inner_strides = (num_heads * head_size, head_size, 1)
    if (
        num_blocks <= 0
        or page_elements <= 0
        or key.stride()[1:] != inner_strides
        or value.stride()[1:] != inner_strides
        or key.stride(0) != value.stride(0)
        or key.stride(0) < page_elements
        or key.stride(0) % page_elements
    ):
        raise RuntimeError(
            "FA4 requires packed NHD pages with a physical stride that is an integer multiple of one K/V page: "
            f"K shape={tuple(key.shape)} stride={key.stride()}, V stride={value.stride()}."
        )
    stride_factor = key.stride(0) // page_elements
    # Each view ends at the last logical page, staying inside its raw storage.
    shape = ((num_blocks - 1) * stride_factor + 1, block_size, num_heads, head_size)
    strides = (page_elements, *inner_strides)
    if forward_context is None:
        virtual_page_table = (block_table * stride_factor).contiguous()
    else:
        # Layers can share page IDs while keeping separate K/V allocations.
        page_tables = getattr(forward_context, _FA4_PAGE_TABLE_CACHE_ATTR, None)
        if page_tables is None:
            page_tables = {}
            setattr(forward_context, _FA4_PAGE_TABLE_CACHE_ATTR, page_tables)
        table_key = (block_table.data_ptr(), block_table.shape, block_table.stride(), stride_factor)
        if table_key not in page_tables:
            page_tables[table_key] = (block_table * stride_factor).contiguous()
        virtual_page_table = page_tables[table_key]
    return key.as_strided(shape, strides), value.as_strided(shape, strides), virtual_page_table


class AscendFA4MetadataBuilder(AscendAttentionMetadataBuilder):
    """Build FA4 metadata directly from device offsets and KV lengths."""

    role = "draft"

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        _load_fa4()
        logger.info("Ascend FA4 selected for %d %s attention layer(s): %s", len(layer_names), self.role, layer_names)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendMetadata:
        m = common_attn_metadata
        query_start_loc = m.query_start_loc[: m.num_reqs + 1]
        seq_lens = m.seq_lens[: m.num_reqs]
        max_query_len = m.max_query_len or 1
        if self.role == "target" and self.speculative_config and self.speculative_config.enable_adaptive_verification:
            # AV can redistribute the CPU schedule across requests on device.
            max_query_len = max(max_query_len, self.vllm_config.uniform_decode_query_len)
        return self.metadata_cls(
            num_actual_tokens=m.num_actual_tokens,
            block_tables=m.block_table_tensor[: m.num_reqs],
            query_start_loc=query_start_loc,
            query_start_loc_gpu=query_start_loc,
            seq_lens=seq_lens,
            seq_lens_gpu=seq_lens,
            seq_lens_cpu=m._seq_lens_cpu,
            max_query_len=max_query_len,
            slot_mapping=m.slot_mapping[: m.num_actual_tokens],
            causal=m.causal,
            attn_state=m.attn_state,
            model_runner_type=self.model_config.runner_type,
        )


class AscendFA4Impl(AscendAttentionBackendImpl):
    """Run FA4 against the shared paged KV cache without host length reads."""

    def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
        with attention_transfer_window():
            if attn_metadata.num_actual_tokens == 0:
                return output.zero_()
            return self.forward_fused_infer_attention(query, key, value, attn_metadata, output, kv_cache)

    def forward_fused_infer_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        kv_cache=None,
    ):
        causal = attn_metadata.causal
        if self.key_cache is None and kv_cache is not None and len(kv_cache) >= 2:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
        if self.use_bnsd_kv_cache:
            raise RuntimeError("FA4 requires NHD KV cache layout.")

        fa4 = _load_fa4()
        num_tokens = attn_metadata.num_actual_tokens
        seq_lens = attn_metadata.seq_lens
        num_reqs = seq_lens.shape[0]
        window = (-1, -1)
        if self.sliding_window is not None:
            # FA4 counts inclusive offsets from the bottom-right aligned query.
            left = self.sliding_window - 1
            window = (left, 0 if causal else left)
        cu_seqlens_q = attn_metadata.query_start_loc if causal else None
        max_seqlen_q = attn_metadata.max_query_len if causal else num_tokens // max(num_reqs, 1)
        context = None
        if self.key_cache is not None and self.value_cache is not None:
            block_table = attn_metadata.block_tables
            if block_table.shape[0] < num_reqs:
                raise RuntimeError("FA4 block table has fewer rows than requests.")
            # FA4's kernel uses a packed row stride derived from max_seqlen_k.
            if (causal or self.sliding_window is not None) and not self.key_cache.is_contiguous():
                context = get_forward_context()
            key, value, block_table = _fa4_cache_views(
                self.key_cache,
                self.value_cache,
                block_table[:num_reqs],
                forward_context=context,
            )
            block_size = self.key_cache.shape[1]
            max_seqlen_k = block_table.shape[1] * block_size
        else:
            if not causal or key is None or value is None:
                raise RuntimeError("FA4 requires a paged KV cache or dense causal Q/K/V.")
            key = key[:num_tokens].reshape(num_tokens, self.num_kv_heads, self.head_size).contiguous()
            value = value[:num_tokens].reshape(num_tokens, self.num_kv_heads, self.head_size).contiguous()
            block_table = None
            block_size = None
            max_seqlen_k = max_seqlen_q
        # Q may be a strided view of a fused QKV projection. FA4 uses packed TND.
        query = query[:num_tokens].reshape(num_tokens, self.num_heads, self.head_size).contiguous()
        dense_kv_offsets = {"cu_seqlens_k": cu_seqlens_q} if block_table is None else {}

        # Share conversions and AICPU metadata within this forward only. Include
        # scale, dtype and page capacity: they affect tiling even for equal heads.
        cache_key = (
            seq_lens.data_ptr(),
            seq_lens.stride(),
            causal,
            window,
            cu_seqlens_q.data_ptr() if cu_seqlens_q is not None else None,
            max_seqlen_q,
            num_tokens,
            num_reqs,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            block_size,
            max_seqlen_k,
            query.dtype,
            query.device,
            self.scale,
        )
        if context is None:
            context = get_forward_context()
        cache = getattr(context, _FA4_META_CACHE_ATTR, None)
        if cache is None:
            cache = {}
            setattr(context, _FA4_META_CACHE_ATTR, cache)
        if cache_key not in cache:
            if causal:
                cache_seqlens = seq_lens.to(torch.int32) if block_table is not None else None
            else:
                cu_seqlens_q, cache_seqlens = _build_fa4_seq_tensors(num_tokens, seq_lens)
            scheduler_metadata = fa4.get_scheduler_metadata(
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                nheads=self.num_heads,
                nheads_kv=self.num_kv_heads,
                headdim=self.head_size,
                seqused_k=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                causal=causal,
                window_size_left=window[0],
                window_size_right=window[1],
                num_splits=0,
                **dense_kv_offsets,
            )
            padding_queries = None
            if causal and _EXTRA_CTX.capturing:
                # FA4 doesn't write the unused tail of the captured Q buffer.
                token_indices = torch.arange(num_tokens, dtype=torch.int32, device=query.device)
                padding_queries = token_indices >= cu_seqlens_q[-1]
            cache[cache_key] = cu_seqlens_q, cache_seqlens, scheduler_metadata, padding_queries
        cu_seqlens_q, cache_seqlens, scheduler_metadata, padding_queries = cache[cache_key]
        attn_output = fa4.flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=cache_seqlens,
            page_table=block_table,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=causal,
            window_size=window,
            scheduler_metadata=scheduler_metadata,
            num_splits=0,
            return_lse=False,
            **dense_kv_offsets,
        )
        if padding_queries is not None:
            attn_output.masked_fill_(padding_queries[:, None, None], 0)
        output[:num_tokens] = attn_output.view(num_tokens, self.num_heads, self.head_size)
        return output


class AscendFA4Backend(AscendAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[AscendFA4Impl]:
        return AscendFA4Impl

    @staticmethod
    def get_builder_cls() -> type[AscendFA4MetadataBuilder]:
        return AscendFA4MetadataBuilder


class AscendFA4TargetMetadataBuilder(AscendFA4MetadataBuilder):
    role = "target"


class AscendFA4TargetBackend(AscendFA4Backend):
    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type[AscendFA4TargetMetadataBuilder]:
        return AscendFA4TargetMetadataBuilder
