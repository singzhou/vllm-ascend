# SPDX-License-Identifier: Apache-2.0
"""Select MRV2 FA4 while the live model-loading role is available."""

import torch
from vllm import envs as vllm_envs
from vllm.compilation import backends
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention import attention
from vllm.v1.attention.backend import AttentionType

from vllm_ascend import envs
from vllm_ascend.attention.fa4_v1 import AscendFA4Backend, AscendFA4TargetBackend
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_original_get_attn_backend = attention.get_attn_backend
_DRAFT_METHOD_BY_TAG = {"dspark_head": "dspark", "dflash_head": "dflash"}
_QWEN_GDN_MODEL_TYPES = {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"}


def _get_fa4_backend(head_size, dtype, kv_cache_dtype, **kwargs):
    config = get_current_vllm_config()
    parallel = config.parallel_config
    if (
        not get_current_hardware_profile().supports(HardwareCapability.FLASH_ATTN_NPU_4)
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.kv_transfer_config is not None
        or getattr(config.quant_config, "enable_c8_quant", False)
        or vllm_envs.VLLM_BATCH_INVARIANT
        or vllm_envs.VLLM_KV_CACHE_LAYOUT in ("LBHNC", "HND")
        or dtype not in (torch.float16, torch.bfloat16)
        or kv_cache_dtype not in (None, "auto", "float16", "bfloat16")
        or kwargs.get("attn_type") not in (None, AttentionType.DECODER)
        or any(
            kwargs.get(flag)
            for flag in ("use_mla", "has_sink", "use_sparse", "use_mm_prefix", "use_per_head_quant_scales")
        )
    ):
        return None

    # vLLM memoizes backend selection without the loading role. Resolve the
    # opt-in route before that cache so a causal draft cannot reuse the target.
    model = config.model_config
    spec = config.speculative_config
    tag = backends.model_tag
    draft_method = _DRAFT_METHOD_BY_TAG.get(tag)
    if draft_method is not None:
        if (
            envs.VLLM_ASCEND_FA4_DRAFT_ATTN
            and spec is not None
            and spec.method == draft_method
            and head_size in (128, 256)
        ):
            return AscendFA4Backend
    elif (
        tag == "backbone"
        and envs.VLLM_ASCEND_FA4_TARGET_ATTN
        and model is not None
        and model.hf_text_config.model_type in _QWEN_GDN_MODEL_TYPES
        and not getattr(model, "rswa_window", None)
        and head_size == 256
        and not kwargs.get("has_sliding_window")
    ):
        return AscendFA4TargetBackend
    return None


def _select_attention_backend(head_size, dtype, kv_cache_dtype, **kwargs):
    backend = _get_fa4_backend(head_size, dtype, kv_cache_dtype, **kwargs)
    if backend is not None:
        return backend
    return _original_get_attn_backend(head_size, dtype, kv_cache_dtype, **kwargs)


def install_fa4_selector() -> None:
    attention.get_attn_backend = _select_attention_backend
