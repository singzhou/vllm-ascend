# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.fa4_v1 import AscendFA4Backend, AscendFA4TargetBackend
from vllm_ascend.patch.worker import patch_fa4_attention as routing


@pytest.fixture
def config(monkeypatch):
    import vllm.envs

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        kv_transfer_config=None,
        quant_config=None,
        speculative_config=SimpleNamespace(method="dspark"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5_text")),
    )
    monkeypatch.setattr(routing, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(routing, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(vllm.envs, "VLLM_KV_CACHE_LAYOUT", "NHD")
    monkeypatch.delenv("VLLM_ASCEND_FA4_DRAFT_ATTN", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_FA4_TARGET_ATTN", raising=False)
    return config


@pytest.mark.parametrize("tag,method", [("dspark_head", "dspark"), ("dflash_head", "dflash")])
def test_fa4_switches_are_independent(config, monkeypatch, tag, method):
    config.speculative_config.method = method
    monkeypatch.setenv("VLLM_ASCEND_FA4_TARGET_ATTN", "1")
    monkeypatch.setattr(routing.backends, "model_tag", "backbone")
    assert routing._get_fa4_backend(256, torch.bfloat16, "auto") is AscendFA4TargetBackend

    monkeypatch.setattr(routing.backends, "model_tag", tag)
    assert routing._get_fa4_backend(256, torch.bfloat16, "auto") is None
    monkeypatch.setenv("VLLM_ASCEND_FA4_DRAFT_ATTN", "1")
    assert routing._get_fa4_backend(256, torch.bfloat16, "auto") is AscendFA4Backend
    assert routing._get_fa4_backend(128, torch.float16, "auto", has_sliding_window=True) is AscendFA4Backend

    monkeypatch.setenv("VLLM_ASCEND_FA4_TARGET_ATTN", "0")
    monkeypatch.setattr(routing.backends, "model_tag", "backbone")
    assert routing._get_fa4_backend(256, torch.bfloat16, "auto") is None
