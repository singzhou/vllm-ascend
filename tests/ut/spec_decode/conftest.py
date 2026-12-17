# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _stub_ascend_config(monkeypatch):
    # Bare speculators inspect vocabulary and DSpark MLP TP settings without
    # initializing a global Ascend config. Use the unsharded defaults.
    from vllm_ascend import ascend_config as _ascend_config_module

    monkeypatch.setattr(
        _ascend_config_module,
        "_ASCEND_CONFIG",
        SimpleNamespace(
            finegrained_tp_config=SimpleNamespace(
                lmhead_tensor_parallel_size=0, embedding_tensor_parallel_size=0, oproj_tensor_parallel_size=1
            ),
            ascend_compilation_config=object(),
            eplb_config=object(),
        ),
    )
