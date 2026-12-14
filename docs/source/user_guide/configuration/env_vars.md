# Environment Variables

vLLM Ascend uses the following environment variables to configure the system:

For `ASCEND_RT_VISIBLE_DEVICES` and its interaction with `--device-ids`, see
[NPU Device Selection](device_selection.md). The visibility variable is a runtime
setting and remains supported alongside explicit device selection.

Additionally, Ascend uses vLLM's ordinary AOT compilation cache. The upstream
`VLLM_USE_MEGA_AOT_ARTIFACT` option is disabled on Ascend, including when set
to `1`, because Ascend compilation backends do not support its Inductor
artifact format. This prevents startup failures when reusing compilation
caches on newer PyTorch releases. Ordinary AOT caching and ACL Graph modes
remain available; no configuration change is required. Existing Mega AOT
cache entries are bypassed, so the first startup after upgrading may recompile.

**Note:** Some environment variables are being migrated to `--additional-config` options. These environment variables are still supported during the migration period, and it is recommended to use `--additional-config` for new deployments. See [Additional Configuration](additional_config.md) for details.

{{ include_code('vllm_ascend/envs.py', start_after='begin-env-vars-definition', end_before='end-env-vars-definition') }}

## FA4 on Ascend A2 and A3

| Environment variable | Value | Effect |
| --- | --- | --- |
| `VLLM_ASCEND_FA4_DRAFT_ATTN` | `0` (default), `1` | Select FA4 at `1` for compatible DSpark, DFlash and DFlash2 draft attention layers, including sliding windows. |
| `VLLM_ASCEND_FA4_TARGET_ATTN` | `0` (default), `1` | Select causal FA4 at `1` for Qwen3.5-family target full attention with a head size of 256. |

FA4 needs `flash_attn_npu_4` with `get_scheduler_metadata` and `flash_attn_varlen_func`, and an unquantized NHD KV cache. The target and draft settings can be enabled independently. When compatible target and draft layers both use FA4, MRV2 reads the rejection-corrected KV lengths on device and skips the CPU snapshot.

## Adaptive GDN verification

With `enable_adaptive_verification=true` in `--speculative-config`, GDN uses the upstream variable-length Triton convolution and recurrent update by default.
Set `VLLM_ASCEND_ENABLE_ADAPTIVE_GDN_FLA=1` before starting the server to use FLA for both operators on supported devices.
The installed FLA build must support variable-length requests and two-dimensional checkpoint indices.
Set the variable to `0` or leave it unset to keep the default. Fixed-length verification is unchanged.
