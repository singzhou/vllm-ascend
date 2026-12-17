# JEV Decisions on Ascend

`POST /v1/systemone` answers 1–64 named questions about the same text or JSON
state. Each question reads the first reply token's probabilities for a fixed
set of labels. The service returns structured answers alongside the usual
generation APIs.

## Start a server

Use stock vLLM 0.30.0 and the Ascend plugin built from this branch, based on
`v0.30.0.post1`. In a Linux Ascend environment with matching CANN, PyTorch,
torch-npu, vLLM and build dependencies already installed, run these commands
from the root of this checkout. Restart any existing server to load the plugin.

```bash
python -m pip install -v -e . --no-deps --no-build-isolation
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen3-0.6B \
  --served-model-name qwen-decisions --logprobs-mode raw_logprobs \
  --enable-prefix-caching --host 127.0.0.1 --port 8010
```

Set `VLLM_USE_V2_MODEL_RUNNER=0` for Model Runner V1. Model Runner V2 uses
the requested label IDs in both ordinary sampling and rejection sampling
when generation requests bring draft tokens into the same batch.

The service requires the `generate` task and either `raw_logprobs` or
`processed_logprobs`. Use `raw_logprobs` to compare against model outputs.
Check the architecture in the served model's configuration.

| Model family | Registered architecture | Template requirement |
| --- | --- | --- |
| Qwen | `Qwen3ForCausalLM`, `Qwen3_5ForConditionalGeneration`, `Qwen3_5MoeForConditionalGeneration` | Use the model's chat template with thinking disabled. |
| Ministral 3B Instruct | `Mistral3ForConditionalGeneration` | The final prompt token must be `[/INST]`. Use the [Ministral deployment guide](../../docs/source/tutorials/models/Ministral-3B-Decisions.md) for HF tokenizer, configuration and safetensors settings. |

Both strategies accept text only. At initialization the handler checks that
each label appends a unique, in-vocabulary, non-special token at the reply
boundary. Ministral uses its own 128-label table. If ordinary generation works
but Decisions is unavailable, check the architecture, logprobs mode and server
logs for a tokenizer or template mismatch.

## Send a request

Run this example from a second shell. Top-level `instructions` become the
system message. Each user message contains the shared `state`, a blank line
and one question. Thinking is off by default and enabling it is rejected.

```bash
curl -fsS http://127.0.0.1:8010/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "qwen-decisions",
  "instructions": "Answer each question about the customer report.",
  "state": "My package has not arrived.",
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should reply?",
      "criteria": {"billing": null, "shipping": null}},
    "delayed": {"type": "noul", "instructions": "Is the package delayed?"},
    "urgency": {"type": "score", "instructions": "Rate urgency.",
      "criteria": ["low", "medium", "high"]}
  }
}'
```

| Type | `criteria` | Result in `answers[question_id]` |
| --- | --- | --- |
| `choice` | Map 1–128 option names to descriptions or `null` in label order. The first 26 labels are A–Z. | `choice` is the highest-probability option name. |
| `noul` | Optionally describe the `true` and `false` cases in an object. | `noul` is the probability of `yes` among `yes` and `no`. |
| `score` | List 2–10 distinct levels in order. | `score` is the probability-weighted mean of the zero-based level indices. |

For each question, `probabilities` sums to one over the labels.
`diagnostics[question_id].label_mass` measures their combined probability
over the full vocabulary. For example, if the labels account for 20% of the
vocabulary probability and the leading label takes 80% of that mass,
`confidence` is 0.16. `argmax_is_label` indicates whether the top token is
a label. `usage` sums input and output tokens across question reads.

## Optional shared-prefix warmup

Automatic prefix caching (APC) can reuse cached prompt blocks. For a cold
multi-question request, the server can first run one extra request on the
common prefix before submitting the questions. Set
`VLLM_ASCEND_DECISIONS_WARM_SHARED_PREFIX=1` before starting the server to
enable this step. The default is `0`.

Warmup requires a hybrid model, APC enabled, at least two questions sharing
128 or more leading tokens, data parallel size 1 and no KV transfer. The
Qwen3-0.6B example above skips warmup. Compare the two settings on an eligible
hybrid model with `benchmark_qwen.py --mode warm`, using separate cold and hot
cache measurements.

## Verify the deployment

Run these CPU checks from the repository root in an isolated test environment.
Point `../vllm` at a Git checkout of vLLM `v0.30.0`. The offline tests use a
fake engine and tokenizer. The optional CPU sampler probe requires PyTorch.

```bash
python -m pip install pytest pytest-asyncio numpy msgspec pydantic 'fastapi>=0.133,<0.137' httpx pillow regex
python tools/decisions/run_offline_tests.py --vllm-root ../vllm -q
python tools/decisions/probe_sampler_cpu.py --vllm-root ../vllm --output /tmp/sampler.json
```

On an Ascend test host with the project test dependencies and Qwen3-0.6B
weights available, run the tokenizer, sampler and single-card service tests.
The service test starts its own eager V1 and V2 servers, so reserve a free NPU.

```bash
pytest -q tests/ut/entrypoints/structured_decisions/test_next_token_tokenizer.py
pytest -q tests/ut/worker/v2/test_rejection_sampler_logprobs.py
pytest -q tests/e2e/pull_request/one_card/test_structured_decisions.py
```

With the example server running, check the actual HTTP responses and ordinary
generation. For a Qwen3.6 deployment, also check all labels against the local
tokenizer with `verify_qwen36_choice128.py --tokenizer /models/Qwen3.6-27B`.

```bash
python tools/decisions/smoke_qwen.py --base-url http://127.0.0.1:8010 \
  --model qwen-decisions --output /tmp/decisions-smoke.json
```

The Ministral guide records historical 910B3 measurements on a different
Ascend revision. Repeat its checks with the target weights and hardware.
Verify ACLGraph, tensor parallelism and concurrent speculative generation
separately when used in deployment. Record label completeness, answer
accuracy and latency separately.

## Verify speculative mixed batches

Use a dedicated MRV2 instance with a compatible target and draft model. Start
from the checkout root. This test worker observes request metadata and the
sampling result on each rank. Use the standard worker for production.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve /models/qwen36 --tensor-parallel-size 2 --max-num-seqs 8 \
  --host 127.0.0.1 --port 8010 --max-model-len 4096 \
  --enable-prefix-caching --logprobs-mode raw_logprobs \
  --enable-batch-sharded-sampling \
  --speculative-config '{"method":"dspark","model":"/models/dspark","num_speculative_tokens":7}' \
  --worker-cls tools.decisions.mixed_worker.MixedWorker >/tmp/jev-server.log 2>&1
```

Use the draft checkpoint's block size as the speculative token count.
Run the client on the same machine, in a second shell.

```bash
python tools/decisions/verify_mixed.py --tp 2 --require-sharded \
  --server-log /tmp/jev-server.log --output /tmp/jev-mixed.json
```

The client compares all 128 choice probabilities and diagnostics with an
isolated request and compares greedy generation token IDs before, during
and after the burst. It requires one local rejection sampling call to see
both the decision and a generation with draft tokens. The gathered output
must have 129 columns, including the sampled token. Exit code 2 means the
HTTP checks passed but the log did not establish the requested execution path.

Use `--require-graph` to require a FULL or PIECEWISE graph call on that mixed
step. A decode-only graph can leave mixed steps in eager mode. To test adaptive
verification separately, omit both sharding flags and add
`"enable_adaptive_verification":true` to the speculative configuration.
vLLM 0.30.0 does not support combining those two settings.
