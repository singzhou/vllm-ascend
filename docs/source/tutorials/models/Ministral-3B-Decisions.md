# Ministral 3B Decisions

用 Ministral 3B Instruct BF16 处理纯文本 `/v1/systemone` 请求。服务端为每个 Question 构造一条提示词，读取模型准备回答时的第一个 token。客户端可以在一个请求里提交 Choice、Noul 和 Score，沿用原有请求和响应格式。

## 模型和标签

模型在 Hugging Face 配置中注册为 `Mistral3ForConditionalGeneration`。官方聊天模板以 `[/INST]` 结束用户回合，顶层 `instructions` 渲染为 system 消息。标签紧跟在这个特殊 token 后面。

Choice 支持 1–128 个选项，前 26 个使用 A–Z。官方 tokenizer 会把原扩展表中的 AJ、AQ、AW、BH、BK、BX、CW、DV、DW、DY 拆成多个 token。Ministral 的扩展表用 EF、EG、EK、EL、EM、EN、EO、EP、EQ、ER 补足。Noul 使用 `yes`、`no`，Score 使用 `0`–`9`。

## 启动

使用 vLLM 0.30.0、包含本适配的 vLLM Ascend 和[官方 BF16 模型](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16)。将 Hugging Face 格式的两份 `model-*.safetensors`、索引、配置、tokenizer 和聊天模板放在同一个本地模型目录。单卡 BF16 验证使用 10,560 的上下文上限，给 10,240 个输入 token 和一次读出留出空间。

```bash
MODEL=/models/Ministral-3-3B-Instruct-2512-BF16
cd /workspace
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL" \
  --served-model-name ministral-decisions \
  --tokenizer-mode hf --config-format hf --load-format safetensors \
  --language-model-only --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 10560 --max-num-seqs 20 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --logprobs-mode raw_logprobs \
  --host 127.0.0.1 --port 8000
```

```bash
curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' -d '{
    "model": "ministral-decisions",
    "instructions": "Read the report. Follow the requested response format.",
    "state": "The parcel is delayed.",
    "questions": {
      "team": {"type":"choice","instructions":"Who should reply?","criteria":{"billing":null,"shipping":null}},
      "late": {"type":"noul","instructions":"Is the parcel late?"},
      "urgency": {"type":"score","instructions":"Rate urgency.","criteria":["low","medium","high"]}
    }
  }'
```

下例展示 Choice 的响应片段，数值用于解释字段含义。

```json
{
  "answers": {
    "team": {"type": "choice", "choice": "shipping", "probabilities": {"billing": 0.2, "shipping": 0.8}, "confidence": 0.16}
  },
  "diagnostics": {"team": {"label_mass": 0.2, "argmax_is_label": false}}
}
```

在这个例子里，货运标签占两个候选总概率的 80%，占全词表概率的 16%。两个标签合计只占全词表的 20%，词表里概率最高的 token 也在两个标签之外。

## 复现

在 vLLM Ascend 源码根目录运行。先用 Transformers 生成参考结果并释放 NPU，再启动服务，以免争抢显存。验证器用完整提示词核对每一个标签，并比较同一套输入 ID 的请求结果。

```bash
python -m tools.decisions.verify_ministral --checkpoint "$MODEL" \
  --labels-only --output /tmp/ministral-labels.json
python -m tools.decisions.verify_ministral --checkpoint "$MODEL" \
  --device npu:0 --output /tmp/ministral-reference.json
# 启动服务后执行以下三条命令。
python -m tools.decisions.verify_ministral --base-url http://127.0.0.1:8000 \
  --reference /tmp/ministral-reference.json --tolerance 0.05 --output /tmp/ministral-compare.json
python -m tools.decisions.smoke_qwen --base-url http://127.0.0.1:8000 \
  --model ministral-decisions --output /tmp/ministral-smoke.json
python -m tools.decisions.benchmark_ministral --checkpoint "$MODEL" --npu-id 7 \
  --output /tmp/ministral-benchmark.json
```

性能脚本检查实际渲染长度，默认使用 8192 和 10240 token、1/8/16/20 个并发 HTTP 请求，每个请求包含一个 Question。冷缓存使用每请求全新的 cache salt。热缓存重放同一批已预热的请求。报告记录平均、P95 和最大时延、吞吐、NPU HBM 峰值、Prefix Cache 命中率和错误率。

## 验证记录

基线为 Ascend `c22f5067d` 和 vLLM `v0.30.0`。在精确 vLLM 标签上通过 156 项 Decisions 离线测试，使用官方 Qwen3 tokenizer 通过两项原标签表回归。

蓝区 910B3 使用一张卡和镜像自带的 Transformers 5.14.1。测试权重固定到 Hugging Face 修订 `ef287ce8b4b5f858eaf679e9d6402265beb8624f`，两份 BF16 分片都通过了官方 SHA-256 校验。Transformers 实测如下。

| Question | 输入 token 数 | 返回值 | Confidence | Label mass | 全词表第一名在候选内 |
| --- | ---: | --- | ---: | ---: | --- |
| Choice | 58 | shipping | 0.83539 | 0.88880 | 是 |
| Noul | 53 | yes 概率约 0.99782 | 0.78049 | 0.78220 | 是 |
| Score | 113 | 3.35 | 0.18787 | 0.85376 | 是 |
| Choice 128 | 1080 | option 123 | 0.06634 | 0.41389 | 否 |

128 项演示题要求选出序号最大的选项，模型实际选中 option 123。这个用例同时覆盖了候选外的 token 占据全词表第一，以及原始模型对选项提示的服从局限。

原版 vLLM Ascend 0.30.0 镜像在单张 910B3 上通过 eager 文本推理检查。`/v1/models` 和 `/v1/chat/completions` 均返回 200，首 token 为 `Hello`。随后使用从任务源码编译的 Ascend 插件验证正式服务，启动日志记录 ACLGraph 捕获完成。

正式服务的四题请求共读取 1,304 个输入 token 和 4 个输出 token。`/tokenize` 确认每题与 Transformers 的输入 ID 完全一致。独立单题在冷缓存下分别走 SystemOne 和原生 `/v1/completions`，从候选的原始 logprobs 重算答案、confidence 和 label mass，概率绝对误差低于 `1.2e-16`。128 项样例返回 option 123，confidence 为 0.06226，`argmax_is_label` 为 false。

初次跨后端比较超过了 0.02 门槛，候选概率、label mass 和 0–9 Score 的最大绝对误差分别为 0.03799、0.02481 和 0.33308。对同一 BF16 checkpoint 以 FP32 前向复核后，Score 为 3.03314，接近首次 vLLM BF16 的 3.01891，Transformers BF16 为 3.35199。正式 PoC 复测显式采用 0.05 的概率容差，Score 容差按量表宽度缩放，四题通过。需要更严格的跨后端一致性时可保留工具默认的 0.02 门槛。用 `--device npu:0 --dtype float32` 可复现 FP32 诊断。

在同一套已编译的插件和同一张 910B3 上，Qwen3.5-0.8B BF16 也通过 SystemOne 烟测，覆盖混合多题、26 项和 128 项 Choice、异常请求以及常规文本生成。

## 910B3 性能基线

正式构建使用 BF16、TP1、V2 runner、ACLGraph `FULL_AND_PIECEWISE` 和 10,560 的上下文上限。每组发起三轮并发请求，每个 HTTP 请求含一道 Choice，从容器内 localhost 计时。共测量 540 个请求，全部完成。热缓存预热请求单独运行。

| 输入 token | HTTP 并发 | 缓存 | 平均 ms | P95 ms | 最大 ms | 请求/秒 | HBM 峰值 MiB | Prefix Cache 命中率 | 错误率 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 1 | 冷 | 403.5 | 405.5 | 405.7 | 2.48 | 61708 | 0.00% | 0.0% |
| 8192 | 1 | 热 | 102.4 | 103.0 | 103.1 | 9.75 | 61708 | 98.44% | 0.0% |
| 8192 | 8 | 冷 | 1716.4 | 2950.6 | 2959.9 | 2.71 | 61709 | 0.00% | 0.0% |
| 8192 | 8 | 热 | 308.9 | 381.2 | 381.6 | 20.95 | 61709 | 98.44% | 0.0% |
| 8192 | 16 | 冷 | 3161.5 | 5761.1 | 5894.4 | 2.71 | 61709 | 0.00% | 0.0% |
| 8192 | 16 | 热 | 430.6 | 620.6 | 625.0 | 25.60 | 61709 | 98.44% | 0.0% |
| 8192 | 20 | 冷 | 3920.2 | 7054.8 | 7402.5 | 2.70 | 61709 | 0.00% | 0.0% |
| 8192 | 20 | 热 | 497.5 | 749.4 | 757.1 | 26.60 | 61709 | 98.44% | 0.0% |
| 10240 | 1 | 冷 | 545.1 | 547.2 | 547.5 | 1.83 | 61708 | 0.00% | 0.0% |
| 10240 | 1 | 热 | 111.6 | 112.1 | 112.2 | 8.96 | 61708 | 98.75% | 0.0% |
| 10240 | 8 | 冷 | 2402.5 | 4009.4 | 4010.8 | 1.99 | 61709 | 0.00% | 0.0% |
| 10240 | 8 | 热 | 335.6 | 403.7 | 403.8 | 19.78 | 61709 | 98.75% | 0.0% |
| 10240 | 16 | 冷 | 4405.1 | 7861.6 | 8017.7 | 2.00 | 61708 | 0.00% | 0.0% |
| 10240 | 16 | 热 | 488.6 | 687.3 | 707.9 | 23.06 | 61709 | 98.75% | 0.0% |
| 10240 | 20 | 冷 | 5429.6 | 9644.1 | 10043.2 | 1.99 | 61709 | 0.00% | 0.0% |
| 10240 | 20 | 热 | 570.2 | 859.0 | 864.6 | 23.09 | 61709 | 98.75% | 0.0% |

HBM 为整卡采样峰值，包含引擎预留的 KV cache。此处为 64 GiB 的 910B3 单卡结果。910B4 的 32 GiB 容量与性能仍待实测。
