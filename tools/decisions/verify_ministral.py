# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the official Ministral tokenizer, BF16 logits and SystemOne HTTP results."""

import argparse
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from transformers import AutoTokenizer

from tools.decisions.smoke_qwen import request_json
from vllm_ascend.entrypoints.structured_decisions.protocol import StructuredDecisionRequest
from vllm_ascend.entrypoints.structured_decisions.question_types import CHOICE_LABELS_128
from vllm_ascend.entrypoints.structured_decisions.serving import parse_questions
from vllm_ascend.entrypoints.structured_decisions.strategies import (
    MinistralNextTokenStrategy,
    ReadContext,
)

MODEL_ALIAS = "ministral-decisions"
VOCAB_SIZE = 131072


def payload():
    return {
        "model": MODEL_ALIAS,
        "instructions": "Answer questions using the report. Follow the requested response format.",
        "state": {"report": "The parcel is delayed. No payment or invoice problem was reported."},
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Who should help?",
                "criteria": {"billing": None, "shipping": None},
            },
            "late": {"type": "noul", "instructions": "Is the parcel late?"},
            "urgency": {
                "type": "score",
                "instructions": "Rate urgency from lowest to highest.",
                "criteria": [f"level {index}" for index in range(10)],
            },
            "wide": {
                "type": "choice",
                "instructions": "Pick the option with the highest sequence number.",
                "criteria": {f"option {index:03}": None for index in range(128)},
            },
        },
    }


def render_cases(tokenizer, request):
    renderer = SimpleNamespace(get_tokenizer=lambda: tokenizer)
    engine = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: VOCAB_SIZE))
    strategy = MinistralNextTokenStrategy(ReadContext(engine, SimpleNamespace(renderer=renderer), None, "auto", {}))
    body = StructuredDecisionRequest.model_validate(request)
    for question in parse_questions(body, strategy.limits()):
        read_question = strategy._question_for_read(question)
        messages = []
        if body.instructions:
            messages.append({"role": "system", "content": body.instructions})
        messages.append(
            {"role": "user", "content": strategy._content(strategy.render_state(body.state), read_question)}
        )
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        assert prompt_ids[-len(strategy.tail) :] == strategy.tail
        if body.instructions:
            assert f"[SYSTEM_PROMPT]{body.instructions}[/SYSTEM_PROMPT]" in prompt
        # Retokenize the complete prompt, including the user's exact question and the system turn.
        for label in read_question.labels:
            assert tokenizer.encode(prompt + label, add_special_tokens=False) == [
                *prompt_ids,
                strategy.label_ids[label],
            ], (question.id, label)
        yield (
            question,
            messages,
            prompt,
            prompt_ids,
            read_question.labels,
            [strategy.label_ids[label] for label in read_question.labels],
        )


def reference(args):
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, fix_mistral_regex=True)
    request = payload()
    cases = list(render_cases(tokenizer, request))
    # Check the default system prompt path too.
    list(render_cases(tokenizer, request | {"instructions": None}))
    extended_prompt = cases[-1][2]
    extended_ids = cases[-1][3]
    invalid = [
        label
        for label in CHOICE_LABELS_128
        if (ids := tokenizer.encode(extended_prompt + label, add_special_tokens=False))[:-1] != extended_ids
    ]
    report = {
        "checkpoint": args.checkpoint,
        "payload": request,
        "qwen_labels_split_by_ministral": invalid,
        "cases": {},
    }
    if not args.labels_only:
        torch = importlib.import_module("torch")
        if args.device.startswith("npu"):
            importlib.import_module("torch_npu")
        transformers = importlib.import_module("transformers")
        model = (
            transformers.AutoModelForImageTextToText.from_pretrained(
                args.checkpoint, dtype=getattr(torch, args.dtype), attn_implementation="eager", local_files_only=True
            )
            .eval()
            .to(args.device)
        )
        report["transformers_version"] = transformers.__version__
        report["dtype"] = args.dtype

    for question, messages, _, ids, labels, label_ids in cases:
        case = {"messages": messages, "prompt_token_ids": ids, "labels": dict(zip(labels, label_ids))}
        report["cases"][question.id] = case
        if args.labels_only:
            continue
        input_ids = torch.tensor([ids], device=args.device)
        with torch.inference_mode():
            logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            full_probs = logits.softmax(dim=-1)
            candidates = full_probs[label_ids]
            mass = candidates.sum().item()
            probs = (candidates / mass).tolist()
            top_id = int(logits.argmax())
        case.update(
            answer=question.type.answer(question, probs, mass),
            diagnostics={"label_mass": mass, "argmax_is_label": top_id in label_ids},
            argmax_token_id=top_id,
        )
    return report


def compare_engine_read(base_url, request, qid, case, batch_answer):
    """Compare single-question reads with the same input IDs and a cold cache."""
    single_request = request | {
        "questions": {qid: request["questions"][qid]},
        "cache_salt": uuid4().hex,
    }
    status, decision = request_json(base_url, "/v1/systemone", single_request, 60)
    if status != 200 or decision["usage"]["input_tokens"] != len(case["prompt_token_ids"]):
        return {"decision_status": status, "ok": False}
    answer = decision["answers"][qid]
    diagnostics = decision["diagnostics"][qid]
    label_ids = list(case["labels"].values())
    keys = [f"token_id:{index}" for index in label_ids]
    status, result = request_json(
        base_url,
        "/v1/completions",
        {
            "model": request["model"],
            "prompt": case["prompt_token_ids"],
            "cache_salt": uuid4().hex,
            "add_special_tokens": False,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": 0,
            "logprob_token_ids": label_ids,
            "return_tokens_as_token_ids": True,
        },
        60,
    )
    if status != 200:
        return {"status": status, "ok": False}
    logprobs = result["choices"][0]["logprobs"]
    output_id = logprobs["tokens"][0]
    top_logprobs = logprobs["top_logprobs"][0]
    if not all(key in top_logprobs for key in keys):
        return {"status": status, "missing_candidates": True, "ok": False}
    full_probs = [math.exp(top_logprobs[key]) for key in keys]
    mass = sum(full_probs)
    probabilities = [probability / mass for probability in full_probs]
    options = list(case["answer"]["probabilities"])
    probability_delta = max(
        abs(answer["probabilities"][name] - expected) for name, expected in zip(options, probabilities)
    )
    confidence_delta = abs(answer["confidence"] - max(full_probs))
    mass_delta = abs(diagnostics["label_mass"] - mass)
    argmax_matches = diagnostics["argmax_is_label"] == (output_id in keys)
    if answer["type"] == "choice":
        answer_matches = answer["choice"] == options[max(range(len(options)), key=probabilities.__getitem__)]
    elif answer["type"] == "noul":
        answer_matches = math.isclose(answer["noul"], probabilities[0], abs_tol=1e-5)
    else:
        expected_score = sum(index * probability for index, probability in enumerate(probabilities))
        answer_matches = math.isclose(answer["score"], expected_score, abs_tol=1e-5)
    return {
        "status": status,
        "single_vs_batch_probability_delta": max(
            abs(answer["probabilities"][name] - batch_answer["probabilities"][name]) for name in options
        ),
        "max_probability_delta": probability_delta,
        "confidence_delta": confidence_delta,
        "label_mass_delta": mass_delta,
        "argmax_matches": argmax_matches,
        "answer_matches": answer_matches,
        "ok": argmax_matches and answer_matches and max(probability_delta, confidence_delta, mass_delta) <= 1e-5,
    }


def compare(args, expected):
    request = expected["payload"]
    status, result = request_json(args.base_url, "/v1/systemone", request, 120, None)
    report = {
        "status": status,
        "body": result,
        "tolerance": args.tolerance,
        "checks": {},
        "errors": [],
        "reference_errors": [],
    }
    if status != 200:
        report["errors"].append("SystemOne HTTP request failed")
        return report
    for qid, case in expected["cases"].items():
        status, tokenized = request_json(
            args.base_url, "/tokenize", {"model": request["model"], "messages": case["messages"]}, 60, None
        )
        if status != 200 or tokenized.get("tokens") != case["prompt_token_ids"]:
            report["errors"].append(f"{qid}: vLLM prompt token IDs differ from Transformers")
        actual = result["answers"][qid]
        diagnostics = result["diagnostics"][qid]
        answer = case["answer"]
        errors = report["reference_errors"]
        for field in ("type", "choice", "legend"):
            if actual.get(field) != answer.get(field):
                errors.append(f"{qid}: {field} differs")
        score_delta = None
        if actual["type"] == "score":
            score_delta = abs(actual["score"] - answer["score"])
            # A score is an expectation over the full scale, rather than a probability.
            if score_delta > (len(answer["legend"]) - 1) * args.tolerance:
                errors.append(f"{qid}: score differs")
        if diagnostics["argmax_is_label"] != case["diagnostics"]["argmax_is_label"]:
            errors.append(f"{qid}: argmax_is_label differs")
        mass_delta = abs(diagnostics["label_mass"] - case["diagnostics"]["label_mass"])
        if mass_delta > args.tolerance:
            errors.append(f"{qid}: label_mass differs")
        confidence_delta = abs(actual["confidence"] - answer["confidence"])
        if confidence_delta > args.tolerance:
            errors.append(f"{qid}: confidence differs")
        probabilities = actual["probabilities"]
        if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6):
            report["errors"].append(f"{qid}: candidate probabilities do not sum to 1")
        max_probability_delta = max(abs(value - answer["probabilities"][key]) for key, value in probabilities.items())
        if max_probability_delta > args.tolerance:
            errors.append(f"{qid}: candidate probabilities differ")
        engine_read = compare_engine_read(args.base_url, request, qid, case, actual)
        if not engine_read["ok"]:
            report["errors"].append(f"{qid}: Decisions differs from native vLLM logprobs")
        report["checks"][qid] = {
            "max_probability_delta": max_probability_delta,
            "confidence_delta": confidence_delta,
            "label_mass_delta": mass_delta,
            "score_delta": score_delta,
            "engine_read": engine_read,
        }
    if not args.engine_only:
        report["errors"].extend(report["reference_errors"])
    if result["usage"]["input_tokens"] != sum(len(case["prompt_token_ids"]) for case in expected["cases"].values()):
        report["errors"].append("SystemOne input token usage differs from the verified prompts")
    if result["usage"]["output_tokens"] != len(expected["cases"]):
        report["errors"].append("SystemOne did not read exactly one output token per question")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="local HF checkpoint directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--base-url", help="compare an existing Transformers report against this vLLM server")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument(
        "--engine-only",
        action="store_true",
        help="require native engine agreement while reporting cross-backend differences without a failure exit",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.base_url:
        if not args.reference:
            parser.error("--base-url requires --reference")
        expected = json.loads(args.reference.read_text(encoding="utf-8"))
        if not expected.get("transformers_version"):
            parser.error("--reference needs logits from the real checkpoint")
        report = compare(args, expected)
    else:
        if not args.checkpoint:
            parser.error("--checkpoint is required to build a reference")
        report = reference(args)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bool(report.get("errors"))


if __name__ == "__main__":
    raise SystemExit(main())
