# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only vLLM 0.30 worker for verify_mixed.py. Use on a dedicated server."""

import json

import regex as re
from vllm.distributed import get_tp_group

from vllm_ascend.worker.worker import NPUWorker

PROBE_ID = re.compile(r"(?:decision|cmpl)-(jev-[0-9a-f]+-[dg]\d+)-")


def probe_rows(batch, state, *, global_batch=False):
    """Read only host metadata. Never include other clients' IDs or prompts."""
    rows = {}
    for i, req_id in enumerate(batch.req_ids):
        match = PROBE_ID.match(req_id)
        if match:
            # Intermediate prefill scores are discarded. Only the global batch
            # has the prefill arrays aligned with req_ids after TP partitioning.
            if (
                global_batch
                and batch.num_computed_prefill_tokens_np[i] + batch.num_scheduled_tokens[i] < batch.prefill_len_np[i]
            ):
                continue
            drafts = batch.num_draft_tokens_per_req
            rows[match[1]] = {
                "labels": int(state.num_token_ids.np[batch.idx_mapping_np[i]]),
                "drafts": int(drafts[i]) if drafts is not None else 0,
            }
    return rows


class MixedWorker(NPUWorker):
    """Observe the actual local verifier, global sampler output and graph calls."""

    def execute_model(self, scheduler_output):
        self._probe_graph = None
        return super().execute_model(scheduler_output)

    def _observe_graph(self, method, mode):
        def observed(*args, **kwargs):
            result = method(*args, **kwargs)
            self._probe_graph = mode
            return result

        return observed

    def compile_or_warm_up_model(self):
        times = super().compile_or_warm_up_model()
        if not self.use_v2_model_runner:
            raise RuntimeError("MixedWorker requires VLLM_USE_V2_MODEL_RUNNER=1")
        # Match NPUWorker's lazy import of the V2 runner after device initialization.
        from vllm_ascend.worker.v2.spec_decode.rejection_sampler import AscendRejectionSampler

        runner = self.model_runner
        graph = runner.cudagraph_manager
        if graph is not None:
            graph.run_fullgraph = self._observe_graph(graph.run_fullgraph, "FULL")
            graph.run_pw_graph = self._observe_graph(graph.run_pw_graph, "PIECEWISE")

        verifier = runner.rejection_sampler
        if isinstance(verifier, AscendRejectionSampler):
            verify = verifier._verify_in_chunks

            def observe_verify(logits, input_batch, *args, **kwargs):
                result = verify(logits, input_batch, *args, **kwargs)
                self._probe_local = probe_rows(input_batch, verifier.sampler.logprob_token_ids_state)
                return result

            verifier._verify_in_chunks = observe_verify

        sharder = runner.batch_sharder
        if sharder is not None:
            shard = sharder.shard_sampler_inputs

            def observe_shard(*args, **kwargs):
                result = shard(*args, **kwargs)
                self._probe_sharded = True
                return result

            sharder.shard_sampler_inputs = observe_shard

        sample = runner.sample
        tp = get_tp_group()

        def observe_sample(hidden_states, input_batch, grammar_output):
            self._probe_local = {}
            self._probe_sharded = False
            result = sample(hidden_states, input_batch, grammar_output)
            rows = probe_rows(input_batch, runner.sampler.logprob_token_ids_state, global_batch=True)
            if any(key.rsplit("-", 1)[1].startswith("d") for key in rows):
                scores = result[0].logprobs_tensors
                event = {
                    "tp": tp.world_size,
                    "rank": tp.rank_in_group,
                    "rows": rows,
                    "verification": {key: row for key, row in self._probe_local.items() if key in rows},
                    "sharded": self._probe_sharded,
                    "columns": scores.logprobs.shape[1] if scores is not None else 0,
                    "graph": self._probe_graph,
                }
                print("JEV_SAMPLE " + json.dumps(event, separators=(",", ":")), flush=True)
            return result

        runner.sample = observe_sample
        return times
