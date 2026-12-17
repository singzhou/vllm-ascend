# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only checks for the live Decisions mixed-batch acceptance criteria."""

import json
from types import SimpleNamespace

import pytest

from tools.decisions.verify_mixed import matches, read_events

RUN = "jev-abcd"
DECISION = f"{RUN}-d1"
GENERATION = f"{RUN}-g0"


def event(**changes):
    rows = {DECISION: {"labels": 128, "drafts": 0}, GENERATION: {"labels": 0, "drafts": 3}}
    return {
        "tp": 2,
        "rank": 0,
        "sharded": True,
        "columns": 129,
        "graph": "FULL",
        "rows": rows,
        "verification": rows,
    } | changes


def confirmed(record, *, require_graph=True, require_sharded=True):
    args = SimpleNamespace(tp=2, require_graph=require_graph, require_sharded=require_sharded)
    return matches(record, {DECISION}, {GENERATION}, args)


@pytest.mark.parametrize("graph", ["FULL", "PIECEWISE"])
def test_accepts_local_mixed_verification(graph):
    assert confirmed(event(graph=graph))


@pytest.mark.parametrize(
    "changes",
    [
        {"tp": 1},
        {"columns": 128},
        {"columns": 130},
        {"sharded": False},
        {"graph": None},
        {"graph": "NONE"},
        {"verification": {}},
    ],
)
def test_missing_step_evidence_fails(changes):
    assert not confirmed(event(**changes))


def test_optional_graph_and_sharding_are_independent():
    assert confirmed(event(graph=None), require_graph=False)
    assert confirmed(event(sharded=False), require_sharded=False)
    assert not confirmed(event(graph=None), require_sharded=False)
    assert not confirmed(event(sharded=False), require_graph=False)


@pytest.mark.parametrize(
    ("decision", "generation", "labels", "drafts"),
    [
        (DECISION, GENERATION, 127, 3),
        (DECISION, GENERATION, 128, 0),
        ("jev-abcd-d10", GENERATION, 128, 3),
        (DECISION, "jev-ffff-g0", 128, 3),
        (GENERATION, DECISION, 128, 3),
    ],
)
def test_checks_candidate_and_draft_counts_on_the_expected_requests(decision, generation, labels, drafts):
    local = {decision: {"labels": labels, "drafts": 0}, generation: {"labels": 0, "drafts": drafts}}
    assert not confirmed(event(verification=local))


@pytest.mark.parametrize("other_rank", [0, 1])
def test_never_combines_different_calls_or_ranks(tmp_path, other_rank):
    # Both requests occur in the global batch. No single verifier handled both.
    rows = event()["rows"]
    records = [
        event(verification={DECISION: rows[DECISION]}),
        event(rank=other_rank, verification={GENERATION: rows[GENERATION]}),
    ]
    path = tmp_path / "server.log"
    lines = ["unrelated line", "JEV_SAMPLE " + json.dumps(event()).replace(RUN, "jev-ffff")]
    lines.extend(f"(Worker) JEV_SAMPLE {json.dumps(record)}" for record in records)
    path.write_text("\n".join(lines), encoding="utf-8")
    events = list(read_events(path, RUN))
    assert events == records
    assert not any(confirmed(record) for record in events)
    assert not list(read_events(None, RUN))
