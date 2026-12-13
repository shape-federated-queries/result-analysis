"""Unit tests for the outcome of a query in lib.datasets, and checks of the committed data."""

from __future__ import annotations

from lib.datasets import BENCHMARKS, benchmark_frame, engine_frame, outcome
from lib.types import Benchmark, Engine, Outcome, QueryRecord


def _record(**fields: object) -> QueryRecord:
    base: dict[str, object] = {
        "query": "q",
        "status": "ok",
        "correct": True,
        "reference": "official",
        "results": 1,
        "expected": 1,
        "timesMs": [1.0],
        "firstAnswerMs": [1.0],
        "planningMs": [0.5],
        "requests": [1.0],
        "summaryLoadMs": None,
        "warmupMs": None,
        "peakMemoryBytes": None,
        "assignments": None,
        "patternSources": None,
        "askQueries": None,
        "soundSelection": None,
        "missingSources": 0,
        "error": None,
    }
    base.update(fields)
    return base  # type: ignore[return-value]


def test_outcome_of_each_status() -> None:
    assert outcome(_record()) is Outcome.CORRECT
    assert outcome(_record(correct=False)) is Outcome.INCORRECT
    assert outcome(_record(correct=None)) is Outcome.UNCHECKED
    assert outcome(_record(status="timeout", correct=None)) is Outcome.TIMEOUT
    assert outcome(_record(status="error", correct=None, error="out-of-memory")) is Outcome.OUT_OF_MEMORY
    assert outcome(_record(status="error", correct=None, error="testbed")) is Outcome.TESTBED
    assert outcome(_record(status="error", correct=None, error="stack-overflow")) is Outcome.ERROR


def test_every_benchmark_runs_the_three_main_engines() -> None:
    for benchmark in BENCHMARKS:
        frame = benchmark_frame(benchmark)
        for engine in (Engine.STOCK, Engine.FEDUP, Engine.SASS):
            assert len(engine_frame(frame, engine)) > 0, (benchmark, engine)


def test_fedshop_original_batch0_matches_its_report() -> None:
    # The fedbench summary of this run: 110 correct and 10 timeouts for every engine.
    frame = benchmark_frame(Benchmark.FEDSHOP_ORIGINAL_0)
    for engine in (Engine.STOCK, Engine.FEDUP, Engine.SASS):
        counts = engine_frame(frame, engine)["Outcome"].value_counts().to_dict()
        assert counts == {Outcome.CORRECT: 110, Outcome.TIMEOUT: 10}


def test_evaluation_time_is_execution_minus_selection() -> None:
    frame = benchmark_frame(Benchmark.FEDSHOP_ORIGINAL_0)
    sass = engine_frame(frame, Engine.SASS)
    row = sass[sass["Correct"]].iloc[0]
    assert abs(row["EvaluationMs"] - (row["MeanMs"] - row["PlanningMs"])) < 1e-6
