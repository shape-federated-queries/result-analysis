from __future__ import annotations

import json
import statistics
from pathlib import Path

import pandas as pd
from pydantic import TypeAdapter

from .types import (
    MAIN_PROFILE,
    REFERENCE_EXPERIMENT,
    Benchmark,
    Construction,
    Engine,
    Outcome,
    QueryRecord,
    ResultFile,
)

RESULTS_PATH = Path("./results")

FEDSHOP_BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark.FEDSHOP_ORIGINAL_0,
    Benchmark.FEDSHOP_ORIGINAL_9,
    Benchmark.FEDSHOP_SPECIALIZED_0,
    Benchmark.FEDSHOP_SPECIALIZED_9,
)
BENCHMARKS: tuple[Benchmark, ...] = (Benchmark.LARGERDFBENCH, *FEDSHOP_BENCHMARKS)


def result_path(benchmark: Benchmark) -> Path:
    if benchmark is Benchmark.LARGERDFBENCH:
        return RESULTS_PATH / "largerdfbench" / "largerdfbench.json"
    return RESULTS_PATH / "fedshop" / f"{benchmark.value.removeprefix('fedshop-')}.json"


def load_result_file(benchmark: Benchmark) -> ResultFile:
    with open(result_path(benchmark)) as f:
        return TypeAdapter(ResultFile).validate_python(json.load(f))


def load_construction() -> dict[Benchmark, Construction]:
    with open(RESULTS_PATH / "construction.json") as f:
        raw = TypeAdapter(dict[str, Construction]).validate_python(json.load(f))
    return {Benchmark(key): value for key, value in raw.items()}


def outcome(record: QueryRecord) -> Outcome:
    """How the query ended: answered (correctly or not), out of time, out of memory, or failed otherwise."""
    if record["status"] == "timeout":
        return Outcome.TIMEOUT
    if record["status"] == "error":
        if record["error"] == "out-of-memory":
            return Outcome.OUT_OF_MEMORY
        return Outcome.TESTBED if record["error"] == "testbed" else Outcome.ERROR
    if record["correct"] is None:
        return Outcome.UNCHECKED
    return Outcome.CORRECT if record["correct"] else Outcome.INCORRECT


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float("nan")


def benchmark_frame(benchmark: Benchmark) -> pd.DataFrame:
    """One row per engine, shape profile and query of a benchmark.

    `Profile` is the shape profile of the SASS engines, and None for the engines that do not
    read shapes (Comunica, FedUP), which run once per benchmark."""
    data = load_result_file(benchmark)
    rows = []
    for engine_record in data["engines"]:
        experiment = engine_record["experiment"]
        profile = None if experiment == REFERENCE_EXPERIMENT else experiment
        for record in engine_record["queries"]:
            rows.append(
                {
                    "Benchmark": benchmark,
                    "Profile": profile,
                    "Engine": Engine(engine_record["engine"]),
                    "Query": record["query"],
                    "Outcome": outcome(record),
                    "Correct": outcome(record) is Outcome.CORRECT,
                    "Times": [float(t) for t in record["timesMs"]],
                    "MeanMs": _mean(record["timesMs"]),
                    "FirstAnswerMs": _mean(record["firstAnswerMs"]),
                    "PlanningMs": _mean(record["planningMs"]),
                    # The execution time without the source selection, which every engine
                    # but Comunica spends before sending its first request.
                    "EvaluationMs": _mean([t - p for t, p in zip(record["timesMs"], record["planningMs"])])
                    if len(record["planningMs"]) == len(record["timesMs"])
                    else _mean(record["timesMs"]),
                    "Requests": _mean(record["requests"]),
                    "SummaryLoadMs": record["summaryLoadMs"],
                    "PeakMemoryBytes": record["peakMemoryBytes"],
                    "Assignments": record["assignments"],
                    "PatternSources": record["patternSources"],
                    "SoundSelection": record["soundSelection"],
                    "MissingSources": record["missingSources"],
                    "Results": record["results"],
                    "Expected": record["expected"],
                }
            )
    return pd.DataFrame(rows)


def engine_frame(frame: pd.DataFrame, engine: Engine, profile: str = MAIN_PROFILE) -> pd.DataFrame:
    """The rows of one engine, indexed by query. A SASS engine is taken with `profile`."""
    if engine in (Engine.STOCK, Engine.FEDUP, Engine.FEDUP_FEDX):
        rows = frame[(frame["Engine"] == engine) & frame["Profile"].isna()]
    else:
        rows = frame[(frame["Engine"] == engine) & (frame["Profile"] == profile)]
    return rows.set_index("Query")


def engines_of(frame: pd.DataFrame) -> list[Engine]:
    """The engines run on a benchmark, in the order of `Engine`."""
    present = set(frame["Engine"])
    return [engine for engine in Engine if engine in present]


def profiles_of(frame: pd.DataFrame) -> list[str]:
    return sorted(str(p) for p in frame["Profile"].dropna().unique())


def is_complete(benchmark: Benchmark) -> bool:
    return load_result_file(benchmark)["complete"]
