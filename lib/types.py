from __future__ import annotations

from enum import StrEnum
from typing import Literal, TypedDict


class Benchmark(StrEnum):
    """A federation and its queries, as one run of every engine, on the Virtual Wall or, for the controlled
    federation, on a single machine."""

    LARGERDFBENCH = "largerdfbench"
    FEDSHOP_ORIGINAL_0 = "fedshop-original-batch0"
    FEDSHOP_ORIGINAL_9 = "fedshop-original-batch9"
    FEDSHOP_SPECIALIZED_0 = "fedshop-specialized-batch0"
    FEDSHOP_SPECIALIZED_9 = "fedshop-specialized-batch9"
    # The specialized batch 0 with path targets, on a single machine, checked against the ground truth.
    FEDSHOP_PATHS_0 = "fedshop-specialized-paths-batch0"
    CONTROLLED = "controlled"

    @property
    def label(self) -> str:
        return _BENCHMARK_LABELS[self]

    @property
    def short(self) -> str:
        return _BENCHMARK_SHORT[self]


_BENCHMARK_LABELS: dict[Benchmark, str] = {
    Benchmark.LARGERDFBENCH: "LargeRDFBench",
    Benchmark.FEDSHOP_ORIGINAL_0: "FedShop original, batch 0",
    Benchmark.FEDSHOP_ORIGINAL_9: "FedShop original, batch 9",
    Benchmark.FEDSHOP_SPECIALIZED_0: "FedShop specialized, batch 0",
    Benchmark.FEDSHOP_SPECIALIZED_9: "FedShop specialized, batch 9",
    Benchmark.FEDSHOP_PATHS_0: "FedShop specialized, batch 0, path targets",
    Benchmark.CONTROLLED: "Controlled federation",
}

_BENCHMARK_SHORT: dict[Benchmark, str] = {
    Benchmark.LARGERDFBENCH: "LRB",
    Benchmark.FEDSHOP_ORIGINAL_0: "FS-O0",
    Benchmark.FEDSHOP_ORIGINAL_9: "FS-O9",
    Benchmark.FEDSHOP_SPECIALIZED_0: "FS-S0",
    Benchmark.FEDSHOP_SPECIALIZED_9: "FS-S9",
    Benchmark.FEDSHOP_PATHS_0: "FS-P0",
    Benchmark.CONTROLLED: "CTL",
}


class Engine(StrEnum):
    """The engines, as fedbench names them. Every engine is Comunica with another source selection."""

    STOCK = "stock"
    FEDUP = "fedup"
    FEDUP_FEDX = "fedup-fedx"
    FEDUP_PATH = "fedup-path"
    SASS_S1 = "sass-s1"
    SASS_S12 = "sass-s12"
    SASS = "sass"
    SASS_NOASK = "sass-noask"
    SASS_FEDX = "sass-fedx"

    @property
    def label(self) -> str:
        return _ENGINE_LABELS[self]


_ENGINE_LABELS: dict[Engine, str] = {
    Engine.STOCK: "Comunica",
    Engine.FEDUP: "FedUP",
    Engine.FEDUP_FEDX: "FedUP (FedX plan)",
    Engine.FEDUP_PATH: "FedUP (path summary)",
    Engine.SASS_S1: "SCOPE stage 1",
    Engine.SASS_S12: "SCOPE stages 1-2",
    Engine.SASS: "SCOPE",
    Engine.SASS_NOASK: "SCOPE without ASK reach",
    Engine.SASS_FEDX: "SCOPE (FedX plan)",
}

# The shape profile of the main comparison: shapes whose targets are the authorities of
# the sources and whose IRI objects are constrained by regular expressions.
MAIN_PROFILE = "authority/iri_regex"
REFERENCE_EXPERIMENT = "reference"


class Outcome(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    # Answered, with nothing to check the answers against: on LargeRDFBench, the queries
    # with a LIMIT and no official results are checked against the number of answers of
    # Comunica, whose own answers are therefore unchecked.
    UNCHECKED = "unchecked"
    TIMEOUT = "timeout"
    OUT_OF_MEMORY = "out-of-memory"
    # An endpoint could not be reached or answered with a server error, or restarting the
    # endpoints before the query failed: a failure of the testbed, not of the engine, which
    # is reported apart from the engine's own errors.
    TESTBED = "testbed"
    ERROR = "error"


Status = Literal["ok", "timeout", "error"]


class QueryRecord(TypedDict):
    query: str
    status: Status
    correct: bool | None
    reference: str | None
    results: int | None
    expected: int | None
    timesMs: list[float]
    firstAnswerMs: list[float]
    planningMs: list[float]
    requests: list[float]
    summaryLoadMs: float | None
    warmupMs: float | None
    peakMemoryBytes: int | None
    assignments: int | None
    patternSources: int | None
    askQueries: int | None
    soundSelection: bool | None
    missingSources: int
    error: str | None


class EngineRecord(TypedDict):
    experiment: str
    engine: Engine
    queries: list[QueryRecord]


class ResultFile(TypedDict):
    benchmark: str
    run: str
    complete: bool
    repetitions: int
    timeoutSeconds: int
    heapMb: int | None
    comunica: str
    shexToSummary: str
    node: str
    engines: list[EngineRecord]


class Construction(TypedDict):
    sources: int
    fedupSummaryQuads: int
    fedupSummaryBytes: int
    fedupBuildMs: int
    fedupBuildMaxMs: int
    shapeSources: int
    shapeGenerationSeconds: float
    shapeVerificationSeconds: float
    askReachMs: int | None
    lcgBuildMs: int
    lcgs: int
    regions: int
    identifiers: int
