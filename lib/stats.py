"""Paired comparisons of two engines over the queries of a benchmark.

The unit of analysis is the query: each engine runs each query several times (5 on
FedShop, 10 on LargeRDFBench), and a query contributes the mean of its runs. Two engines
are compared on the queries both answered correctly, since the time of a timeout or of a
failure is not a measure of the engine, and the time of an incorrect answer is not
comparable to the time of a correct one. How many queries each engine answers is
compared separately, with an exact McNemar test on the queries only one of them answers.

Times and request counts are compared by their ratio, B over A, per query:
- the Wilcoxon signed-rank test on the log-ratios tests whether one engine is
  systematically faster (or sends fewer requests), without assuming that the ratios are
  normally distributed, which they are not (a few queries dominate);
- the geometric mean of the ratios estimates how much, with a 95% bootstrap confidence
  interval over the queries;
- the matched-pairs rank-biserial correlation is the effect size of the test, from -1
  (B always lower) to 1 (B always higher).

Every test of the evaluation is listed in `TESTS`, and their p-values are corrected
together with Holm's method, which keeps the probability of any false positive among
them at `FAMILY_ALPHA` and is uniformly more powerful than Bonferroni's.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

from .datasets import BENCHMARKS, benchmark_frame, engine_frame
from .types import MAIN_PROFILE, Benchmark, Engine, Outcome

FAMILY_ALPHA = 0.05
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


class Metric(StrEnum):
    TIME = "time"
    EVALUATION = "evaluation"
    PLANNING = "planning"
    REQUESTS = "requests"

    @property
    def column(self) -> str:
        return _METRIC_COLUMNS[self]

    @property
    def label(self) -> str:
        return _METRIC_LABELS[self]


_METRIC_COLUMNS: dict[Metric, str] = {
    Metric.TIME: "MeanMs",
    Metric.EVALUATION: "EvaluationMs",
    Metric.PLANNING: "PlanningMs",
    Metric.REQUESTS: "Requests",
}
_METRIC_LABELS: dict[Metric, str] = {
    Metric.TIME: "execution time",
    Metric.EVALUATION: "execution time without source selection",
    Metric.PLANNING: "source selection time",
    Metric.REQUESTS: "requests",
}


@dataclass(frozen=True)
class Comparison:
    """Engine B against engine A on the queries both answered correctly; ratios are B over A."""

    queries: int
    lower: int
    higher: int
    ties: int
    geometric_mean_ratio: float
    ci_low: float
    ci_high: float
    p_value: float
    effect_size: float


def paired_values(a: pd.DataFrame, b: pd.DataFrame, metric: Metric) -> tuple[pd.Series, pd.Series]:
    """The values of the metric of both engines, on the queries both answered correctly."""
    common = a.index[a["Correct"]].intersection(b.index[b["Correct"]])
    return a.loc[common, metric.column].astype(float), b.loc[common, metric.column].astype(float)


def rank_biserial(log_ratios: np.ndarray) -> float:
    """The matched-pairs rank-biserial correlation of the log-ratios: the share of the rank
    sum of the positive differences minus that of the negative ones, ties left out."""
    nonzero = log_ratios[log_ratios != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = pd.Series(np.abs(nonzero)).rank().to_numpy()
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def bootstrap_geometric_mean(log_ratios: np.ndarray, clusters: Sequence[str] | None = None) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of the geometric mean ratio. Without clusters, it resamples the queries;
    with clusters, it resamples whole clusters, as the instances of a FedShop template share their plan and are
    not independent."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    if clusters is None or len(set(clusters)) == len(clusters):
        samples = rng.choice(log_ratios, size=(BOOTSTRAP_RESAMPLES, log_ratios.size), replace=True)
        means = samples.mean(axis=1)
    else:
        names = sorted(set(clusters))
        sums = np.array([log_ratios[[c == name for c in clusters]].sum() for name in names])
        sizes = np.array([sum(c == name for c in clusters) for name in names])
        drawn = rng.integers(0, len(names), size=(BOOTSTRAP_RESAMPLES, len(names)))
        means = sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    return math.exp(float(np.quantile(means, 0.025))), math.exp(float(np.quantile(means, 0.975)))


def _test_units(log_ratios: np.ndarray, clusters: Sequence[str]) -> np.ndarray:
    """The units of the signed-rank test: the queries, or, when queries share a template, the mean log-ratio of each
    template, as the instances of a FedShop template are not independent."""
    names = sorted(set(clusters))
    if len(names) == len(clusters):
        return log_ratios
    return np.array([log_ratios[[c == name for c in clusters]].mean() for name in names])


def template(query: str) -> str:
    """The template of a FedShop query instance (q01-3 is an instance of q01); any other query is its own."""
    return query.split("-")[0] if re.fullmatch(r"q\d+-\d+", query) else query


def compare(a: pd.DataFrame, b: pd.DataFrame, metric: Metric) -> Comparison:
    """Engine B against engine A on a metric (see the module documentation)."""
    va, vb = paired_values(a, b, metric)
    log_ratios = np.log(vb.to_numpy() / va.to_numpy())
    n = int(log_ratios.size)
    if n == 0:
        nan = float("nan")
        return Comparison(0, 0, 0, 0, nan, nan, nan, nan, nan)
    templates = [template(str(q)) for q in va.index]
    lower = int((log_ratios < 0).sum())
    higher = int((log_ratios > 0).sum())
    ties = n - lower - higher
    if lower + higher == 0:
        p_value = 1.0
    else:
        # Pratt's method ranks the ties with the other differences before dropping them,
        # which is the recommended treatment when many differences are zero, as for the
        # request counts of two engines that select the same sources.
        p_value = float(wilcoxon(_test_units(log_ratios, templates), zero_method="pratt").pvalue)
    low, high = bootstrap_geometric_mean(log_ratios, templates)
    return Comparison(
        queries=n,
        lower=lower,
        higher=higher,
        ties=ties,
        geometric_mean_ratio=math.exp(float(log_ratios.mean())),
        ci_low=low,
        ci_high=high,
        p_value=p_value,
        effect_size=rank_biserial(log_ratios),
    )


@dataclass(frozen=True)
class Coverage:
    """How many queries engines A and B answer correctly, and the exact McNemar test on the
    queries only one of them answers correctly."""

    queries: int
    a_correct: int
    b_correct: int
    only_a: int
    only_b: int
    p_value: float


def coverage(a: pd.DataFrame, b: pd.DataFrame) -> Coverage:
    queries = a.index.intersection(b.index)
    ca, cb = a.loc[queries, "Correct"].astype(bool), b.loc[queries, "Correct"].astype(bool)
    only_a, only_b = int((ca & ~cb).sum()), int((cb & ~ca).sum())
    discordant = only_a + only_b
    p_value = 1.0 if discordant == 0 else float(binomtest(only_b, discordant, 0.5).pvalue)
    return Coverage(len(queries), int(ca.sum()), int(cb.sum()), only_a, only_b, p_value)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the order of `p_values` (NaN stays NaN)."""
    indexed = [(p, i) for i, p in enumerate(p_values) if not math.isnan(p)]
    indexed.sort()
    m = len(indexed)
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    for rank, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def runs_test(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Mann-Whitney U test between the runs of two engines on one query, for the controlled federation,
    whose few queries are compared one by one rather than across queries."""
    return float(mannwhitneyu(list(a), list(b), alternative="two-sided").pvalue)


@dataclass(frozen=True)
class Test:
    """One comparison of the evaluation: engine B against engine A on a benchmark."""

    benchmark: Benchmark
    a: Engine
    b: Engine
    metric: Metric | None  # None: the McNemar test on the queries answered correctly
    profile_a: str = MAIN_PROFILE
    profile_b: str = MAIN_PROFILE


def _main_tests() -> list[Test]:
    """The tests of the paper. The number of requests is not tested: two engines that select
    the same sources send different numbers of requests from one run to the next, as
    Comunica adapts its joins to the order in which the answers arrive, so the selection is
    compared by its deterministic counters instead (see `selection_differences`)."""
    tests: list[Test] = []
    for benchmark in BENCHMARKS:
        for metric in (Metric.TIME, Metric.EVALUATION, None):
            tests.append(Test(benchmark, Engine.FEDUP, Engine.SASS, metric))
        tests.append(Test(benchmark, Engine.STOCK, Engine.SASS, Metric.TIME))
    # The ablations, on LargeRDFBench, the one benchmark that ran every SCOPE variant.
    lrb = Benchmark.LARGERDFBENCH
    tests.append(Test(lrb, Engine.SASS_NOASK, Engine.SASS, Metric.TIME))
    tests.append(Test(lrb, Engine.FEDUP_FEDX, Engine.SASS_FEDX, Metric.TIME))
    # The path profile of specialized FedShop, against Comunica and against FedUP with a summary by path.
    paths = Benchmark.FEDSHOP_PATHS_0
    tests.append(Test(paths, Engine.STOCK, Engine.SASS, Metric.TIME))
    tests.append(Test(paths, Engine.FEDUP_PATH, Engine.SASS, Metric.TIME))
    return tests


TESTS: tuple[Test, ...] = tuple(_main_tests())


def run_tests(tests: Sequence[Test] = TESTS) -> pd.DataFrame:
    """Every test, with its Holm-adjusted p-value over the whole family."""
    frames = {benchmark: benchmark_frame(benchmark) for benchmark in {t.benchmark for t in tests}}
    rows = []
    for test in tests:
        frame = frames[test.benchmark]
        a = engine_frame(frame, test.a, test.profile_a)
        b = engine_frame(frame, test.b, test.profile_b)
        if test.metric is None:
            c = coverage(a, b)
            rows.append(
                {
                    "Benchmark": test.benchmark,
                    "A": test.a,
                    "B": test.b,
                    "Metric": "correct answers",
                    "Queries": c.queries,
                    "A correct": c.a_correct,
                    "B correct": c.b_correct,
                    "Only A": c.only_a,
                    "Only B": c.only_b,
                    "p": c.p_value,
                }
            )
            continue
        r = compare(a, b, test.metric)
        rows.append(
            {
                "Benchmark": test.benchmark,
                "A": test.a,
                "B": test.b,
                "Metric": test.metric.label,
                "Queries": r.queries,
                "B lower": r.lower,
                "B higher": r.higher,
                "Ties": r.ties,
                "Ratio B/A": r.geometric_mean_ratio,
                "CI low": r.ci_low,
                "CI high": r.ci_high,
                "Effect size": r.effect_size,
                "p": r.p_value,
            }
        )
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(list(table["p"]))
    table["Significant"] = table["p (Holm)"] < FAMILY_ALPHA
    return table


def selection_differences(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """The queries on which engines A and B select different sources, by the (pattern,
    source) pairs and the assignments of their first source selection. Both counters are
    recorded even when the query then times out or fails."""
    queries = a.index.intersection(b.index)
    rows = []
    for query in queries:
        pa, pb = a.loc[query, "PatternSources"], b.loc[query, "PatternSources"]
        sa, sb = a.loc[query, "Assignments"], b.loc[query, "Assignments"]
        if any(pd.isna(v) for v in (pa, pb, sa, sb)):
            continue
        if (pa, sa) != (pb, sb):
            rows.append(
                {
                    "Query": query,
                    "A pairs": int(pa),
                    "B pairs": int(pb),
                    "A assignments": int(sa),
                    "B assignments": int(sb),
                }
            )
    return pd.DataFrame(rows, columns=["Query", "A pairs", "B pairs", "A assignments", "B assignments"])


def outcome_table(frame: pd.DataFrame, engines: Sequence[tuple[Engine, str]]) -> pd.DataFrame:
    """One row per engine: how its queries ended, and its geometric mean time and total
    requests over the queries every listed engine answered correctly."""
    selected = [(engine, engine_frame(frame, engine, profile)) for engine, profile in engines]
    common = None
    for _, rows in selected:
        correct = rows.index[rows["Correct"]]
        common = correct if common is None else common.intersection(correct)
    assert common is not None
    table = []
    for engine, rows in selected:
        counts = rows["Outcome"].value_counts()
        on_common = rows.loc[common]
        table.append(
            {
                "Engine": engine.label,
                "Queries": len(rows),
                "Correct": int(counts.get(Outcome.CORRECT, 0)),
                "Incorrect": int(counts.get(Outcome.INCORRECT, 0)),
                "Unchecked": int(counts.get(Outcome.UNCHECKED, 0)),
                "Timeouts": int(counts.get(Outcome.TIMEOUT, 0)),
                "OOM": int(counts.get(Outcome.OUT_OF_MEMORY, 0)),
                "Errors": int(counts.get(Outcome.ERROR, 0)),
                "Testbed": int(counts.get(Outcome.TESTBED, 0)),
                "Common": len(common),
                "Geomean (s)": geometric_mean(on_common["MeanMs"]) / 1000 if len(common) else float("nan"),
                "Requests": float(on_common["Requests"].sum()),
                "Planning geomean (ms)": geometric_mean(on_common["PlanningMs"].dropna()),
            }
        )
    return pd.DataFrame(table)


def geometric_mean(values: pd.Series) -> float:
    data = values.astype(float).to_numpy()
    if data.size == 0:
        return float("nan")
    return math.exp(float(np.log(data).mean()))


def coefficient_of_variation(frame: pd.DataFrame) -> pd.Series:
    """Per correctly answered query, the standard deviation of its runs over their mean."""
    rows = frame[frame["Correct"] & (frame["Times"].map(len) > 1)]
    return rows["Times"].map(lambda t: float(np.std(t, ddof=1) / np.mean(t)))
