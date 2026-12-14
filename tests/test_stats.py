"""Unit tests for the paired comparisons of lib.stats."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lib.stats import (
    Metric,
    bootstrap_geometric_mean,
    compare,
    coverage,
    holm,
    rank_biserial,
    selection_differences,
)


def _frame(times: list[float], correct: list[bool], queries: list[str] | None = None) -> pd.DataFrame:
    """A minimal engine frame: only the columns that compare() and coverage() read."""
    index = queries or [f"q{i}" for i in range(len(times))]
    return pd.DataFrame({"MeanMs": times, "Correct": correct}, index=pd.Index(index, name="Query"))


def test_holm_adjusts_in_step_down_order() -> None:
    # Sorted 0.01, 0.02, 0.04 with m = 3: 0.03, max(0.03, 0.04) = 0.04, max(0.04, 0.04) = 0.04.
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_caps_at_one_and_keeps_nan() -> None:
    adjusted = holm([0.6, float("nan"), 0.5])
    assert adjusted[0] == 1.0
    assert math.isnan(adjusted[1])
    assert adjusted[2] == 1.0


def test_rank_biserial_is_one_when_every_difference_is_positive() -> None:
    assert rank_biserial(np.array([0.1, 0.2, 0.3])) == 1.0


def test_rank_biserial_ignores_ties() -> None:
    # Ranks of |-1|, |2| are 1 and 2: (2 - 1) / 3.
    assert rank_biserial(np.array([0.0, -1.0, 2.0])) == pytest.approx(1 / 3)


def test_rank_biserial_of_only_ties_is_zero() -> None:
    assert rank_biserial(np.array([0.0, 0.0])) == 0.0


def test_bootstrap_of_a_constant_ratio_is_that_ratio() -> None:
    low, high = bootstrap_geometric_mean(np.log(np.full(10, 2.0)))
    assert low == pytest.approx(2.0)
    assert high == pytest.approx(2.0)


def test_compare_counts_and_ratio_on_common_correct_queries() -> None:
    a = _frame([100.0, 100.0, 100.0, 100.0], [True, True, True, False])
    b = _frame([200.0, 50.0, 100.0, 1.0], [True, True, True, True])
    result = compare(a, b, Metric.TIME)
    # q3 is left out, since A did not answer it correctly.
    assert result.queries == 3
    assert result.lower == 1
    assert result.higher == 1
    assert result.ties == 1
    # Geometric mean of 2, 0.5 and 1.
    assert result.geometric_mean_ratio == pytest.approx(1.0)


def test_compare_reports_a_consistent_slowdown_as_significant() -> None:
    a = _frame([100.0 + i for i in range(20)], [True] * 20)
    b = _frame([200.0 + 3 * i for i in range(20)], [True] * 20)
    result = compare(a, b, Metric.TIME)
    assert result.p_value < 0.001
    assert result.effect_size == 1.0
    assert result.geometric_mean_ratio > 1.9


def test_compare_of_identical_engines_is_one_without_difference() -> None:
    a = _frame([100.0, 250.0, 30.0], [True] * 3)
    result = compare(a, a.copy(), Metric.TIME)
    assert result.p_value == 1.0
    assert result.ties == 3
    assert result.geometric_mean_ratio == 1.0


def test_compare_without_common_query_is_nan() -> None:
    result = compare(_frame([1.0], [False]), _frame([1.0], [True]), Metric.TIME)
    assert result.queries == 0
    assert math.isnan(result.p_value)


def test_coverage_counts_discordant_queries() -> None:
    a = _frame([1.0] * 4, [True, True, False, False])
    b = _frame([1.0] * 4, [True, False, True, True])
    result = coverage(a, b)
    assert (result.a_correct, result.b_correct, result.only_a, result.only_b) == (2, 3, 1, 2)
    # Exact two-sided binomial test of 2 out of 3 discordant queries.
    assert result.p_value == pytest.approx(1.0)


def test_coverage_without_discordant_query_is_one() -> None:
    a = _frame([1.0, 1.0], [True, False])
    assert coverage(a, a.copy()).p_value == 1.0


def test_selection_differences_lists_queries_with_other_sources() -> None:
    index = pd.Index(["S1", "S9", "S10"], name="Query")
    a = pd.DataFrame({"PatternSources": [4, 9, None], "Assignments": [3, 8, None]}, index=index)
    b = pd.DataFrame({"PatternSources": [4, 4, 5], "Assignments": [3, 3, 2]}, index=index)
    table = selection_differences(a, b)
    assert table.to_dict("records") == [
        {"Query": "S9", "A pairs": 9, "B pairs": 4, "A assignments": 8, "B assignments": 3}
    ]


def test_template_of_a_query() -> None:
    from lib.stats import template

    assert [template(q) for q in ["q01-3", "q12-0", "S9", "C10", "Q1"]] == ["q01", "q12", "S9", "C10", "Q1"]


def test_bootstrap_resamples_whole_clusters() -> None:
    # Two clusters of 10 queries with ratios 2 and 8: resampling clusters only ever averages the two cluster means,
    # so the interval spans from the bootstrap draws of [2, 2] to those of [8, 8], 2 and 8.
    ratios = np.log(np.array([2.0] * 10 + [8.0] * 10))
    clusters = ["a"] * 10 + ["b"] * 10
    low, high = bootstrap_geometric_mean(ratios, clusters)
    assert (round(low, 6), round(high, 6)) == (2.0, 8.0)


def test_signed_rank_units_are_templates_when_queries_share_one() -> None:
    from lib.stats import _test_units

    logs = np.array([1.0, 3.0, -2.0, 4.0])
    assert _test_units(logs, ["a", "b", "c", "d"]).tolist() == [1.0, 3.0, -2.0, 4.0]
    assert _test_units(logs, ["q01", "q01", "q02", "q02"]).tolist() == [2.0, 1.0]


def test_path_profile_tests_are_in_the_family_on_template_means() -> None:
    from lib.stats import run_tests
    from lib.types import Benchmark, Engine

    table = run_tests()
    assert len(table) == 20
    paths = table[table["Benchmark"] == Benchmark.FEDSHOP_PATHS_0].set_index("A")
    engines = [Engine.STOCK, Engine.FEDUP_PATH]

    def column(name: str, digits: int) -> list[float]:
        return [round(value, digits) for value in paths.loc[engines, name].astype(float).tolist()]

    assert column("Queries", 0) == [60, 100]
    assert column("Ratio B/A", 3) == [0.144, 1.403]
    assert column("CI low", 2) == [0.06, 1.14]
    assert column("CI high", 2) == [0.34, 1.73]
    assert column("p (Holm)", 3) == [0.219, 0.301]
    assert not paths["Significant"].any()
