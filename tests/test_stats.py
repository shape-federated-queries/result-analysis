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
