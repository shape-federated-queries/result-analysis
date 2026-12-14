import pytest

from lib.report import path_targets, path_targets_summary


def test_path_targets_summary_has_the_counts_and_ratios_of_the_paper() -> None:
    summary = path_targets_summary(path_targets())
    counts = {key: value for key, value in summary.items() if isinstance(value, int)}
    assert counts == {
        "queries": 120,
        "sass_correct": 100,
        "sass_incorrect": 0,
        "comunica_correct": 61,
        "fedup_correct": 36,
        "sass_only": 64,
        "selected": 88,
        "fewer_pairs": 58,
        "both_correct": 60,
        "fedup_path_correct": 110,
        "fedup_path_selected": 120,
        "fedup_path_fewer_pairs_sass": 0,
        "fedup_path_fewer_pairs_fedup": 60,
        "fedup_path_fewer_assignments_sass": 0,
        "fedup_path_fewer_assignments_fedup": 70,
        "fedup_path_both_correct": 100,
    }
    assert summary["pairs_gmean"] == pytest.approx(1.7965, abs=1e-4)
    assert summary["pairs_max"] == pytest.approx(6.6818, abs=1e-4)
    assert summary["assignments_gmean"] == pytest.approx(150.755, abs=1e-3)
    assert summary["assignments_max"] == 262144.0
    assert summary["time_gmean"] == pytest.approx(0.14447, abs=1e-5)
    assert summary["time_p"] == pytest.approx(2.436e-10, rel=1e-3)
    assert summary["fedup_path_pairs_gmean"] == pytest.approx(0.88124, abs=1e-5)
    assert summary["fedup_path_assignments_gmean"] == pytest.approx(0.33275, abs=1e-5)
    assert summary["fedup_path_time_gmean"] == pytest.approx(1.40253, abs=1e-5)
    assert summary["fedup_path_time_p"] == pytest.approx(3.794e-11, rel=1e-3)


def test_scope_errors_only_on_q02_and_q05_where_its_plans_overload_the_endpoints() -> None:
    table = path_targets()
    failed = table[table["SCOPE outcome"] != "correct"]
    assert sorted(set(failed.index.str.split("-").str[0])) == ["q02", "q05"]
    q02 = table.loc[table.index.str.startswith("q02")]
    assert q02["FedUP path outcome"].tolist() == ["correct"] * 10
    assert q02["FedUP path assignments"].astype(int).tolist() == [1, 2, 1, 1, 1, 1, 1, 1, 1, 1]
    assert q02["SCOPE assignments"].astype(int).tolist() == [64, 320, 64, 64, 64, 64, 64, 64, 256, 64]
