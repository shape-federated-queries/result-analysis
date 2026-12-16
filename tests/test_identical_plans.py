"""The time without source selection of SCOPE and FedUP on the original FedShop, where they run the same plans."""

from lib.report import identical_plans


def test_identical_plans() -> None:
    table = identical_plans()
    assert table["Benchmark"].tolist() == ["FS-O0", "FS-O9"]
    assert table["Queries"].tolist() == [110, 109]
    assert [round(v, 3) for v in table["Ratio"]] == [0.926, 0.941]
    assert [round(v, 3) for v in table["Spearman"]] == [-0.291, 0.309]
    assert [round(v, 3) for v in table["Ratio top third"]] == [0.856, 0.944]
    assert [round(v, 1) for v in table["Median difference ms"]] == [-11.0, -10.4]
