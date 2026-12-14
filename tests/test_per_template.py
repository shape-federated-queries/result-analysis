"""The per-template check of the FedShop time ratios, quoted in the paper."""

from lib.report import per_template


def test_per_template() -> None:
    table = per_template()
    assert table["Benchmark"].tolist() == ["FS-O0", "FS-O0", "FS-O9", "FS-O9", "FS-S0", "FS-S0"]
    assert table["Baseline"].tolist() == ["FedUP", "Comunica"] * 3
    assert table["Templates"].tolist() == [11, 11, 11, 7, 4, 3]
    assert [round(v, 2) for v in table["Ratio"]] == [1.23, 0.21, 2.05, 0.07, 1.56, 0.35]
    assert [round(v, 4) for v in table["p"]] == [0.001, 0.002, 0.0186, 0.0156, 0.125, 0.5]
