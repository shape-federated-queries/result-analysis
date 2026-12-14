"""The source selection time of each SCOPE stage on LargeRDFBench, quoted in the paper."""

from lib.report import selection_stages


def test_selection_stages() -> None:
    table = selection_stages()
    assert table["Engine"].tolist() == [
        "FedUP",
        "SCOPE stage 1",
        "SCOPE stages 1-2",
        "SCOPE",
        "SCOPE without ASK reach",
    ]
    assert table["Queries"].tolist() == [20] * 5
    assert [round(v, 1) for v in table["Selection (ms)"]] == [26.8, 32.9, 49.0, 60.5, 385.1]
