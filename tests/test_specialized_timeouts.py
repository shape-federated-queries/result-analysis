"""The assignment blow-up behind the timeouts of specialized FedShop, quoted in the paper."""

from lib.report import specialized_timeouts


def test_specialized_timeouts() -> None:
    table = specialized_timeouts()
    assert len(table) == 26
    assert int(table["Original assignments"].max()) == 13
    finished = table["Specialized assignments"].dropna()
    assert len(finished) == 20
    assert (int(finished.min()), int(finished.max())) == (4096, 1048576)
