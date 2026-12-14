from lib.report import ask_reach_times


def test_ask_reach_times() -> None:
    table = ask_reach_times().set_index("Query")
    assert len(table) == 20
    selection = table["Selection ms without ASK reach"] - table["Selection ms"]
    # The ASK reach saves most on the source selection, at most on C1, where the selection takes 2.6 s instead of
    # 121.9 s, whereas the time without selection changes little.
    assert selection.idxmax() == "C1"

    def seconds(query: str, column: str) -> float:
        return round(float(table[column].astype(float)[query]) / 1000, 1)

    assert (seconds("C1", "Selection ms"), seconds("C1", "Selection ms without ASK reach")) == (2.6, 121.9)
    assert (seconds("S9", "Selection ms"), seconds("S9", "Selection ms without ASK reach")) == (0.3, 10.2)
    ratio = table["Without selection ms"] / table["Without selection ms without ASK reach"]
    # Without the selection, the time only drops on the two queries where the ASK reach removes assignments.
    assert ratio.round(3).nsmallest(2).to_dict() == {"S9": 0.645, "C5": 0.867}
