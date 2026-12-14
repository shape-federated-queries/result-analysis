from lib.report import controlled


def test_controlled_selection_matches_the_ground_truth() -> None:
    table = controlled().set_index("Query")
    pairs = {q: (int(r["Relevant pairs"]), int(r["FedUP pairs"]), int(r["SCOPE pairs"])) for q, r in table.iterrows()}
    assert pairs == {
        "Q1": (18, 36, 18),
        "Q2": (4, 12, 4),
        "Q3": (3, 36, 3),
        "Q4": (6, 36, 6),
        "Q5": (36, 48, 36),
        "Q6": (18, 24, 24),
        "Q7": (12, 12, 12),
    }
    assignments = {q: (int(r["FedUP assignments"]), int(r["SCOPE assignments"])) for q, r in table.iterrows()}
    assert assignments == {
        "Q1": (12, 6),
        "Q2": (12, 4),
        "Q3": (12, 1),
        "Q4": (144, 4),
        "Q5": (144, 72),
        "Q6": (12, 12),
        "Q7": (12, 12),
    }
    assert bool(table["All correct"].all())


def test_controlled_characteristic_sets() -> None:
    table = controlled().set_index("Query")
    assert {q: int(r["Char. sets pairs"]) for q, r in table.iterrows()} == {
        "Q1": 18,
        "Q2": 12,
        "Q3": 18,
        "Q4": 36,
        "Q5": 36,
        "Q6": 24,
        "Q7": 12,
    }


def test_controlled_ask_stars() -> None:
    table = controlled().set_index("Query")
    assert {q: (int(r["ASK pairs"]), int(r["ASK requests"])) for q, r in table.iterrows()} == {
        "Q1": (18, 12),
        "Q2": (4, 12),
        "Q3": (3, 12),
        "Q4": (6, 24),
        "Q5": (36, 24),
        "Q6": (24, 24),
        "Q7": (12, 12),
    }
    assert {q: int(r["ASK pairs"]) for q, r in table.iterrows()} == {
        q: int(r["SCOPE pairs"]) for q, r in table.iterrows()
    }
