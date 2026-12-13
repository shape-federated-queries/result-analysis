import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from matplotlib.figure import Figure

    from lib.datasets import BENCHMARKS, benchmark_frame, engine_frame, engines_of, profiles_of
    from lib.stats import Metric, compare
    from lib.types import MAIN_PROFILE, Benchmark, Engine

    return (
        BENCHMARKS,
        Benchmark,
        Engine,
        Figure,
        MAIN_PROFILE,
        Metric,
        benchmark_frame,
        compare,
        engine_frame,
        engines_of,
        mo,
        pd,
        profiles_of,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Per query

    Two engines on one benchmark, query by query: the outcome of each, the mean of their
    runs, and the spread of the runs of a chosen query.
    """)
    return


@app.cell
def _(BENCHMARKS, mo):
    benchmark_choice = mo.ui.dropdown({b.label: b for b in BENCHMARKS}, value=BENCHMARKS[0].label, label="Benchmark")
    benchmark_choice
    return (benchmark_choice,)


@app.cell
def _(MAIN_PROFILE, benchmark_choice, benchmark_frame, engines_of, mo, profiles_of):
    frame = benchmark_frame(benchmark_choice.value)
    engine_options = {e.label: e for e in engines_of(frame)}
    a_choice = mo.ui.dropdown(engine_options, value="FedUP", label="Engine A")
    b_choice = mo.ui.dropdown(engine_options, value="SASS", label="Engine B")
    profile_choice = mo.ui.dropdown(profiles_of(frame), value=MAIN_PROFILE, label="Shape profile (SASS)")
    mo.hstack([a_choice, b_choice, profile_choice])
    return a_choice, b_choice, frame, profile_choice


@app.cell
def _(Metric, a_choice, b_choice, compare, engine_frame, frame, mo, pd, profile_choice):
    a = engine_frame(frame, a_choice.value, profile_choice.value)
    b = engine_frame(frame, b_choice.value, profile_choice.value)
    joined = pd.DataFrame(
        {
            "A outcome": a["Outcome"].astype(str),
            "B outcome": b["Outcome"].astype(str),
            "A (ms)": a["MeanMs"],
            "B (ms)": b["MeanMs"],
            "B/A": b["MeanMs"] / a["MeanMs"],
            "A selection (ms)": a["PlanningMs"],
            "B selection (ms)": b["PlanningMs"],
            "A assignments": a["Assignments"],
            "B assignments": b["Assignments"],
        }
    )
    result = compare(a, b, Metric.TIME)
    mo.vstack(
        [
            mo.md(
                f"On the {result.queries} queries both answered correctly, the geometric mean of B/A is "
                f"**{result.geometric_mean_ratio:.3f}** (95% CI {result.ci_low:.3f} to {result.ci_high:.3f}), "
                f"B faster on {result.lower}, slower on {result.higher}; Wilcoxon p = {result.p_value:.3g} "
                "(not corrected for the other tests)."
            ),
            joined,
        ]
    )
    return a, b


@app.cell
def _(a, mo):
    query_choice = mo.ui.dropdown(list(a.index), value=a.index[0], label="Query")
    query_choice
    return (query_choice,)


@app.cell
def _(Figure, a, a_choice, b, b_choice, query_choice):
    fig = Figure(figsize=(5, 2.5), layout="constrained")
    ax = fig.add_subplot()
    runs = [a.loc[query_choice.value, "Times"], b.loc[query_choice.value, "Times"]]
    labels = [a_choice.value.label, b_choice.value.label]
    present = [(r, label) for r, label in zip(runs, labels) if len(r) > 0]
    if present:
        ax.boxplot([r for r, _ in present], tick_labels=[label for _, label in present], orientation="horizontal")
    ax.set_xlabel("execution time of each run (ms)")
    fig
    return


if __name__ == "__main__":
    app.run()
