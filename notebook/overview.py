import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from lib import report
    from lib.stats import FAMILY_ALPHA, TESTS

    return FAMILY_ALPHA, TESTS, mo, report


@app.cell
def _(mo):
    mo.md(r"""
    # SASS against FedUP and Comunica

    Shape-Aware Source Selection (SASS) compared with FedUP and with Comunica's own source
    selection on LargeRDFBench and on FedShop (original and specialized, batches 0 and 9),
    with the shape profile `authority/iri_regex`. Every engine is Comunica with another
    source selection, run on the Virtual Wall against the same endpoints.

    A query contributes the mean of its runs. Two engines are compared on the queries both
    answered correctly, by the per-query ratio of their times, with the Wilcoxon
    signed-rank test and Holm's correction over every test of the evaluation (see
    `lib/stats.py` and the README).
    """)
    return


@app.cell
def _(mo, report):
    mo.vstack([mo.md("## Runs"), report.settings()])
    return


@app.cell
def _(mo, report):
    outcomes = report.outcomes()
    mo.vstack(
        [
            mo.md(
                "## Outcomes\n\nThe time (geometric mean) and the requests (total) are over the "
                "queries that the three engines answered correctly (`Common`). `Testbed` counts the "
                "queries interrupted by an endpoint that could not be reached or answered with a "
                "server error."
            ),
            outcomes,
        ]
    )
    return (outcomes,)


@app.cell
def _(FAMILY_ALPHA, TESTS, mo, report):
    tests = report.significance()
    mo.vstack(
        [
            mo.md(
                f"## Significance\n\n{len(TESTS)} tests, Holm-corrected at α = {FAMILY_ALPHA}. "
                "Ratios are B over A: below 1, B is faster. The effect size is the matched-pairs "
                "rank-biserial correlation."
            ),
            tests,
        ]
    )
    return (tests,)


@app.cell
def _(mo, report):
    differences = report.selection()
    mo.vstack(
        [mo.md("## Queries on which SASS and FedUP select other sources")]
        + [
            mo.vstack([mo.md(f"### {benchmark.label}"), table if len(table) else mo.md("No difference.")])
            for benchmark, table in differences.items()
        ]
    )
    return


@app.cell
def _(mo, report):
    mo.vstack([mo.md("## Per-query ratio of SASS over FedUP"), report.ratio_figure()])
    return


@app.cell
def _(mo, report):
    mo.vstack([mo.md("## Cost of the summaries"), report.construction()])
    return


@app.cell
def _(mo):
    write_button = mo.ui.run_button(label="Write the artifacts to artifacts/", full_width=True)
    write_button
    return (write_button,)


@app.cell
def _(mo, report, write_button):
    import os

    # A static page cannot write files (`make export` sets STATIC_EXPORT).
    _written = []
    if write_button.value and os.environ.get("STATIC_EXPORT") != "1":
        _written = report.write_artifacts()
    mo.md(f"Wrote {len(_written)} files to `artifacts/`." if _written else "")
    return


if __name__ == "__main__":
    import sys

    if "--artifacts" in sys.argv:
        from lib.report import write_artifacts

        for path in write_artifacts():
            print(path)
    else:
        app.run()
