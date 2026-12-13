import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from lib import report

    return mo, report


@app.cell
def _(mo):
    mo.md(r"""
    # Ablation on LargeRDFBench

    LargeRDFBench is the one benchmark on which every SASS variant ran, for each of the four
    shape profiles:

    - `sass-s1`: the first stage only (FedUP's algorithm over the coarse LCGs);
    - `sass-s12`: the first two stages (the refined LCGs added);
    - `sass`: the three stages (the constraint solver added);
    - `sass-noask`: the three stages over LCGs built without the ASK reach;
    - `sass-fedx`: SASS's selection with FedX's plan, against `fedup-fedx`.

    The assignments are compared with FedUP's (with `fedup-fedx` for `sass-fedx`), and the
    time ratio is the geometric mean of the variant's time over FedUP's on the queries both
    answered correctly.
    """)
    return


@app.cell
def _(report):
    report.ablation()
    return


if __name__ == "__main__":
    app.run()
