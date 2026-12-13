"""The tables and figures of the paper, computed from `results/` and written to `artifacts/`.

Each LaTeX table fills a template of `templates/`, which holds its caption, label and
layout, so that the wording of the paper is edited there and every number here."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .datasets import BENCHMARKS, benchmark_frame, engine_frame, load_construction, load_result_file, profiles_of
from .stats import (
    FAMILY_ALPHA,
    TESTS,
    Metric,
    geometric_mean,
    outcome_table,
    paired_values,
    run_tests,
    selection_differences,
)
from .types import MAIN_PROFILE, Benchmark, Engine

ARTIFACTS = Path("artifacts")
TEMPLATES = Path("templates")
MAIN_ENGINES: tuple[Engine, ...] = (Engine.STOCK, Engine.FEDUP, Engine.SASS)


class _LatexTemplate(Template):
    # "@" so that LaTeX's "$" and "%" stay untouched in the template files.
    delimiter = "@"


def render(name: str, **values: str) -> str:
    return _LatexTemplate((TEMPLATES / f"{name}.tex").read_text()).substitute(**values)


def fmt(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    return f"{value:,.{digits}f}"


def fmt_p(p: float) -> str:
    if math.isnan(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


# ---------------------------------------------------------------- outcomes


def outcomes() -> pd.DataFrame:
    """Per benchmark, how the queries of Comunica, FedUP and SASS ended, and their time and
    requests on the queries all three answered correctly."""
    tables = []
    for benchmark in BENCHMARKS:
        frame = benchmark_frame(benchmark)
        table = outcome_table(frame, [(e, MAIN_PROFILE) for e in MAIN_ENGINES])
        table.insert(0, "Benchmark", benchmark.label)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def outcomes_latex(table: pd.DataFrame) -> str:
    lines = []
    for benchmark, rows in table.groupby("Benchmark", sort=False):
        first = True
        for _, row in rows.iterrows():
            failures = int(row["OOM"]) + int(row["Errors"])
            cells = [
                rf"\multirow{{3}}{{*}}{{{_benchmark_cell(str(benchmark))}}}" if first else "",
                str(row["Engine"]),
                str(int(row["Correct"])),
                str(int(row["Incorrect"])),
                str(int(row["Timeouts"])),
                str(failures),
                str(int(row["Testbed"])),
                fmt(float(row["Geomean (s)"])),
                fmt(float(row["Requests"]), 0),
            ]
            lines.append("    " + " & ".join(cells) + r" \\")
            first = False
        lines.append(r"    \midrule")
    lines[-1] = r"    \bottomrule"
    return render("table_outcomes", rows="\n".join(lines))


def _benchmark_cell(label: str) -> str:
    return label.replace("FedShop ", "FedShop ").replace(", batch ", " b")


# ---------------------------------------------------------------- significance


def significance() -> pd.DataFrame:
    return run_tests(TESTS)


def significance_latex(table: pd.DataFrame) -> str:
    lines = []
    wanted = table[(table["A"] == Engine.FEDUP) & (table["B"] == Engine.SASS)]
    for benchmark in BENCHMARKS:
        rows = wanted[wanted["Benchmark"] == benchmark]
        time = rows[rows["Metric"] == Metric.TIME.label].iloc[0]
        evaluation = rows[rows["Metric"] == Metric.EVALUATION.label].iloc[0]
        stock = table[
            (table["Benchmark"] == benchmark)
            & (table["A"] == Engine.STOCK)
            & (table["B"] == Engine.SASS)
            & (table["Metric"] == Metric.TIME.label)
        ].iloc[0]
        cells = [
            benchmark.short,
            str(int(time["Queries"])),
            _ratio_cell(time),
            _ratio_cell(evaluation),
            str(int(stock["Queries"])),
            _ratio_cell(stock),
        ]
        lines.append("    " + " & ".join(cells) + r" \\")
    return render("table_significance", rows="\n".join(lines), tests=str(len(table)), alpha=f"{FAMILY_ALPHA:g}")


def _ratio_cell(row: pd.Series) -> str:
    ratio = f"{row['Ratio B/A']:.2f} [{row['CI low']:.2f}, {row['CI high']:.2f}]"
    p = fmt_p(float(row["p (Holm)"]))
    mark = r"$^{*}$" if bool(row["Significant"]) else ""
    return f"{ratio}{mark} & {p}"


# ---------------------------------------------------------------- selection


def selection() -> dict[Benchmark, pd.DataFrame]:
    """Per benchmark, the queries on which SASS and FedUP select different sources."""
    result = {}
    for benchmark in BENCHMARKS:
        frame = benchmark_frame(benchmark)
        result[benchmark] = selection_differences(engine_frame(frame, Engine.FEDUP), engine_frame(frame, Engine.SASS))
    return result


def ablation() -> pd.DataFrame:
    """LargeRDFBench, every shape profile and SASS variant: the correct answers, the
    assignments where they differ from FedUP's, and the time on the queries that the
    variant and FedUP both answered correctly."""
    frame = benchmark_frame(Benchmark.LARGERDFBENCH)
    fedup = engine_frame(frame, Engine.FEDUP)
    fedup_fedx = engine_frame(frame, Engine.FEDUP_FEDX)
    rows = []
    for profile in profiles_of(frame):
        for engine in (Engine.SASS_S1, Engine.SASS_S12, Engine.SASS, Engine.SASS_NOASK, Engine.SASS_FEDX):
            rows_engine = engine_frame(frame, engine, profile)
            baseline = fedup_fedx if engine is Engine.SASS_FEDX else fedup
            differences = selection_differences(baseline, rows_engine)
            fewer = differences[differences["B assignments"] < differences["A assignments"]]["Query"].tolist()
            more = differences[differences["B assignments"] > differences["A assignments"]]["Query"].tolist()
            va, vb = paired_values(baseline, rows_engine, Metric.TIME)
            rows.append(
                {
                    "Profile": profile.removeprefix("authority/"),
                    "Engine": engine.label,
                    "Correct": int(rows_engine["Correct"].sum()),
                    "Fewer assignments": ", ".join(fewer),
                    "More assignments": ", ".join(more),
                    "Time ratio": geometric_mean(vb / va) if len(va) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- construction


def construction() -> pd.DataFrame:
    rows = []
    for benchmark, c in load_construction().items():
        rows.append(
            {
                "Benchmark": benchmark.label,
                "Sources": c["sources"],
                "FedUP quads": c["fedupSummaryQuads"],
                "FedUP build (s)": c["fedupBuildMs"] / 1000,
                "Shapes generation (s)": c["shapeGenerationSeconds"],
                "LCGs": c["lcgs"],
                "Regions": c["regions"],
                "ASK reach (s)": (c["askReachMs"] or 0) / 1000,
                "LCG build (s)": c["lcgBuildMs"] / 1000,
            }
        )
    order = {b.label: i for i, b in enumerate(BENCHMARKS)}
    return pd.DataFrame(rows).sort_values("Benchmark", key=lambda s: s.map(order)).reset_index(drop=True)


def construction_latex(table: pd.DataFrame) -> str:
    lines = []
    for _, row in table.iterrows():
        cells = [
            _benchmark_cell(str(row["Benchmark"])),
            str(int(row["Sources"])),
            f"{int(row['FedUP quads']):,}",
            fmt(float(row["FedUP build (s)"]), 0),
            fmt(float(row["Shapes generation (s)"]), 0),
            f"{int(row['LCGs']):,}",
            str(int(row["Regions"])),
            fmt(float(row["ASK reach (s)"]), 0),
            fmt(float(row["LCG build (s)"]), 1),
        ]
        lines.append("    " + " & ".join(cells) + r" \\")
    return render("table_construction", rows="\n".join(lines))


# ---------------------------------------------------------------- settings


def settings() -> pd.DataFrame:
    rows = []
    for benchmark in BENCHMARKS:
        data = load_result_file(benchmark)
        rows.append(
            {
                "Benchmark": benchmark.label,
                "Run": data["run"],
                "Complete": data["complete"],
                "Repetitions": data["repetitions"],
                "Timeout (s)": data["timeoutSeconds"],
                "Heap (MB)": data["heapMb"],
                "Comunica": data["comunica"][:7],
                "shex-to-summary": data["shexToSummary"][:7],
                "Node.js": data["node"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure


def ratio_figure(benchmarks: Sequence[Benchmark] = BENCHMARKS) -> Figure:
    """Per benchmark, the per-query ratio of SASS's time over FedUP's, with and without
    the source selection, on the queries both answered correctly (log scale)."""
    fig = Figure(figsize=(4.8, 2.1), layout="constrained")
    ax = fig.add_subplot()
    colors = {Metric.TIME: "#2a6fdb", Metric.EVALUATION: "#e07a1f"}
    offsets = {Metric.TIME: -0.17, Metric.EVALUATION: 0.17}
    rng = np.random.default_rng(0)
    for i, benchmark in enumerate(benchmarks):
        frame = benchmark_frame(benchmark)
        a, b = engine_frame(frame, Engine.FEDUP), engine_frame(frame, Engine.SASS)
        for metric in (Metric.TIME, Metric.EVALUATION):
            va, vb = paired_values(a, b, metric)
            ratios = (vb / va).to_numpy()
            x = i + offsets[metric] + rng.uniform(-0.07, 0.07, ratios.size)
            ax.scatter(x, ratios, s=9, alpha=0.55, color=colors[metric], linewidths=0)
            ax.hlines(geometric_mean(pd.Series(ratios)), i + offsets[metric] - 0.13, i + offsets[metric] + 0.13,
                      color="black", linewidth=1.6)
    ax.axhline(1.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_yscale("log")
    ax.set_xticks(range(len(benchmarks)), [b.short for b in benchmarks])
    ax.set_ylabel("SASS / FedUP")
    ax.scatter([], [], color=colors[Metric.TIME], s=12, label="execution time")
    ax.scatter([], [], color=colors[Metric.EVALUATION], s=12, label="without source selection")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax.grid(axis="y", which="major", color="#dddddd", linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return fig


def write_artifacts(directory: Path = ARTIFACTS) -> list[Path]:
    """Every table (.tex and .md) and figure (.pdf and .svg) of the paper."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def write(name: str, content: str) -> None:
        path = directory / name
        path.write_text(content)
        written.append(path)

    outcome = outcomes()
    write("table_outcomes.tex", outcomes_latex(outcome))
    write("table_outcomes.md", outcome.to_markdown(index=False, floatfmt=".3f"))
    tests = significance()
    write("table_significance.tex", significance_latex(tests))
    write("table_significance.md", tests.to_markdown(index=False, floatfmt=".4g"))
    built = construction()
    write("table_construction.tex", construction_latex(built))
    write("table_construction.md", built.to_markdown(index=False, floatfmt=".1f"))
    write("table_ablation.md", ablation().to_markdown(index=False, floatfmt=".3f"))
    write("table_settings.md", settings().to_markdown(index=False))
    differences = "\n\n".join(
        f"## {b.label}\n\n" + (t.to_markdown(index=False) if len(t) else "No difference.") for b, t in selection().items()
    )
    write("selection_differences.md", differences + "\n")
    fig = ratio_figure()
    for extension in ("pdf", "svg"):
        path = directory / f"ratios.{extension}"
        fig.savefig(path, format=extension, metadata={"CreationDate": None} if extension == "pdf" else {"Date": None})
        written.append(path)
    return written
