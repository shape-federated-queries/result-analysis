"""The tables and figures of the paper, computed from `results/` and written to `artifacts/`.

Each LaTeX table fills a template of `templates/`, which holds its caption, label and
layout, so that the wording of the paper is edited there and every number here."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from string import Template
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import spearmanr, wilcoxon

from .datasets import (
    BENCHMARKS,
    benchmark_frame,
    engine_frame,
    load_ask_stars,
    load_characteristic_sets,
    load_construction,
    load_ground_truth,
    load_result_file,
    profiles_of,
)
from .stats import (
    FAMILY_ALPHA,
    TESTS,
    Metric,
    geometric_mean,
    holm,
    outcome_table,
    paired_values,
    run_tests,
    runs_test,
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
    """Per benchmark, how the queries of Comunica, FedUP and SCOPE ended, and their time and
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
    unchecked = int(table["Unchecked"].sum())
    return render("table_outcomes", rows="\n".join(lines), unchecked=str(unchecked))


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
    """Per benchmark, the queries on which SCOPE and FedUP select different sources."""
    result = {}
    for benchmark in BENCHMARKS:
        frame = benchmark_frame(benchmark)
        result[benchmark] = selection_differences(engine_frame(frame, Engine.FEDUP), engine_frame(frame, Engine.SASS))
    return result


def ablation() -> pd.DataFrame:
    """LargeRDFBench, every shape profile and SCOPE variant: the correct answers, the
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


def ask_reach_times() -> pd.DataFrame:
    """LargeRDFBench, per query that SCOPE answers correctly with and without the ASK reach: the time of the source
    selection and the time without it, which show where the ASK reach saves time."""
    frame = benchmark_frame(Benchmark.LARGERDFBENCH)
    sass = engine_frame(frame, Engine.SASS)
    noask = engine_frame(frame, Engine.SASS_NOASK)
    queries = [q for q in sass.index if sass.loc[q, "Correct"] and q in noask.index and noask.loc[q, "Correct"]]
    return pd.DataFrame(
        {
            "Query": queries,
            "Selection ms": [sass.loc[q, "PlanningMs"] for q in queries],
            "Selection ms without ASK reach": [noask.loc[q, "PlanningMs"] for q in queries],
            "Without selection ms": [sass.loc[q, "EvaluationMs"] for q in queries],
            "Without selection ms without ASK reach": [noask.loc[q, "EvaluationMs"] for q in queries],
        }
    )


SELECTION_ENGINES = (Engine.FEDUP, Engine.SASS_S1, Engine.SASS_S12, Engine.SASS, Engine.SASS_NOASK)


def selection_stages() -> pd.DataFrame:
    """LargeRDFBench, main profile: the geometric mean of the source selection time of FedUP
    and of each SCOPE variant, on the queries that all of them answered correctly, so that
    the cost of each stage and of the ASK reach is measured on the same queries."""
    frame = benchmark_frame(Benchmark.LARGERDFBENCH)
    frames = {engine: engine_frame(frame, engine) for engine in SELECTION_ENGINES}
    common = sorted(set.intersection(*(set(f.index[f["Correct"]]) for f in frames.values())))
    return pd.DataFrame(
        [
            {
                "Engine": engine.label,
                "Queries": len(common),
                "Selection (ms)": geometric_mean(frames[engine].loc[common, "PlanningMs"]),
            }
            for engine in SELECTION_ENGINES
        ]
    )


def per_template() -> pd.DataFrame:
    """FedShop, SCOPE over FedUP and over Comunica, with one ratio per query template, the
    geometric mean of the ratios of its instances, as the instances of a template share their
    plan and are not independent: the geometric mean over templates and the Wilcoxon
    signed-rank test on their log-ratios, uncorrected, as a check of the per-query tests."""
    rows = []
    for benchmark in BENCHMARKS:
        if benchmark is Benchmark.LARGERDFBENCH:
            continue
        frame = benchmark_frame(benchmark)
        for baseline in (Engine.FEDUP, Engine.STOCK):
            va, vb = paired_values(engine_frame(frame, baseline), engine_frame(frame, Engine.SASS), Metric.TIME)
            logs = pd.Series(np.log(vb.to_numpy() / va.to_numpy()), index=va.index)
            templates = logs.groupby(logs.index.str.split("-").str[0]).mean()
            rows.append(
                {
                    "Benchmark": benchmark.short,
                    "Baseline": baseline.label,
                    "Templates": len(templates),
                    "Ratio": math.exp(float(templates.mean())),
                    "p": float(wilcoxon(templates).pvalue) if len(templates) > 1 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def identical_plans() -> pd.DataFrame:
    """Original FedShop, where SCOPE and FedUP run the same plans: SCOPE over FedUP on the time without
    source selection, on the queries both answer correctly, and how this ratio follows the extra time
    that SCOPE spends selecting, by the Spearman correlation between that extra time and the log-ratio,
    by the ratio on the third of the queries with the largest extra time, and by the median difference in
    milliseconds, which stays the same across batches when the gap is a fixed offset rather than a speed-up."""
    rows = []
    for benchmark in (Benchmark.FEDSHOP_ORIGINAL_0, Benchmark.FEDSHOP_ORIGINAL_9):
        frame = benchmark_frame(benchmark)
        fedup, scope = engine_frame(frame, Engine.FEDUP), engine_frame(frame, Engine.SASS)
        va, vb = paired_values(fedup, scope, Metric.EVALUATION)
        logs = np.log(vb.to_numpy() / va.to_numpy())
        extra = (scope.loc[va.index, "PlanningMs"] - fedup.loc[va.index, "PlanningMs"]).to_numpy()
        top = extra >= np.quantile(extra, 2 / 3)
        rows.append(
            {
                "Benchmark": benchmark.short,
                "Queries": len(logs),
                "Ratio": math.exp(float(logs.mean())),
                "Spearman": float(spearmanr(extra, logs).statistic),
                "Spearman p": float(spearmanr(extra, logs).pvalue),
                "Ratio top third": math.exp(float(logs[top].mean())),
                "Median difference ms": float(np.median(vb.to_numpy() - va.to_numpy())),
            }
        )
    return pd.DataFrame(rows)


def specialized_timeouts() -> pd.DataFrame:
    """The queries of specialized FedShop batch 0 that Comunica answers correctly but FedUP
    times out on, with the assignments of FedUP on the specialized and on the original batch:
    the four sources of a shop share its authority, so the union of joins multiplies."""
    special = benchmark_frame(Benchmark.FEDSHOP_SPECIALIZED_0)
    original = engine_frame(benchmark_frame(Benchmark.FEDSHOP_ORIGINAL_0), Engine.FEDUP)
    stock = engine_frame(special, Engine.STOCK)
    fedup = engine_frame(special, Engine.FEDUP)
    lost = [q for q in stock.index[stock["Correct"]] if q in fedup.index and fedup.loc[q, "Outcome"] == "timeout"]
    return pd.DataFrame(
        {
            "Query": lost,
            "Original assignments": [original.loc[q, "Assignments"] if q in original.index else None for q in lost],
            "Specialized assignments": [fedup.loc[q, "Assignments"] for q in lost],
        }
    )


def path_targets() -> pd.DataFrame:
    """Per query of specialized FedShop batch 0: the outcome and source selection of SCOPE with path targets, on a
    single machine, of Comunica in the same run, and of FedUP with the summary of the wall run. The selection of an
    engine does not depend on the machine, so the pairs and assignments compare across the two runs; the times only
    within the run."""
    paths = benchmark_frame(Benchmark.FEDSHOP_PATHS_0)
    sass = engine_frame(paths, Engine.SASS)
    stock = engine_frame(paths, Engine.STOCK)
    fedup = engine_frame(benchmark_frame(Benchmark.FEDSHOP_SPECIALIZED_0), Engine.FEDUP)
    # FedUP with the summary by authority and first path segment, in a second run on the same machine, when run.
    fedup_path = engine_frame(paths, Engine.FEDUP_PATH)
    rows = []
    for query in sass.index:
        path_row = fedup_path.loc[query] if query in fedup_path.index else None
        rows.append(
            {
                "Query": query,
                "SCOPE outcome": str(sass.loc[query, "Outcome"]),
                "Comunica outcome": str(stock.loc[query, "Outcome"]),
                "FedUP outcome": str(fedup.loc[query, "Outcome"]),
                "SCOPE pairs": sass.loc[query, "PatternSources"],
                "FedUP pairs": fedup.loc[query, "PatternSources"],
                "SCOPE assignments": sass.loc[query, "Assignments"],
                "FedUP assignments": fedup.loc[query, "Assignments"],
                "SCOPE ms": sass.loc[query, "MeanMs"],
                "Comunica ms": stock.loc[query, "MeanMs"],
                "FedUP path outcome": None if path_row is None else str(path_row["Outcome"]),
                "FedUP path pairs": None if path_row is None else path_row["PatternSources"],
                "FedUP path assignments": None if path_row is None else path_row["Assignments"],
                "FedUP path ms": None if path_row is None else path_row["MeanMs"],
            }
        )
    return pd.DataFrame(rows).set_index("Query")


def path_targets_summary(table: pd.DataFrame) -> dict[str, float | int]:
    """The counts and geometric means that the paper reports on the path targets."""
    selected = table.dropna(subset=["SCOPE pairs", "FedUP pairs", "SCOPE assignments", "FedUP assignments"])
    pairs = selected["FedUP pairs"].astype(float) / selected["SCOPE pairs"].astype(float)
    assignments = selected["FedUP assignments"].astype(float) / selected["SCOPE assignments"].astype(float)
    correct = table["SCOPE outcome"] == "correct"
    both = correct & (table["Comunica outcome"] == "correct")
    times = table.loc[both, "SCOPE ms"].astype(float) / table.loc[both, "Comunica ms"].astype(float)
    return {
        "queries": len(table),
        "sass_correct": int(correct.sum()),
        "sass_incorrect": int((table["SCOPE outcome"] == "incorrect").sum()),
        "comunica_correct": int((table["Comunica outcome"] == "correct").sum()),
        "fedup_correct": int((table["FedUP outcome"] == "correct").sum()),
        "sass_only": int((correct & (table["FedUP outcome"] != "correct")).sum()),
        "selected": len(selected),
        "fewer_pairs": int((pairs > 1).sum()),
        "pairs_gmean": float(np.exp(np.log(pairs).mean())),
        "pairs_max": float(pairs.max()),
        "assignments_gmean": float(np.exp(np.log(assignments).mean())),
        "assignments_max": float(assignments.max()),
        "both_correct": int(both.sum()),
        "time_gmean": float(np.exp(np.log(times).mean())) if len(times) else float("nan"),
        # Over the queries both answer correctly, each a single run: the units of the test are the queries.
        "time_p": float(wilcoxon(np.log(times)).pvalue) if len(times) else float("nan"),
        **_fedup_path_summary(table),
    }


def _fedup_path_summary(table: pd.DataFrame) -> dict[str, float | int]:
    """SCOPE against FedUP with the path summary, when it was run: its correct answers, and the ratios of its pairs
    and assignments over those of SCOPE on the queries both select sources for (a ratio above 1: SCOPE selects fewer),
    and the time of SCOPE over that of FedUP with the path summary on the queries both answer correctly. The two engines
    ran in two runs on the same machine and endpoints, each query once: the units of the test are the queries."""
    if table["FedUP path outcome"].isna().all():
        return {}
    selected = table.dropna(subset=["SCOPE pairs", "FedUP path pairs", "SCOPE assignments", "FedUP path assignments"])
    pairs = selected["FedUP path pairs"].astype(float) / selected["SCOPE pairs"].astype(float)
    assignments = selected["FedUP path assignments"].astype(float) / selected["SCOPE assignments"].astype(float)
    both = (table["SCOPE outcome"] == "correct") & (table["FedUP path outcome"] == "correct")
    times = np.log(table.loc[both, "SCOPE ms"].astype(float) / table.loc[both, "FedUP path ms"].astype(float))
    return {
        "fedup_path_correct": int((table["FedUP path outcome"] == "correct").sum()),
        "fedup_path_selected": len(selected),
        "fedup_path_fewer_pairs_sass": int((pairs > 1).sum()),
        "fedup_path_fewer_pairs_fedup": int((pairs < 1).sum()),
        "fedup_path_pairs_gmean": float(np.exp(np.log(pairs).mean())),
        "fedup_path_assignments_gmean": float(np.exp(np.log(assignments).mean())),
        "fedup_path_fewer_assignments_sass": int((assignments > 1).sum()),
        "fedup_path_fewer_assignments_fedup": int((assignments < 1).sum()),
        "fedup_path_both_correct": int(both.sum()),
        "fedup_path_time_gmean": float(np.exp(times.mean())),
        "fedup_path_time_p": float(wilcoxon(times).pvalue),
    }


def path_targets_templates(table: pd.DataFrame) -> pd.DataFrame:
    """Per template, the instances that each engine answers correctly and the geometric means of the ratios of
    FedUP over SCOPE (pairs and assignments, over the instances with both selections) and of SCOPE over Comunica
    (time, over the instances both answer correctly): a template whose instances agree is one result, not ten."""
    rows = []
    for template, group in table.groupby(table.index.str.split("-").str[0]):
        selected = group.dropna(subset=["SCOPE pairs", "FedUP pairs", "SCOPE assignments", "FedUP assignments"])
        both = group[(group["SCOPE outcome"] == "correct") & (group["Comunica outcome"] == "correct")]

        def gmean(values: pd.Series) -> float:
            return float(np.exp(np.log(values.astype(float)).mean())) if len(values) else float("nan")

        rows.append(
            {
                "Template": template,
                "SCOPE correct": int((group["SCOPE outcome"] == "correct").sum()),
                "Comunica correct": int((group["Comunica outcome"] == "correct").sum()),
                "FedUP correct": int((group["FedUP outcome"] == "correct").sum()),
                "Pairs FedUP / SCOPE": gmean(selected["FedUP pairs"] / selected["SCOPE pairs"]),
                "Assignments FedUP / SCOPE": gmean(selected["FedUP assignments"] / selected["SCOPE assignments"]),
                "Time SCOPE / Comunica": gmean(both["SCOPE ms"] / both["Comunica ms"]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- controlled federation

CONTROLLED_ENGINES: tuple[Engine, ...] = (Engine.FEDUP, Engine.SASS_S1, Engine.SASS_S12, Engine.SASS)
# What each query of the controlled federation exercises, as the comment of its query file states.
CONTROLLED_PURPOSE: dict[str, str] = {
    "Q1": "alternatives",
    "Q2": "values",
    "Q3": "alternatives, values",
    "Q4": "values, join",
    "Q5": "alternatives, join",
    "Q6": "control, OPTIONAL",
    "Q7": "control",
}


def controlled() -> pd.DataFrame:
    """Per query of the controlled federation: its answers, the (pattern, source) pairs that its ground truth
    needs, the pairs and assignments that each engine selects, whether every engine answered correctly, and the
    ratio of the mean time of SCOPE over that of FedUP."""
    benchmark = Benchmark.CONTROLLED
    frame = benchmark_frame(benchmark)
    truth = load_ground_truth(benchmark)
    charsets = load_characteristic_sets(benchmark)
    asks = load_ask_stars(benchmark)
    rows = []
    for query in sorted(truth):
        relevant = truth[query]["relevantSources"]
        row: dict[str, Any] = {
            "Query": query,
            "Exercises": CONTROLLED_PURPOSE[query],
            "Answers": truth[query]["answers"],
            "Relevant pairs": sum(len(sources) for sources in relevant.values()),
            "Char. sets pairs": charsets[query],
            "ASK pairs": asks[query]["pairs"],
            "ASK requests": asks[query]["requests"],
        }
        correct = True
        for engine in (Engine.STOCK, *CONTROLLED_ENGINES):
            record = frame[(frame["Engine"] == engine) & (frame["Query"] == query)].iloc[0]
            correct = correct and bool(record["Correct"])
            if engine is not Engine.STOCK:
                row[f"{engine.label} pairs"] = record["PatternSources"]
                row[f"{engine.label} assignments"] = record["Assignments"]
            row[f"{engine.label} ms"] = record["MeanMs"]
        row["All correct"] = correct
        row["SCOPE / FedUP time"] = row[f"{Engine.SASS.label} ms"] / row[f"{Engine.FEDUP.label} ms"]
        fedup = frame[(frame["Engine"] == Engine.FEDUP) & (frame["Query"] == query)].iloc[0]["Times"]
        sass = frame[(frame["Engine"] == Engine.SASS) & (frame["Query"] == query)].iloc[0]["Times"]
        row["p"] = runs_test(fedup, sass)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(list(table["p"]))
    table["Significant"] = table["p (Holm)"] < FAMILY_ALPHA
    return table


def controlled_latex(table: pd.DataFrame) -> str:
    lines = []
    for _, row in table.iterrows():
        cells = [
            str(row["Query"]),
            str(row["Exercises"]),
            f"{int(row['Answers']):,}",
            str(int(row["Relevant pairs"])),
            str(int(row["Char. sets pairs"])),
            str(int(row["ASK pairs"])),
        ]
        for engine in CONTROLLED_ENGINES:
            cells.append(f"{int(row[f'{engine.label} pairs'])} / {int(row[f'{engine.label} assignments'])}")
        mark = r"$^{*}$" if bool(row["Significant"]) else ""
        cells.append(fmt(float(row["SCOPE / FedUP time"])) + mark)
        lines.append("    " + " & ".join(cells) + r" \\")
    correct = (
        "every engine answered every query correctly"
        if bool(table["All correct"].all())
        else "some answers were incorrect"
    )
    return render("table_controlled", rows="\n".join(lines), correct=correct)


# ---------------------------------------------------------------- construction


def construction() -> pd.DataFrame:
    rows = []
    for benchmark, c in load_construction().items():
        if benchmark not in BENCHMARKS:
            continue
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
    """Per benchmark, the per-query ratio of SCOPE's time over FedUP's, with and without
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
            ax.hlines(
                geometric_mean(pd.Series(ratios)),
                i + offsets[metric] - 0.13,
                i + offsets[metric] + 0.13,
                color="black",
                linewidth=1.6,
            )
    ax.axhline(1.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.set_yscale("log")
    ax.set_xticks(range(len(benchmarks)), [b.short for b in benchmarks])
    ax.set_ylabel("SCOPE / FedUP")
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
        f"## {b.label}\n\n" + (t.to_markdown(index=False) if len(t) else "No difference.")
        for b, t in selection().items()
    )
    write("selection_differences.md", differences + "\n")
    write("specialized_timeouts.md", specialized_timeouts().to_markdown(index=False))
    write("per_template.md", per_template().to_markdown(index=False, floatfmt=".4g"))
    write("identical_plans.md", identical_plans().to_markdown(index=False, floatfmt=".4g"))
    write("selection_stages.md", selection_stages().to_markdown(index=False, floatfmt=".1f"))
    write("ask_reach_times.md", ask_reach_times().to_markdown(index=False, floatfmt=".0f"))
    paths = path_targets()
    write("path_targets.md", paths.to_markdown(floatfmt=".1f"))
    write("path_targets_templates.md", path_targets_templates(paths).to_markdown(index=False, floatfmt=".3g"))
    summary = path_targets_summary(paths)
    write("path_targets_summary.md", "\n".join(f"- {key}: {value:.4g}" for key, value in summary.items()) + "\n")
    controlled_table = controlled()
    write("table_controlled.tex", controlled_latex(controlled_table))
    write("table_controlled.md", controlled_table.to_markdown(index=False, floatfmt=".3f"))
    fig = ratio_figure()
    for extension in ("pdf", "svg"):
        path = directory / f"ratios.{extension}"
        fig.savefig(path, format=extension, metadata={"CreationDate": None} if extension == "pdf" else {"Date": None})
        written.append(path)
    return written
