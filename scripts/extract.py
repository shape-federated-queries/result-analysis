"""Extract the compact results of this analysis from the raw benchmark reports.

The raw reports are written by fedbench (the runner of `shape-federation-experiments`)
on the Virtual Wall and fetched into the two experiment repositories. They hold the
answers of every query and the pruning trace of every pattern, which this analysis
does not need, so this script keeps, per engine and query, only the outcome, the
measured runs and the source selection counters. It also gathers the cost of building
each summary (the FedUP summary, the shapes, the shape index and its ASK reach).

Usage: uv run python -m scripts.extract [--experiments <dir>]
where <dir> holds `fedshop-federated-shape-experiments` and `shape-federation-experiments`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

RESULTS = Path("results")

# The runs reported in the paper, in `results/official/bench` of the FedShop repository, with their report relative to
# that repository. The specialized batch 9 was reported while it still ran on the wall, from the partial report that
# fedbench's `report` command regenerated from the queries run so far (`report-partial.json`).
FEDSHOP_OFFICIAL = "results/official/bench"
FEDSHOP_RUNS: dict[tuple[str, int], tuple[str, str]] = {
    ("original", 0): ("20261210T061347", f"{FEDSHOP_OFFICIAL}/original/batch0/20261210T061347/report.json"),
    ("original", 9): ("20261211T203315", f"{FEDSHOP_OFFICIAL}/original/batch9/20261211T203315/report.json"),
    ("specialized", 0): ("20261210T100254", f"{FEDSHOP_OFFICIAL}/specialized/batch0/20261210T100254/report.json"),
    ("specialized", 9): (
        "20261212T235151",
        f"{FEDSHOP_OFFICIAL}/specialized/batch9/20261212T235151/report-partial.json",
    ),
}
# The specialized batch 0 with path targets (local/path_targets.py): one shape per authority and first path segment,
# so that the sources of a shop differ by the stems of their group. Run on a single machine (local/bench.sh) with
# Comunica as reference: its source selection compares with that of FedUP on the wall, its times only with Comunica.
PATHS_RUN = ("20261214T094234", f"{FEDSHOP_OFFICIAL}/specialized-paths/batch0/20261214T094234")
# FedUP with a summary by authority and first path segment (local/fedup_path.sh), as fine as the path targets, run
# after PATHS_RUN on the same machine and endpoints: its engines join those of PATHS_RUN. None until it is run.
FEDUP_PATH_RUN: tuple[str, str] | None = (
    "20261214T154259",
    f"{FEDSHOP_OFFICIAL}/specialized-paths/batch0/20261214T154259",
)
LARGERDFBENCH_RUN = ("20261206T113605", "report-corrected.json")

_LCG_LINE = re.compile(r"^(?P<lcgs>\d+) LCGs, (?P<regions>\d+) regions, (?P<identifiers>\d+) identifiers$")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _query(record: dict[str, Any]) -> dict[str, Any]:
    runs = record.get("runs") or []
    error = record.get("error")
    return {
        "query": record["query"],
        "status": record["status"],
        "correct": record.get("correct"),
        "reference": record.get("reference"),
        "results": record.get("results"),
        "expected": record.get("expected"),
        "timesMs": [run["executionTime"] for run in runs],
        "firstAnswerMs": [run["firstAnswerTime"] for run in runs if run["firstAnswerTime"] is not None],
        "planningMs": [run["planningTime"] for run in runs if run.get("planningTime") is not None],
        "requests": [run["requests"] for run in runs],
        "summaryLoadMs": record.get("summaryLoadTime"),
        "warmupMs": record.get("warmupTime"),
        "peakMemoryBytes": record.get("peakMemory"),
        "assignments": record.get("assignments"),
        "patternSources": record.get("patternSources"),
        "askQueries": record.get("askQueries"),
        "soundSelection": record.get("soundSelection"),
        "missingSources": len(record.get("missingSources") or []),
        "error": None if error is None else _error_kind(str(error)),
    }


def _error_kind(error: str) -> str:
    """The cause of a failed query, as one of a few kinds."""
    if "heap out of memory" in error or "Reached heap limit" in error:
        return "out-of-memory"
    # An endpoint that times out on a subquery (QLever answers HTTP 429 when its own timeout expires): a timeout of
    # the query, not a failure of the testbed.
    if "HTTP status 429" in error and "timed out" in error:
        return "timeout"
    # A failure of the testbed rather than of the engine: an endpoint that cannot be
    # reached or answers with a server error, or the restart of the endpoints before the
    # query that failed.
    if (
        "fetch failed" in error
        or "UND_ERR" in error
        or "Invalid SPARQL endpoint response" in error
        or "before each failed" in error
    ):
        return "testbed"
    if "Transform object stack overflowed" in error:
        return "stack-overflow"
    if "timeout" in error.lower() or "timed out" in error.lower():
        return "timeout"
    return "other"


def _benchmark(report: dict[str, Any], settings: dict[str, Any], heap_mb: int | None, **extra: Any) -> dict[str, Any]:
    engines = []
    for experiment in report["experiments"]:
        queries = [_query(q) for q in experiment["queries"] if q["status"] != "not run"]
        engines.append({"experiment": experiment["experiment"], "engine": experiment["engine"], "queries": queries})
    return {
        **extra,
        "repetitions": settings["repetitions"],
        "timeoutSeconds": settings["timeoutSeconds"],
        "heapMb": heap_mb,
        "comunica": settings["comunica"],
        "shexToSummary": settings["shex-to-summary"],
        "node": settings["node"],
        "engines": engines,
    }


def _heap_mb(run_log: Path) -> int:
    match = re.search(r"--max-old-space-size=(\d+)", run_log.read_text().splitlines()[0])
    if match is None:
        raise ValueError(f"no heap size in {run_log}")
    return int(match.group(1))


def _lcg_counts(run_log: Path) -> dict[str, int]:
    for line in run_log.read_text().splitlines():
        match = _LCG_LINE.match(line.strip())
        if match:
            return {key: int(value) for key, value in match.groupdict().items()}
    raise ValueError(f"no LCG counts in {run_log}")


def _step_ms(timings: Path, step: str) -> int:
    for line in timings.read_text().splitlines():
        record = json.loads(line)
        if record["step"] == step:
            return int(record["time"])
    raise ValueError(f"no step {step} in {timings}")


def _construction(results: Path, run_dir: Path, profile: str = "authority/iri_regex") -> dict[str, Any]:
    """The cost of the summaries of one dataset: the FedUP summary, the shapes, the LCGs and the ASK reach."""
    fedup = json.loads((results / "summaries" / "fedup-h0.timings.json").read_text())
    family, prof = profile.split("/")
    manifests = sorted((results / "shapes").glob("*/manifest.json"))
    generation, verification, shapes_ok = 0.0, 0.0, 0
    for manifest in manifests:
        for run in json.loads(manifest.read_text())["runs"]:
            if run["family"] == family and run["profile"] == prof:
                generation += run.get("generation_seconds") or 0.0
                verification += run.get("verification_seconds") or 0.0
                shapes_ok += 1
    reach = [
        json.loads(line)
        for line in (results / "shape-index" / "ask-reach" / "timings.jsonl").read_text().splitlines()
        if json.loads(line)["experiment"] == profile
    ]
    nq = results / "summaries" / "fedup-h0.nq"
    return {
        "sources": len(fedup),
        "fedupSummaryQuads": sum(1 for _ in nq.open()),
        "fedupSummaryBytes": nq.stat().st_size,
        "fedupBuildMs": sum(item["milliseconds"] for item in fedup),
        "fedupBuildMaxMs": max(item["milliseconds"] for item in fedup),
        "shapeSources": shapes_ok,
        "shapeGenerationSeconds": generation,
        "shapeVerificationSeconds": verification,
        "askReachMs": reach[-1]["time"] if reach else None,
        "lcgBuildMs": _step_ms(run_dir / "timings.jsonl", f"{profile} lcg"),
        **_lcg_counts(run_dir / "run.log"),
    }


def fedshop(root: Path) -> None:
    repo = root / "fedshop-federated-shape-experiments" / "results"
    construction: dict[str, Any] = {}
    for (version, batch), (stamp, report_name) in FEDSHOP_RUNS.items():
        run_dir = repo.parent / FEDSHOP_OFFICIAL / version / f"batch{batch}" / stamp
        report = json.loads((repo.parent / report_name).read_text())
        settings = json.loads((run_dir / "authority" / "iri_regex" / "run.json").read_text())
        data = _benchmark(
            report,
            settings,
            _heap_mb(run_dir / "run.log"),
            benchmark="fedshop",
            version=version,
            batch=batch,
            run=stamp,
            complete=report_name.endswith(f"{stamp}/report.json"),
        )
        out = RESULTS / "fedshop" / f"{version}-batch{batch}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=1) + "\n")
        construction[f"fedshop-{version}-batch{batch}"] = _construction(_linked_results(repo, version, batch), run_dir)
    _merge_construction(construction)


def fedshop_paths(root: Path) -> None:
    """The specialized batch 0 with path targets, in the format of the other FedShop runs."""
    stamp, folder = PATHS_RUN
    run_dir = root / "fedshop-federated-shape-experiments" / folder
    report = json.loads((run_dir / "report.json").read_text())
    settings = json.loads((run_dir / "authority" / "iri_regex" / "run.json").read_text())
    data = _benchmark(
        report,
        settings,
        _heap_mb(run_dir / "run.log"),
        benchmark="fedshop",
        version="specialized-paths",
        batch=0,
        run=stamp,
        complete=True,
    )
    if FEDUP_PATH_RUN is not None:
        path_stamp, path_folder = FEDUP_PATH_RUN
        path_dir = root / "fedshop-federated-shape-experiments" / path_folder
        path_report = json.loads((path_dir / "report.json").read_text())
        path_settings = json.loads((path_dir / "reference" / "run.json").read_text())
        path_data = _benchmark(path_report, path_settings, _heap_mb(path_dir / "run.log"))
        data["engines"] += [e for e in path_data["engines"] if e["engine"] == "fedup-path"]
        data["fedupPathRun"] = path_stamp
    out = RESULTS / "fedshop" / "specialized-paths-batch0.json"
    out.write_text(json.dumps(data, indent=1) + "\n")


def _linked_results(repo: Path, version: str, batch: int) -> Path:
    """The layout `_construction` reads, as links to the FedShop repository's official folders."""
    return _link_layout(
        RESULTS / ".construction" / f"fedshop-{version}-batch{batch}",
        {
            "summaries": repo / "summaries" / version / f"batch{batch}",
            "shapes": repo / "shapes-official" / version / f"batch{batch}",
            "shape-index": repo / "shape-index-official" / version / f"batch{batch}",
        },
    )


def _link_layout(path: Path, links: dict[str, Path]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for name, target in links.items():
        link = path / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target.resolve())
    return path


def largerdfbench(root: Path) -> None:
    repo = root / "shape-federation-experiments" / "large_rdf_bench_setup" / "results"
    stamp, report_name = LARGERDFBENCH_RUN
    run_dir = repo / "bench" / stamp
    report = json.loads((run_dir / report_name).read_text())
    settings = json.loads((run_dir / "authority" / "iri_regex" / "run.json").read_text())
    data = _benchmark(
        report, settings, _heap_mb(run_dir / "run.log"), benchmark="largerdfbench", run=stamp, complete=True
    )
    out = RESULTS / "largerdfbench" / "largerdfbench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n")
    linked = _link_layout(
        RESULTS / ".construction" / "largerdfbench",
        {
            "summaries": repo / "summaries",
            "shapes": repo / "shapes-official",
            "shape-index": repo / "shape-index-official",
        },
    )
    _merge_construction({"largerdfbench": _construction(linked, run_dir)})


def _merge_construction(entries: dict[str, Any]) -> None:
    out = RESULTS / "construction.json"
    current = json.loads(out.read_text()) if out.exists() else {}
    current.update(entries)
    out.write_text(json.dumps(dict(sorted(current.items())), indent=1) + "\n")


def controlled(root: Path) -> None:
    """The controlled federation, run on a single machine: its report, its settings, and, from its ground truth,
    the endpoints relevant to each triple pattern of each query."""
    repo = root / "controlled-federation-experiment"
    report = json.loads((repo / "report" / "report.json").read_text())
    settings = json.loads((repo / "build" / "results" / "run.json").read_text())
    data = _benchmark(report, settings, None, benchmark="controlled", run=settings["started"], complete=True)
    truth = {}
    for path in sorted((repo / "build" / "ground_truth").glob("*.json")):
        record = json.loads(path.read_text())
        truth[record["query"]] = {
            "answers": len(record["answers"]),
            "relevantSources": record["relevant_sources"],
        }
    data["groundTruth"] = truth
    # The selection by characteristic sets, as in Odyssey: the pairs it keeps for each query.
    charsets = json.loads((repo / "report" / "charsets.json").read_text())
    data["characteristicSets"] = {query: entry["pairs"] for query, entry in charsets.items()}
    # The selection by ASK queries on stars with their filters, as FedX with its filters: the pairs it keeps and the
    # ASK requests it sends at query time for each query.
    asks = json.loads((repo / "report" / "asks.json").read_text())
    data["askStars"] = {
        query: {"pairs": entry["pairs"], "requests": entry["requests"]} for query, entry in asks.items()
    }
    out = RESULTS / "controlled" / "controlled.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", type=Path, default=Path(".."))
    args = parser.parse_args()
    fedshop(args.experiments)
    fedshop_paths(args.experiments)
    largerdfbench(args.experiments)
    controlled(args.experiments)


if __name__ == "__main__":
    main()
