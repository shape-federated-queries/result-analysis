# result-analysis

Analysis of **Shape-Aware Source Selection (SASS)** against **FedUP** and **Comunica**'s own
source selection, on LargeRDFBench and on FedShop. Marimo notebooks turn the results of the
runs into tables, a figure and significance tests, which `make artifacts` exports for the
paper.

Every engine is Comunica (the same commit) with another source selection, run on the
Virtual Wall against the same SPARQL endpoints, so a difference between two engines comes
from their source selection and the plan it produces.

## Notebooks

- `notebook/overview.py`: the settings of every run, how every query ended, the
  significance tests, the queries on which SASS and FedUP select other sources, the
  per-query time ratio of SASS over FedUP, and the cost of building the summaries.
- `notebook/per_query.py`: two engines of one benchmark query by query, and the spread of
  the runs of one query (interactive).
- `notebook/ablation.py`: on LargeRDFBench, the stages of SASS, the ASK reach and FedX's
  plan, for each of the four shape profiles.

## Running it

```
make notebook   # edit the notebooks locally
make test       # unit tests
make lint       # ruff + mypy
make check      # marimo check of the notebooks
make artifacts  # the tables (.tex, .md) and the figure (.pdf, .svg) of the paper, in artifacts/
make export     # the notebooks as a static site, in dist/
make extract    # rebuild results/ from the raw reports (see Data)
```

`lib/` holds the loading (`datasets.py`), the statistics (`stats.py`) and the tables and
figure (`report.py`); the notebooks only display them. The LaTeX tables fill the templates
of `templates/`, which hold their caption, label and layout, so that the wording is
edited there and no number is ever typed by hand.

## Benchmarks and engines

| Benchmark | Sources | Queries | Repetitions | Timeout | Heap |
|-----------|--------:|--------:|------------:|--------:|-----:|
| LargeRDFBench (simple and complex queries) | 13 | 24 | 10 | 1,200 s | 8 GB |
| FedShop original, batch 0 / 9 | 20 / 200 | 120 | 5 | 120 s | 12 GB |
| FedShop specialized, batch 0 | 80 | 120 | 5 | 120 s | 12 GB |
| Controlled federation (one machine) | 12 | 7 | 10 | 120 s | Node.js default |

FedShop specialized batch 9 (800 sources) was run but is **not part of the paper**: its run
was not complete when the testbed was released, and it ran with later commits than the
others. Its extracted file stays in `results/` for reference, but `BENCHMARKS`
(`lib/datasets.py`) leaves it out of every table, figure and test.

The **controlled federation** (repository `controlled-federation-experiment`) has 12
endpoints with hand-written shapes using alternatives and value ranges, which the
extracted shapes of the other benchmarks never have, so it is the one benchmark that
exercises the second and third stages of SASS. It runs on a single machine.

FedShop *specialized* splits each shop of FedShop into one source per group of producers,
with the same data and the same queries (see the FedShop repository's `MODEL.md`).
LargeRDFBench's large queries (B1 to B8) are not run.

| Engine | Source selection |
|--------|------------------|
| `stock` (Comunica) | Comunica's default: ASK queries per triple pattern, at query time |
| `fedup` | FedUP over its summary of the data of every source |
| `sass` | SASS over the LCGs of the shape index, with the ASK reach: FedUP's algorithm over the coarse LCGs, then the refined LCGs, then the constraint solver |
| `sass-s1`, `sass-s12` | SASS stopped after its first, and second, stage |
| `sass-noask` | SASS over LCGs built without the ASK reach |
| `fedup-fedx`, `sass-fedx` | the same selections, with FedX's plan |

The shapes are extracted from each endpoint by sheXer at 100% (every triple described),
closed, and verified against their data. The main comparison uses the profile
`authority/iri_regex` (targets by authority, IRI objects constrained by regular
expressions); LargeRDFBench also ran `baseline`, `or_classes` and `iri_regex_or_classes`.

## Method

**Unit.** A query: it contributes the mean of its repetitions, after a warm-up run that
loads the summary. Its time is the time to the last answer, source selection included.
The time *without source selection* subtracts the time of the selection of each run.

**Outcomes.** A query is *correct* when its answers equal the expected answers (official
results, the FedShop ground truth, or, for the LargeRDFBench queries with a LIMIT and no
official results, the number of answers of Comunica, whose own answers are then
*unchecked*). A *testbed* failure is a query interrupted by an endpoint that could not be
reached or answered with a server error; it is reported apart, as it measures the testbed
and not the engine.

**Paired comparisons.** Two engines are compared on the queries both answered correctly.
For each query, the ratio of B's time over A's:

- the **Wilcoxon signed-rank test** on the log-ratios (Pratt's treatment of ties) tests
  whether one engine is systematically faster, without assuming normality, which the
  ratios do not have;
- the **geometric mean** of the ratios estimates by how much, with a **95% percentile
  bootstrap** interval (10,000 resamples of the queries, seed 0);
- the **matched-pairs rank-biserial correlation** is the effect size.

The number of correct answers of two engines is compared with an **exact McNemar test** on
the queries only one of them answers correctly.

**Multiple tests.** Every test of the paper is listed in `lib/stats.py` (`TESTS`, 18 tests)
and their p-values are adjusted together with **Holm's method**, which keeps the
probability of any false positive among them at 5%.

**Controlled federation.** Its seven queries are compared one by one: per query, a
two-sided Mann-Whitney U test between the 10 runs of SASS and those of FedUP, Holm-corrected
over the seven queries (`controlled()` in `lib/report.py`). Its table also gives, per query,
the (pattern, source) pairs that the ground truth needs, and the pairs and assignments of
FedUP and of SASS after each stage.

**Source selection.** The number of requests is *not* tested: two engines that select the
same sources send different numbers of requests from one run to the next, as Comunica
adapts its joins to the order in which the answers arrive (FedUP sends from 12,142 to
15,305 requests over the five runs of query q06-0 on FedShop specialized batch 9, a run
not used in the paper). The selection
is compared instead by its deterministic counters, the (pattern, source) pairs and the
assignments of sources to patterns, which fedbench records even for a query that then
times out.

## Data

`results/` is extracted by `scripts/extract.py` from the raw reports of fedbench, which hold
the answers of every query and the pruning trace of every pattern. It keeps, per engine
and query, the outcome, the time, selection time, first-answer time and requests of every
repetition, the selection counters and the peak memory.

| File | Run | Raw report |
|------|-----|-----------|
| `results/largerdfbench/largerdfbench.json` | `20261206T113605` | `shape-federation-experiments/large_rdf_bench_setup/results/bench/20261206T113605/report-corrected.json` (the report regenerated against the cleaned official results) |
| `results/fedshop/original-batch0.json` | `20261210T061347` | `fedshop-federated-shape-experiments/results/bench/original/batch0/20261210T061347/report.json` |
| `results/fedshop/original-batch9.json` | `20261211T203315` | `…/original/batch9/20261211T203315/report.json` |
| `results/fedshop/specialized-batch0.json` | `20261210T100254` | `…/specialized/batch0/20261210T100254/report.json` |
| `results/fedshop/specialized-batch9.json` | `20261212T235151` | `fedshop-federated-shape-experiments/work/partial-spec9/report.json`, regenerated by fedbench's `report` command while the run was in progress (`complete: false` in the file) |
| `results/controlled/controlled.json` | run of 2026-12-13 | `controlled-federation-experiment/report/report.json`, with its settings (`build/results/run.json`) and, per query, the answers and relevant sources of its ground truth (`build/ground_truth/`) |
| `results/construction.json` | | the FedUP summary timings, the shape manifests, the ASK reach timings and the LCG build step of each run |

Each file records the Comunica and shex-to-summary commits of its run. FedShop
specialized batch 9 ran with later commits than the other runs (Comunica `bfed7c8`,
shex-to-summary `245c9ca` instead of `95f4d64` and `2f92515`): the shapes are read as ShExJ
and the ASK reach is cached per option, which change how the shape index is built but not
the LCGs, so its source selection is the same.

## Known limitations

- The main comparison is restricted to the queries both engines answered correctly, so a
  query on which an engine times out does not count against its time.
- The controlled federation runs its endpoints and engines on the same laptop, so its times
  are only compared between engines of the same run; its selection counters are deterministic.
- SASS and FedUP select the same sources on every FedShop query: the shapes of the shops
  are the same up to their authority, which FedUP's summary also captures, and the
  targets of the shapes (family `authority`) select the entities of a source by the
  authority of their IRIs, which the shards of a specialized shop share, so the four
  shards of a shop have the same region. The publisher version of FedShop, where the sources differ by their shapes,
  had not run when this analysis was written.
- The time without source selection differs between SASS and FedUP by up to 12% on
  queries where they select the same sources; between two SASS variants with the same
  selection it differs by at most 1.3%. This residual is not attributed to the selection.
