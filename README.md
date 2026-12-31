# Rewire benchmarks

> **MFASS correction, September 2026:** The archived `mfass-v1` baseline used a
> sequence field reverse-complemented for 7,770 variants while keeping the
> original assay coordinate. Its baseline comparisons and split-cost claims
> are superseded. See the validated assay-oriented `mfass-v2` results in
> [the MFASS benchmark README](benchmarks/mfass/README.md). V1 result files are
> preserved for audit.

Independent, reproducible benchmarks for AI models in biology.

Every benchmark here runs from public data, on open weights, on hardware a reader can afford, and
reports what it cost as well as what it scored. The point is not to rank models. It is to give anyone
a floor they can measure against and re-run themselves.

## Project repositories

This is the public [rewire-bio/rewire-benchmarks](https://github.com/rewire-bio/rewire-benchmarks) repository. It owns benchmark runners, model adapters, baseline implementations, evaluation protocols, split manifests and reproducible run artifacts.

| Repository | Responsibility |
|---|---|
| `rewire-benchmarks` (this repository) | Execute declared evaluations (`rewirebench`) and preserve reproducible artifacts |
| `rewire-bio/rewire-benchmark-data` | Canonical records, source archive, extraction pipeline and immutable releases (`serving/<id>`, `kg/<id>`, `extracted/<id>`) |
| `rewire-bio/rewire-database` | Website, `/api/v1/`, hosted `/mcp/` server and contribution service at [benchmarks.rewirebio.io](https://benchmarks.rewirebio.io/) |
| `rewire-bio/rewire.it` (private) | Write and publish [articles](https://rewirebio.io/blog/) and their illustrations |
| `rewire-bio/rewirebio-site` (private) | Apex landing page and `rewirebio-router` Worker at [rewirebio.io](https://rewirebio.io/) |
| `rewire-bio/rdf-kg-mcp` | Local read-only Oxigraph RDF knowledge-graph and drafting MCP server |
| `rewire-bio/genomics-mcp` | Local genomic archive, file-region and reference data MCP server |

Each repository has an independent build and deployment. Running an evaluation here does not publish a database result or deploy either website. Repository ownership has changed; existing commits, personal attribution and archived scientific artifacts remain intact.

### From a run to a published result

1. Commit the protocol, configuration, split identity, provenance and reviewable outputs in this repository. Keep downloaded source data, model weights and credentials out of Git.
2. In the database repository, identify the source using the full commit SHA and the exact artifact paths and SHA-256 hashes. Do not ingest mutable branch names or a moving “latest” file as evidence.
3. Stage and review the result in the database. Check the evaluation protocol, metrics, coverage, uncertainty and evidence locations against the pinned artifacts. A successful runner exit is not publication approval.
4. Publish accepted records through a versioned database release. Keep their evidence links pinned to the runner revision. Corrections receive new records or versions with explicit supersession; archived artifacts remain available.

The database's collection tools own this ingestion and review process. This repository does not require website or contribution-service credentials. For the current MFASS v2 evidence, retain the reviewed revision `bee9133b83f3aedaf2bbb9013f1875515845607e`; a documentation update does not change that scientific source identity.

## Baselines, model evaluations and HPC

The [baseline programme](docs/baseline-programme.md) provides registered controls,
frozen ESM-2 examples and an explicit private submission queue. The
[Nextflow workflow](docs/nextflow.md) prepares, runs, rescores and exports model
matrices, with separate profiles for local execution and future HPC/cloud runs.
Implemented adapters do not imply complete catalogue coverage; blocked baseline
choices and unexecuted deployment profiles remain explicit.

## House rules

These are enforced in `rewirebench`, not merely described here. A result that breaks one is refused
rather than written.

1. **A trivial baseline always runs**, and is given a fair budget. A leaderboard without a floor is
   misleading, and in this field the floor frequently wins.
2. **The grouping rule and the independent-group count are published** with every result. Splits leak
   in ways that do not show up in the output file.
3. **Contamination is stated** for every pretrained method: what was checked, and what is unknown.
   "unknown" is an acceptable answer. Silence is not, because a reader cannot tell it apart from clean.
4. **Coverage reconciles against the original denominator.** A method that cannot score an input has a
   coverage problem, not a negative prediction.
5. **Throughput sits beside accuracy**, measured end to end rather than on the forward pass alone.
6. **Configuration is recorded** for every pretrained method: checkpoint revision, pooling, context in
   both bases and tokens, precision, batch size.

## Benchmarks

| Benchmark | Task | Labels | Prevalence | Status |
|---|---|---|---:|---|
| [`mfass-v1`](benchmarks/mfass/README.md) | Splice-variant prioritisation | MFASS minigene exon recognition | 3.78% | Archived; baseline superseded after sequence correction |
| [`mfass-v2`](benchmarks/mfass/README.md) | Splice-variant prioritisation | Same functional cohort and canonical exon/gene split | 3.78% | Corrected baseline and local DNABERT-2; specialists carried unchanged |

### MFASS-v2 results

The source assay's `original_seq` and `natural_seq` differ at the variant's
assay-coordinate position for all 27,733 eligible rows. The legacy `sequence`
field is reversed for 7,770 of them; `mfass-v2` validates the pair and uses the
assay-oriented mutant. The v1 result files are retained for audit, but v1
baseline comparisons and split-cost claims are withdrawn.

| Method | Protocol | P@100 | AP | AUROC | Coverage |
|---|---|---:|---:|---:|---:|
| Corrected k-mer/position baseline | supervised on MFASS train | 0.610 | 0.286 | 0.778 | 8,324/8,324 |
| SpliceAI 1.3.1 | zero-shot specialist, unchanged | 0.640 | 0.299 | 0.806 | 8,194/8,324 |
| Pangolin, mask=False | zero-shot specialist, unchanged | 0.650 | 0.389 | 0.876 | 8,301/8,324 |
| DNABERT-2 117M frozen pair + logistic head | supervised head on MFASS train | 0.030 | 0.045 | 0.550 | 8,324/8,324 |

Paired whole-exon/gene-group resampling on common variants shows Pangolin
still exceeds the corrected baseline on AP and AUROC. SpliceAI's corrected
AUROC difference is +0.028 with a 95% interval [-0.004, +0.064], so the
old claim of clear separation is invalid. The locally run DNABERT-2
**frozen-pair protocol** is worse than the trivial baseline: P@100 -0.580
[-0.713, -0.464], AP -0.241 [-0.304, -0.182], and AUROC -0.228
[-0.300, -0.160]. This is one declared representation and train-only head,
not a model-wide verdict. Full method, access, coverage, timing, and source
limits are in the [MFASS benchmark report](benchmarks/mfass/README.md),
with exact artifact hashes in the [run provenance manifest](benchmarks/mfass/provenance/mfass-v2-local-dnabert2.json).

## Running

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --package mfass --extra dnabert2-pilot

# Public author-maintained source tables; their exact hashes are in the MFASS README.
curl -L -o benchmarks/mfass/data/snv_data_clean.txt \
  https://raw.githubusercontent.com/KosuriLab/MFASS/master/processed_data/snv/snv_data_clean.txt
curl -L -o benchmarks/mfass/data/snv_func_annot.txt \
  https://raw.githubusercontent.com/KosuriLab/MFASS/master/processed_data/snv/snv_func_annot.txt

uv run --package mfass --extra dnabert2-pilot mfass-build --check
uv run --package mfass --extra dnabert2-pilot mfass-build
# Use the checked-in split-v2.tsv; do not overwrite it with a new draw.
uv run --package mfass --extra dnabert2-pilot mfass-baseline
uv run --package mfass --extra dnabert2-pilot mfass-dnabert2-pilot
# If the pilot passes its 12-hour projection and 1 GiB disk reserve:
uv run --package mfass --extra dnabert2-pilot mfass-dnabert2
```

Tests:

```bash
uv run --group dev pytest -q
```

## Adding a benchmark

1. `benchmarks/<name>/` with a `pyproject.toml` depending on `rewirebench`, added to the workspace.
2. A `build_dataset` step that **asserts the cohort against the source publication's own totals** and
   refuses to write on drift. Cohort definitions move silently otherwise.
3. A `split` step using `rewirebench.splits.connected_components`, reporting the naive concatenated-key
   count beside the real group count so key inflation stays visible.
4. A trivial baseline, before any pretrained model.
5. Results written through `rewirebench.results.write_result`, which enforces the house rules.

## Licensing and data

The code in this repository is MIT licensed. The benchmark data is not ours and is not
redistributed.

- **Code** (`packages/`, `benchmarks/*/src/`): MIT, see `LICENSE`.
- **Source data**: downloaded at run time from the original authors and gitignored. MFASS comes from
  [KosuriLab/MFASS](https://github.com/KosuriLab/MFASS), which declares no licence, so it remains the
  authors' work under their terms. Cite [Chong et al., *Molecular Cell* 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6599603/).
- **Derived results** (`benchmarks/*/results/`, `benchmarks/*/splits/`): committed so a reader can
  verify a comparison without rerunning a specialist. The prediction tables carry the upstream
  assay label beside our scores, for attribution and verification only. Anyone building on the labels
  themselves should take them from the original repository, which is the authoritative copy.
- **Model weights**: never redistributed. SpliceAI is PolyForm Strict 1.0.0 code with CC BY-NC 4.0
  weights; Pangolin is GPL v3. Both are installed from upstream at run time under their own terms.

## Reproducibility

Results carry the git revision, UTC timestamp, Python version and platform. Data directories are
gitignored and fully regenerated by the commands above; split manifests and results are committed so
a change in either is visible in a diff.

Source files are pinned by SHA-256 in the cohort summary, so an upstream edit shows up as a
reconciliation failure rather than as a quietly different number.


## Python SDK and private models

The SDK provides local `prepare`, `run`, `evaluate`, `export` and explicit
`submit` interfaces. Bring a private adapter, keyed predictions or frozen embeddings.

| Protocol | Supported scope | Instructions |
|---|---|---|
| MFASS v2 | Corrected assay pairs, scalar scores and frozen paired embeddings | [MFASS](docs/mfass.md) |
| ProteinGym | v1.3 zero-shot DMS substitutions | [ProteinGym](docs/proteingym.md) |
| Genomic Benchmarks | Nine sequence classification datasets | [Genomic Benchmarks](docs/genomic-benchmarks.md) |
| TDC ADMET | 22 dataset-specific ADMET tasks | [TDC ADMET](docs/tdc-admet.md) |
| FLIP2 | Seven datasets, 16 archived fitness splits, one split per evaluation | [FLIP2](docs/flip2.md) |
| DART-Eval | Task 1 paired regulatory elements and controls; authenticated source access | [DART-Eval](docs/dart-eval.md) |
| mRNABench Sample | Four MRL datasets, six targets scored separately | [mRNABench](docs/mrnabench.md) |

Start with [the SDK guide](docs/sdk.md) and [HPC packaging](docs/hpc.md).
[Adapters from run guides](docs/adapters.md) explains how a pretrained model gets a registered
adapter and recipe, and lists the six added from the data repository's run guides.
Use `rewirebench inspect PROTOCOL_ID` for exact supported inputs and configurations.
The new sequence environment adds parquet and HDF5 readers without downloading
model weights. Podman and Apptainer use the same interfaces. A supported protocol
is not a claim that every published evaluation has been reproduced.

Submission goes to verified-email private review, never directly to publication.
As of 22 September 2026, production intake is enabled for verified contributors;
notifications remain paused. Track submissions on the signed-in contribution page.
The latest published SDK is [v0.5.0](https://github.com/rewire-bio/rewire-benchmarks/releases/tag/v0.5.0).
[Release validation](docs/releases/0.5.0.md) records exact source, artifact hashes and tested platforms.
Existing scientific artifacts are preserved.

## Use with an agent

The `bio-model-benchmarks` plugin gives a coding agent three MCP servers, five skills, six
commands and one agent definition. Every server runs on your machine.

| MCP server | What it is for | Pinned to |
| --- | --- | --- |
| `rewire-benchmark-graph` | The read-only [benchmark knowledge graph](https://github.com/rewire-bio/rdf-kg-mcp): published results, provenance, disagreements | rdf-kg-mcp v0.4.0 |
| `genomics-mcp` | [Genomic data](https://github.com/rewire-bio/genomics-mcp), GIAB and HPRC truth sets, synthetic-data protocols | commit `3b395a9648aa57610623c54c4d54dd933470b067` (no release has the truth-set tools yet) |
| `rewirebench` | Recipes, plans, local CPU runs and receipts ([docs/mcp.md](docs/mcp.md)) | `rewirebench` `v0.6.2` on PyPI (`rewirebench[mcp]==0.6.2`) |

| Skill | Command | What it does |
| --- | --- | --- |
| `find-model-for-use-case` | `/bio-model-benchmarks:find` | Which models have published evidence for a use case, from the graph |
| `run-benchmark` | `/bio-model-benchmarks:plan`, `/bio-model-benchmarks:run` | Plan a recipe, run it on CPU, get and verify the receipt |
| `verify-published-result` | `/bio-model-benchmarks:verify`, `/bio-model-benchmarks:demo` | Rerun a published result and compare it with the graph |
| `prepare-benchmark-data` | `/bio-model-benchmarks:data` | Find a protocol's inputs and truth sets |
| `bio-model-benchmarks` | | The command-line route and the reference for comparing a run with a published result |

The agent `benchmarking-agent` takes one question from the graph to a verified receipt. Runs
stay local.

What stops a GPU or paid run, and what does not:

- No tool of the three servers starts one. The `rewirebench` server runs recipes on the
  `local` backend on CPU, returns a dry-run plan for `spark`, and refuses `runpod` in every
  case because no launch is built.
- The agent `benchmarking-agent` has a `tools` list that names the tools of the three servers
  and nothing else: no shell, no file tools and no other MCP server. It cannot start a run any
  other way.
- The skills and commands run in your main session, which has every tool you have given it. If
  that session has a shell or a RunPod tool, the skills tell it not to use them for a run, but
  that is an instruction, not a block. Neither shipped recipe names the `spark` or `runpod`
  backend, so today there is no plan to act on.

Nothing in the plugin exports or submits a result.

In Claude Code:

```text
/plugin marketplace add rewire-bio/rewire-benchmarks
/plugin install bio-model-benchmarks@rewire-benchmarks
```

Claude Code 2.1.275 or later can do both in one step:

```text
/plugin install bio-model-benchmarks --marketplace rewire-bio/rewire-benchmarks
```

The servers need [uv](https://docs.astral.sh/uv/). The graph server downloads and verifies the
current graph bundle on first start. `genomics-mcp` builds pyBigWig on first start, which needs
a C compiler and libcurl and takes a few minutes; if it cannot build, that one server fails and
the other two still work. Then ask, for example, "Reproduce the published MFASS-v2 baseline
and compare it with the result in the benchmark graph", or run `/bio-model-benchmarks:demo`.

A run of exactly that, through the MCP tools only, is recorded in [docs/demo](docs/demo) with
its receipt and every tool call.

What an installed plugin cannot do yet:

- The `rewirebench` server runs from the released PyPI package (`rewirebench[mcp]==0.6.2`)
  and reads the plugin's copy of [`recipes/`](recipes) (the wheel also ships [`recipes/`](recipes)
  for standalone installs). Because a PyPI install is not a git checkout, its receipts record
  the package version without a repository commit check, so `verify_receipt` with `strict`
  reports commits as not checked. For a receipt that passes `strict`, run `uv run rewirebench mcp`
  from a clean checkout of this repository.
  [docs/demo/plugin-run.json](docs/demo/plugin-run.json) records an earlier MFASS v2 run made under the pre-release commit pin.
- `uvx` does not apply this repository's `uv.lock`, so Python and the numeric packages are
  whatever uv resolves on the day. The last digits of a metric can then differ from a locked run.
- The server is pinned to a released PyPI version (`rewirebench[mcp]==0.6.2`). Changes to
  `packages/rewirebench` reach an installed plugin when a new version is released and the pin
  is raised.
- Model extras (`esm`, `dnabert2`) are not installed, so the pretrained models in
  `list_models` cannot run from the plugin.

For other MCP clients, add the graph server:

```json
{
  "mcpServers": {
    "rewire-benchmark-graph": {
      "command": "uvx",
      "args": [
        "--from", "git+https://github.com/rewire-bio/rdf-kg-mcp@v0.4.0",
        "rdf-kg-mcp", "serve", "https://benchmarks.rewirebio.io/agents/kg.tar.gz"
      ]
    }
  }
}
```

That URL redirects to the latest graph release. For an exact, reproducible graph, use
a release asset instead, such as
`https://github.com/rewire-bio/rewire-benchmark-data/releases/download/kg/2026-10-12-cba623554ce3/kg-2026-10-12-cba623554ce3.tar.gz`.
The other two entries are in
[`plugins/bio-model-benchmarks/.mcp.json`](plugins/bio-model-benchmarks/.mcp.json); replace
`${CLAUDE_PLUGIN_ROOT}/recipes` with the path of `recipes/` in a checkout.
Then give the agent the skills: copy the folders under [`skills/`](skills) into the client's
skills directory, or paste a `SKILL.md` into its instructions and keep its `reference/` files
beside it. The copies under `plugins/` are kept byte-identical by `tests/test_agent_plugin.py`,
and so is the plugin's copy of `recipes/`; edit `skills/` and `recipes/` and copy them across.

## Recipes and receipts

A recipe under [`recipes/`](recipes) pins the inputs, environment and commands of one run and
states the values it should produce. Every run writes a `receipt.json` with the recipe digest,
code commit, input and output digests, hardware, wall time, peak memory, metrics and cost.

```sh
uv run rewirebench recipe list
uv run rewirebench recipe plan mfass-v2-kmer-baseline
uv run rewirebench recipe run mfass-v2-kmer-baseline --output runs/mfass
uv run rewirebench receipt verify runs/mfass
```

See [docs/recipes.md](docs/recipes.md), and
[docs/adr-c-recipes-and-receipts.md](docs/adr-c-recipes-and-receipts.md) for the decision.

`uv run rewirebench mcp` serves the same commands to a coding agent as an MCP server on stdio:
list protocols, recipes and models, prepare, plan, run on this machine, stop a run, and read
and verify the receipt. It plans and prices the `spark` and `runpod` backends and starts neither. See
[docs/mcp.md](docs/mcp.md), and [docs/spark.md](docs/spark.md) for what a DGX Spark needs
before it can run anything.

### Runner images

The CPU runner image is published to GitHub Container Registry as
`ghcr.io/rewire-bio/rewirebench`, for `linux/amd64` and `linux/arm64`, in two environments
(`core` and `sequence`). [`.github/workflows/image.yml`](.github/workflows/image.yml) builds
and checks both platforms on every pull request that touches the image, and pushes from main.
Pull by digest, never by tag:

```sh
docker pull ghcr.io/rewire-bio/rewirebench@sha256:<digest>
docker run --rm --network none --read-only ghcr.io/rewire-bio/rewirebench@sha256:<digest> protocols
```

The digests are in the summary of each run of the workflow on main. Both recipes name the
`core` digests of the first push: [docs/spark.md](docs/spark.md#published-images) lists them,
and gives the command that writes a digest into a recipe. The package is public, which the
owner sets once in the package settings. There is no GPU image.

## Cleaning local reference data

Preview old expanded reference files whose adjacent gzip archives contain exactly the same bytes:

```sh
uv run rewirebench clean --root .
uv run rewirebench clean --root . --apply
```

Stop local benchmark runs before applying. The default minimum age is seven days; override it with
`--older-than-days`. The command verifies both copies with SHA-256 and keeps the compressed source.
It only considers FASTA, GTF and GFF files under `benchmarks/*/data/`. Results, release archives,
annotation databases and other datasets are retained. Symlinks and files that change during
verification are skipped. Reported bytes are logical file sizes; actual freed space can differ.

Restore an expanded file before running a benchmark that needs it:

```sh
gzip -dk benchmarks/mfass/data/ref/GRCh38.primary_assembly.genome.fa.gz
```

Python callers can use `rewirebench.cleanup.clean(root, older_than_days=7, apply=False)`.
