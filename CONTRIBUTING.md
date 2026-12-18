# Working in this repository

Two people, one replication benchmark. These rules keep merges quiet and the history readable.
`AGENT.md` (local, untracked) is the longer orientation; this file is the shared contract.

## Branches

```
main              stable, and whatever is in it runs
{name}/feature    your work, e.g. mourad/features-tabular
{name}/fix        bug fixes
```

Commit to your own branch and open a pull request even when you merge it yourself. Reviewing your
own diff before pushing has caught more than one broken path here.

## Commits

Conventional prefix, imperative subject, under 72 characters. The subject says what changed; the
body says why and names the concrete effect (a count, a metric, the failure it removes).

```
feat: add CPTAC DICOM reader
fix:  skip __MACOSX entries in annotation archives
exp:  lasso baseline on 2000 genes, spearman 0.31
docs: update manifest counts
refactor: split the QC stages out of the tiling loop
```

`exp:` marks a run whose numbers you want to find again; put the metric in the subject. One logical
change per commit. Do not bundle a refactor with a behavior change. No filler subjects ("update
files", "misc fixes") and no AI phrasing in messages.

## Code

- Plain names. A reader should find the variable they are looking for without guessing.
- No dead code and no commented-out blocks left behind. Describe what the code does now; history
  lives in the commit message, not in a narrated diff.
- Keep comments about the science and the non-obvious constraint. Cut comments that restate the line
  below them.
- The shared package (`mmf_tmb/`) is importable and tested. Put logic that two notebooks need there,
  not in a copy-pasted cell.

## Content (docs, README, docstrings)

Write like a person, not a template. Lead with the point and be concrete: a number, a name, a file,
a doi.

- Sentence case for headings. No emoji. Bold at most once per section, if at all.
- No em dashes as a prose splice; use a comma, period, or two sentences. Straight quotes in code and
  commit messages.
- Avoid the AI word list: delve, leverage, robust, comprehensive, seamless, meticulous, pivotal,
  harness, streamline, empower, facilitate, crucial, "it's worth noting", "in order to", "serves as".
  Say the thing directly.
- Do not inflate significance, pad to a rule of three, or end on a generic future claim. Vary
  sentence length.
- When you rewrite, subtract and sharpen. Do not invent a fact, a number, or a first-person aside
  that was not in the source.

The `writing/avoid-ai-writing` skill is the reference for the full pattern catalog. Scan prose you
add or change (em dashes, double hyphens, Tier-1 words) and report the counts.

## Do not commit

Slides, tiles, matrices, checkpoints, `configs/hpc.json`, or anything from `uterus_tmb_data/`.
`.gitignore` covers the obvious extensions. If you find yourself using `git add -f`, the file
belongs on Drive. The one tracked data-shaped file is `manifests/dataset_index.parquet`; leave it.

HPC orchestration (`scripts/*.sbatch`, `scripts/*.sh`), the live dashboards, the Drive staging and
upload helpers, and cluster runbooks are untracked on purpose (see `.gitignore`). They stay on disk for
the cluster but are not part of the replication.

The Drive folders are the data bus: `cohort_manifests/` is read-only input, `processed/` is output.
Neither is versioned, so record what produced a result in the notebook config and the commit message.

## Notebook rules

These are marimo apps, so a few things differ from Jupyter.

- One concern per cell. Name the variables a reader will look for without a leading underscore,
  because marimo does not share private names between cells. Prefix cell-local scratch with `_`.
- A variable defined in two cells is an error. Return only what downstream cells consume.
- Decorated functions (`@app.function`) go at module level, never inside `with app.setup:`. Inside
  setup the decorator fails on import with `NameError: name 'app' is not defined`.
- A cell returns once, at the end. An early `return` fails `marimo check`.
- Run `make check` before pushing. It compiles each notebook and runs `marimo check`. `py_compile`
  alone is not enough: it misses duplicate cell definitions.
- Batch runs use `marimo export html` with `UTERUS_CONFIG` pointing at a config. `marimo run` waits
  for a browser and executes nothing, which looks like a hang on a scheduler.

## The protocol is a contract

Splits, leakage controls, and metrics are defined in `docs/SPLIT_PROTOCOL.md` and
`docs/EVALUATION_PROTOCOL.md`. Split by patient, keep CPTAC external, fit transforms on training data
only, and score through `mmf_tmb/evaluation.py`. A change to the split file is a protocol version
bump, not a silent edit.

## Review

One approval is enough. Look for: a path that only exists on your machine, a hardcoded threshold
that belongs in the config, a cell that would fail on a second run because it assumes clean state,
and any prose that reads like a template.
