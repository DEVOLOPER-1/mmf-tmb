# Working in this repository

Two people, one preprocessing goal. These rules exist so that merges stay quiet.

## Branches

```
main              stable, and whatever is in it runs
{name}/feature    your work, e.g. mourad/features-tabular
{name}/fix        bug fixes
```

Commit to your own branch and open a pull request even when you merge it yourself. The history
is the record of what changed and why, and reviewing your own diff before pushing has caught
more than one broken path here.

## Commits

```
feat: add CPTAC DICOM reader
fix:  skip __MACOSX entries in annotation archives
exp:  lasso baseline on 2000 genes, spearman 0.31
docs: update manifest counts
refactor: split the QC stages out of the tiling loop
```

`exp:` marks a run whose numbers you want to find again. Put the metric in the subject line.

## Do not commit

Slides, tiles, matrices, checkpoints, `configs/hpc.json`, or anything from `uterus_tmb_data/`.
`.gitignore` covers the obvious extensions. If you find yourself using `git add -f`, the file
belongs on Drive.

The Drive folders are the data bus. `cohort_manifests/` is read-only input, `processed/` is
output. Neither is versioned, so record what produced a result in the notebook config and in the
commit message.

## Notebook rules

These are marimo apps, so a few things differ from Jupyter.

- One concern per cell. Name the variables a reader will look for, without a leading underscore,
  because marimo does not share private names between cells.
- Decorated functions (`@app.function`) go at module level, never inside `with app.setup:`.
  Inside setup the decorator fails on import with `NameError: name 'app' is not defined`.
- A cell returns once, at the end. An early `return` fails `marimo check`.
- Run `make check` before pushing. It compiles each notebook and runs `marimo check`.
- Batch runs use `marimo export html` with `UTERUS_CONFIG` pointing at a config file. `marimo run`
  waits for a browser and executes nothing, which looks like a hang on a scheduler.

## Review

One approval is enough. Look for: a path that only exists on your machine, a hardcoded
threshold that belongs in the config, and a cell that would fail on a second run because it
assumes clean state.
