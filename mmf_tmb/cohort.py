"""Cohort matching for the replication notebooks.

The notebooks used to inline this join, and it reported an empty cohort inside a marimo export
while the identical code returned 473 patients when run as a script. The logic lives here so it
can be tested, and the notebooks call it instead of carrying a copy.

Inputs are already-read frames: the master label table and the GDC WSI manifest. The third input
is the set of tile-folder names present on storage.
"""
from __future__ import annotations

import polars as pl

TMB_COL_CANDIDATES = ("TMB", "TMB_NONSYNONYMOUS", "TMB_SOMATIC")


def patient_key(name: str) -> str:
    """Folder name -> patient id.

    'TCGA-61-2614'                    -> 'TCGA-61-2614'
    'TCGA-61-2614-01Z-00-DX1'         -> 'TCGA-61-2614'
    'CPTAC-UCEC__C3N-03767__0973...'  -> 'C3N-03767'
    'slides/TCGA-61-2614'             -> 'TCGA-61-2614'
    """
    n = str(name).rstrip("/").split("/")[-1]
    if "__" in n:
        return n.split("__")[1]
    if n.upper().startswith("TCGA"):
        return "-".join(n.split("-")[:3])
    return n


def pick_tmb_column(master: pl.DataFrame) -> str:
    for name in TMB_COL_CANDIDATES:
        if name in master.columns:
            return name
    cands = [c for c in master.columns if "tmb" in c.lower()]
    if not cands:
        raise ValueError(f"no TMB-like column in the master table: {master.columns}")
    return cands[0]


def build(master: pl.DataFrame, wsi_manifest: pl.DataFrame, ready_folders,
          tmb_cutoff: float = 10.0) -> pl.DataFrame:
    """Return one row per matched slide with PATIENT, TMB, TMB_binary, SITE, FILENAME."""
    tmb_col = pick_tmb_column(master)
    master = master.with_columns(pl.col("PATIENT_ID").cast(pl.Utf8))
    if master.schema[tmb_col] == pl.String:
        master = master.with_columns(pl.col(tmb_col).cast(pl.Float64, strict=False))

    ready = {patient_key(x) for x in ready_folders}
    if not ready:
        raise ValueError("no tile folders were discovered on storage")

    matched = (
        master.filter(pl.col("PATIENT_ID").is_in(sorted(ready)))
        .join(
            wsi_manifest.select([c for c in ("id", "filename", "md5", "size", "state")
                                 if c in wsi_manifest.columns]),
            left_on="wsi_file_id",
            right_on="id",
            how="inner",
        )
        .filter(pl.col(tmb_col).is_not_null())
        .sort("PATIENT_ID")
        .with_columns(
            pl.col("filename").str.extract(r"^([^.]+)\.", 1).alias("FILENAME"),
            pl.col("PATIENT_ID").str.split("-").list.get(1).alias("SITE"),
            pl.when(pl.col(tmb_col) >= tmb_cutoff)
            .then(pl.lit("TMBH"))
            .otherwise(pl.lit("TMBL"))
            .alias("TMB_binary"),
        )
    )
    if matched.height == 0:
        raise ValueError(
            f"matched 0 slides: {master.height} master rows, {len(ready)} ready patients, "
            f"{wsi_manifest.height} manifest rows, tmb column {tmb_col!r}"
        )
    return matched.select(
        pl.col("PATIENT_ID").alias("PATIENT"), pl.col(tmb_col).alias("TMB"),
        "TMB_binary", "SITE", "FILENAME",
    ).unique(subset=["PATIENT", "FILENAME"], maintain_order=True)


def to_clini_slide(matched: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    clini = matched.select("PATIENT", "TMB", "TMB_binary", "SITE").unique(
        subset="PATIENT", maintain_order=True)
    slide = matched.select("PATIENT", "FILENAME").unique(maintain_order=True)
    return clini, slide


TRAIN_COHORTS = ("TCGA-CESC", "TCGA-OV", "TCGA-UCEC", "TCGA-UCS")


def build_trackd(split: pl.DataFrame, index: pl.DataFrame,
                 train_cohorts: tuple[str, ...] = TRAIN_COHORTS,
                 test_cohort: str = "CPTAC-UCEC") -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build the protocol cohort from the split file and the tiled-slide index.

    `index` is dataset_index.parquet: one row per patient with `slide_keys` joined by ';', listing
    exactly the slides that were tiled. Using it prevents asking for slides that have no tiles.

    Returns (development, validation, external). Development rows carry the split file's own fold
    id, so the folds are the protocol's, not one the notebook invents. Validation is held out of
    fitting; external is the held-out cohort and is never used for fitting or model selection.
    """
    split = split.with_columns(pl.col("patient_id").cast(pl.Utf8),
                              pl.col("cohort").cast(pl.Utf8),
                              pl.col("role").cast(pl.Utf8))
    slides: dict[str, list[str]] = {
        str(r["patient_id"]): [s for s in str(r["slide_keys"] or "").split(";") if s]
        for r in index.iter_rows(named=True)
    }

    def rows_for(cohorts: tuple[str, ...], role: str) -> list[dict]:
        out = []
        sub = split.filter(pl.col("cohort").is_in(list(cohorts)) & (pl.col("role") == role))
        for r in sub.iter_rows(named=True):
            pid = r["patient_id"]
            tmb = r.get("tmb")
            high = str(r.get("tmb_high")).lower() in ("true", "1", "yes")
            for s in slides.get(pid, []):
                out.append({
                    "PATIENT": pid,
                    "TMB": float(tmb) if tmb not in (None, "") else None,
                    "TMB_binary": "TMBH" if high else "TMBL",
                    "SITE": pid.split("-")[1] if pid.startswith("TCGA") else pid.split("-")[0],
                    "FILENAME": s,
                    "FOLD": int(r.get("fold")) if r.get("fold") not in (None, "") else -1,
                    "ROLE": role,
                })
        return out

    dev = pl.DataFrame(rows_for(train_cohorts, "development"))
    val = pl.DataFrame(rows_for(train_cohorts, "validation"))
    ext = pl.DataFrame(rows_for((test_cohort,), "external_test"))
    return dev, val, ext
