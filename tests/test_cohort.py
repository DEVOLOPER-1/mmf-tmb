"""Round-trip test for mmf_tmb.cohort with a fixture that mirrors the real naming."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import polars as pl
from mmf_tmb.cohort import build, patient_key, pick_tmb_column, to_clini_slide

PASS = 0


def check(name, cond, detail=""):
    global PASS
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    PASS += 1
    print(f"ok  {name}")


def test_keys():
    check("tcga patient", patient_key("TCGA-61-2614") == "TCGA-61-2614")
    check("tcga slide", patient_key("TCGA-61-2614-01Z-00-DX1") == "TCGA-61-2614")
    check("cptac folder", patient_key("CPTAC-UCEC__C3N-03767__097391372020") == "C3N-03767")
    check("path prefix", patient_key("slides/TCGA-61-2614") == "TCGA-61-2614")


def test_build():
    master = pl.DataFrame({
        "PATIENT_ID": ["TCGA-AA-0001", "TCGA-AA-0002", "C3N-00001"],
        "wsi_file_id": ["u1", "u2", "u3"],
        "TMB_NONSYNONYMOUS": ["2.5", "35.0", "12.0"],
    })
    manifest = pl.DataFrame({
        "id": ["u1", "u2", "u3"],
        "filename": ["TCGA-AA-0001-01Z-00-DX1.abc.svs", "TCGA-AA-0002-01Z-00-DX1.def.svs",
                     "C3N-00001-01.svs"],
        "md5": ["a", "b", "c"], "size": [1, 2, 3], "state": ["open"] * 3,
    })
    folders = ["TCGA-AA-0001", "TCGA-AA-0002", "CPTAC-UCEC__C3N-00001__0973", "TCGA-ZZ-9999"]
    out = build(master, manifest, folders)
    check("three patients matched", out.height == 3, str(out.height))
    check("tmb numeric", out["TMB"].dtype == pl.Float64)
    check("binary split at 10", out.filter(pl.col("TMB_binary") == "TMBH").height == 2)
    check("site parsed", set(out["SITE"].to_list()) == {"AA", None} or "AA" in out["SITE"].to_list())

    clini, slide = to_clini_slide(out)
    check("clini one row per patient", clini.height == 3)
    check("slide keeps filenames", slide.height == 3 and "FILENAME" in slide.columns)

    # an unmatched cohort must raise instead of silently returning nothing
    try:
        build(master, manifest, ["TCGA-ZZ-9999"])
        check("empty match raises", False)
    except ValueError:
        check("empty match raises", True)

    check("tmb column picked", pick_tmb_column(master) == "TMB_NONSYNONYMOUS")


def main():
    test_keys()
    test_build()
    print(f"\nall {PASS} cohort tests passed")


if __name__ == "__main__":
    main()
