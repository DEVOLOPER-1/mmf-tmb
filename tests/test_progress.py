"""Tests for mmf_tmb.progress.ProgressTracker.

Run: python -m pytest tests/test_progress.py -q   (or python tests/test_progress.py)
No external deps: pure stdlib, no marimo, no Drive.
"""
import json
import sys
import threading
import tempfile
from pathlib import Path

# Allow `python tests/test_progress.py` from the repo root as well as pytest.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmf_tmb.progress import ProgressTracker, cohort_of

TOTALS = {"CPTAC-UCEC": 577, "TCGA-UCEC": 1350, "TCGA-UCS": 154, "TCGA-CESC": 604, "TCGA-OV": 1481}


def _fresh():
    d = Path(tempfile.mkdtemp())
    return ProgressTracker(d, sum(TOTALS.values()), 632.6, every=5, cohort_totals=TOTALS), d


def test_cohort_key_parsing():
    assert cohort_of("CPTAC-UCEC__C3L-00006__0966") == "CPTAC-UCEC"
    assert cohort_of("TCGA-UCEC__TCGA-BI-A20A__x") == "TCGA-UCEC"
    # legacy bare patient ids must not be attributed to a real cohort
    assert cohort_of("TCGA-BH-A0B7") == "unspecified"


def test_events_update_overall_and_per_cohort():
    t, d = _fresh()
    t.start("CPTAC-UCEC__C3L-00006__a", 1, 250_000_000)
    t.stage("tiling")
    t.finish("CPTAC-UCEC__C3L-00006__a", 3000, 3400, 17.0, 250_000_000)
    t.start("CPTAC-UCEC__C3L-00008__b", 2, 250_000_000)
    t.finish("CPTAC-UCEC__C3L-00008__b", 3338, 3477, 17.7, 250_000_000)
    t.start("TCGA-UCEC__TCGA-BI-A20A__c", 3, 2_700_000_000)
    t.finish("TCGA-UCEC__TCGA-BI-A20A__c", 5680, 13266, 123.3, 2_700_000_000)
    t.start("TCGA-OV__TCGA-13-1488__d", 4, 1_200_000_000)
    t.fail("TCGA-OV__TCGA-13-1488__d", "FileNotFoundError: boom")

    st = json.loads((d / "progress.json").read_text())
    assert st["done"] == 3 and st["failed"] == 1
    assert st["cohorts"]["CPTAC-UCEC"]["done"] == 2
    assert st["cohorts"]["CPTAC-UCEC"]["tiles"] == 6338
    assert st["cohorts"]["TCGA-UCEC"]["done"] == 1
    assert st["cohorts"]["TCGA-OV"]["failed"] == 1
    assert st["cohorts"]["TCGA-UCS"]["done"] == 0


def test_dashboard_has_per_cohort_section():
    t, d = _fresh()
    t.start("CPTAC-UCEC__C3L-00006__a", 1, 100)
    t.finish("CPTAC-UCEC__C3L-00006__a", 10, 12, 1.0, 100)
    html = (d / "dashboard.html").read_text()
    assert "By cohort" in html
    assert "CPTAC-UCEC" in html and "TCGA-OV" in html
    assert f">1/{TOTALS['CPTAC-UCEC']}<" in html      # done / total cell
    assert "Recent slides" in html and "Now" in html
    txt = (d / "status.txt").read_text().splitlines()
    assert len(txt) == 2                              # summary + cohort line
    assert "CPTAC-UCEC 1/577" in txt[1]


def test_concurrent_workers_do_not_lose_writes():
    t, d = _fresh()
    errs = []

    def worker(n):
        try:
            for k in range(40):
                key = f"TCGA-UCEC__sim{n}__{k}"
                t.start(key, k, 10_000_000)
                t.finish(key, 100, 120, 3.0, 10_000_000)
        except Exception as exc:  # noqa: BLE001 - the point is to catch any race
            errs.append(repr(exc))

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()

    st = json.loads((d / "progress.json").read_text())   # must still be valid JSON
    assert not errs, errs[:3]
    assert st["done"] == 200
    assert st["cohorts"]["TCGA-UCEC"]["done"] == 200
    assert len(list(d.glob(".*.tmp"))) == 0             # no temp files left behind


def test_explicit_cohort_overrides_patient_key():
    """GDC jobs are keyed by bare patient id; the job's cohort must win."""
    t, d = _fresh()
    t.start("TCGA-BI-A20A", 1, 100, "TCGA-UCEC")
    t.finish("TCGA-BI-A20A", 10, 12, 1.0, 100, "TCGA-UCEC")
    t.start("TCGA-13-1488", 2, 100, "TCGA-OV")
    t.fail("TCGA-13-1488", "boom", "TCGA-OV")
    st = json.loads((d / "progress.json").read_text())
    assert st["cohorts"]["TCGA-UCEC"]["done"] == 1
    assert st["cohorts"]["TCGA-OV"]["failed"] == 1
    assert st["cohorts"].get("unspecified", {}).get("done", 0) == 0


def test_rates_are_clamped_at_start():
    t, d = _fresh()
    t.start("CPTAC-UCEC__x__1", 1, 10)
    t.finish("CPTAC-UCEC__x__1", 5, 6, 0.1, 10)
    st = json.loads((d / "progress.json").read_text())
    assert st["slides_per_min"] == 0.0 and st["throughput_mb_s"] == 0.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
    print("all progress tests passed")
