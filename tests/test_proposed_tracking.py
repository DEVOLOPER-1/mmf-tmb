"""Trackio wiring: no-op safety when disabled, one run per fold + final when enabled."""

from mmf_tmb import tracking
from mmf_tmb.proposed.pipeline import ARMS, RunConfig, run_arm
from tests.synthetic import make_dataset

CFG = RunConfig(budget=12, prefilter_k=8, inner_k=3, search_epochs=15, final_epochs=30, cycles=1)


def test_tracking_noop_when_disabled(monkeypatch):
    monkeypatch.delenv("TRACKIO_PROJECT", raising=False)
    data = make_dataset()
    out = run_arm(ARMS["vanilla"], data, CFG)  # must not raise with tracking off
    assert out.preds.height == len(data.patient_ids)


def test_run_arm_starts_one_run_per_fold_plus_final(monkeypatch):
    calls = {"start": [], "finish": 0, "keys": set()}
    monkeypatch.setattr(tracking, "available", lambda: True)
    monkeypatch.setattr(
        tracking, "start",
        lambda model, fold=None, config=None, project=None: calls["start"].append((model, fold)),
    )
    monkeypatch.setattr(
        tracking, "log", lambda metrics, step=None: calls["keys"].update(metrics.keys())
    )
    monkeypatch.setattr(
        tracking, "finish", lambda: calls.__setitem__("finish", calls["finish"] + 1)
    )
    data = make_dataset()
    run_arm(ARMS["fs_gwo"], data, CFG)
    models = [m for m, _ in calls["start"]]
    assert models.count("proposed_elf_nic-fs_gwo") == 5  # one per development fold
    assert "proposed_elf_nic-fs_gwo-final" in models
    assert calls["finish"] == 6
    assert "inner_best_fitness" in calls["keys"]
    assert "train_loss" in calls["keys"] and "val_loss" in calls["keys"]
