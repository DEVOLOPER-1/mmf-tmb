import numpy as np

from mmf_tmb.proposed.fitness import prefilter
from mmf_tmb.proposed.normalize import BlockNormalizer
from mmf_tmb.proposed.pipeline import ARMS, RunConfig, run_arm
from tests.synthetic import make_dataset

CFG = RunConfig(budget=12, prefilter_k=8, inner_k=3, search_epochs=15, final_epochs=30, cycles=1)


def test_normalizer_statistics_come_from_fit_rows_only():
    data = make_dataset()
    train = data.rows(role="development")
    norm = BlockNormalizer(data.blocks).fit(data.X[train])
    before = norm.transform(data.X[train])
    poisoned = data.X.copy()
    poisoned[data.rows(role="external_test")] = 1e6
    after = BlockNormalizer(data.blocks).fit(poisoned[train]).transform(poisoned[train])
    assert np.array_equal(before, after)


def test_prefilter_ignores_rows_it_was_not_given():
    data = make_dataset()
    train = data.rows(role="development")
    a = prefilter(data.X[train], data.y_log[train], data.blocks, 8)
    poisoned = data.X.copy()
    poisoned[data.rows(role="external_test")] = -1e6
    b = prefilter(poisoned[train], data.y_log[train], data.blocks, 8)
    assert np.array_equal(a, b)


def test_blocks_have_equal_expected_norm():
    data = make_dataset(widths={"a": 40, "b": 4})
    z = BlockNormalizer(data.blocks).fit_transform(data.X)
    norms = [float(np.mean(np.sum(z[:, b] ** 2, axis=1))) for b in data.blocks]
    assert abs(norms[0] - norms[1]) < 0.35


def test_external_rows_never_change_development_predictions():
    clean, poisoned = make_dataset(), make_dataset()
    poisoned.X[poisoned.rows(role="external_test")] = 1e6
    arm = ARMS["fs_gwo"]
    a, b = run_arm(arm, clean, CFG).preds, run_arm(arm, poisoned, CFG).preds
    fold_a = a.filter(a["source"].str.starts_with("fold_")).sort("patient_id")
    fold_b = b.filter(b["source"].str.starts_with("fold_")).sort("patient_id")
    assert fold_a["y_score"].to_list() == fold_b["y_score"].to_list()
    val_a, val_b = (x.filter(x["source"] == "validation").sort("patient_id") for x in (a, b))
    assert val_a["y_score"].to_list() == val_b["y_score"].to_list()


def test_fold_membership_follows_the_split_file():
    data = make_dataset()
    out = run_arm(ARMS["filter"], data, CFG).preds
    for k in range(5):
        got = set(out.filter(out["source"] == f"fold_{k}")["patient_id"].to_list())
        want = set(data.patient_ids[data.rows(fold=k)].tolist())
        assert got == want
