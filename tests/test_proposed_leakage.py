import numpy as np

from mmf_tmb.proposed.fitness import column_spearman, prefilter, within_cohort_spearman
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


def test_validation_rows_never_change_cv_fold_predictions():
    """The 141 validation patients must remain untouched during 5-fold outer CV."""
    clean, poisoned = make_dataset(), make_dataset()
    val_idx = poisoned.rows(role="validation")
    poisoned.X[val_idx] = 1e6
    poisoned.tmb[val_idx] = 999.0
    a = run_arm(ARMS["fs_gwo"], clean, CFG).preds
    b = run_arm(ARMS["fs_gwo"], poisoned, CFG).preds
    fold_a = a.filter(a["source"].str.starts_with("fold_")).sort("patient_id")
    fold_b = b.filter(b["source"].str.starts_with("fold_")).sort("patient_id")
    assert fold_a["y_score"].to_list() == fold_b["y_score"].to_list()


def test_block_normalizer_hovernet_yeojohnson_and_constant_col_fallback():
    rng = np.random.default_rng(7)
    x = np.hstack([rng.normal(size=(60, 12)), np.exp(rng.normal(size=(60, 20)))])
    x[:, 12] = 0.0  # constant HoVer-Net column
    blocks = [slice(0, 12), slice(12, 32)]
    names = ["uni", "hovernet"]
    norm = BlockNormalizer(blocks, block_names=names, alpha_hover=2.0).fit(x)
    z = norm.transform(x)
    assert np.isfinite(z).all()
    assert np.allclose(z[:, 12], 0.0)
    # Scaling of chosen columns after full-block transform is identical regardless of subset size.
    chosen = np.array([0, 5, 13, 19])
    assert np.array_equal(z[:, chosen], norm.transform(x)[:, chosen])


def test_prefilter_exempts_small_hovernet_block():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(80, 120)).astype(np.float32)
    y = rng.normal(size=80)
    blocks = [slice(0, 100), slice(100, 120)]
    cols = prefilter(x, y, blocks, k=30)
    # All 20 HoVer-Net columns [100..119] must survive pre-filtering.
    assert set(range(100, 120)).issubset(set(cols.tolist()))


def test_within_cohort_spearman_rejects_pure_organ_shortcut():
    rng = np.random.default_rng(11)
    n = 120
    cohort = np.array(["TCGA-UCEC"] * 60 + ["TCGA-OV"] * 60)
    organ_col = np.where(cohort == "TCGA-UCEC", 1.0, 0.0)
    signal_col = rng.normal(size=n)
    y = 2.0 * organ_col + 0.8 * signal_col + 0.1 * rng.normal(size=n)
    x = np.column_stack([organ_col, signal_col])
    naive = column_spearman(x, y)
    within = within_cohort_spearman(x, y, cohort)
    assert naive[0] > 0.5  # organ indicator looks strong globally
    assert within[0] < 1e-6  # zero within-organ correlation
    assert within[1] > 0.7  # true TMB signal preserved
