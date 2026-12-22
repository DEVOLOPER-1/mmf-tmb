import json
import tarfile

import numpy as np
import polars as pl
import pytest

from mmf_tmb.proposed import data as proposed_data
from mmf_tmb.proposed.data import from_log, to_log
from mmf_tmb.proposed.explain import (
    compute_shap_attribution,
    export_feature_stability,
    plot_bilevel_convergence,
    plot_parity_scatter,
)
from mmf_tmb.proposed.head import (
    DEFAULT_HEAD,
    PHI_DIM,
    PHI_DIM_HOVER,
    decode,
    encode,
    fit_predict_batched,
)
from mmf_tmb.proposed.hovernet import (
    HOVERNET_DIM,
    HOVERNET_FEATURES,
    aggregate_hovernet_jsons,
    load_hovernet_dir,
    load_hovernet_table,
)
from mmf_tmb.proposed.pipeline import ARMS, RunConfig, run_arm
from mmf_tmb.proposed.report import fold_summary, run_and_write, score, write_cross_arm_tables
from mmf_tmb.proposed.stats import (
    backbone_share,
    friedman,
    holm,
    jaccard_stability,
    paired_vs_reference,
)
from tests.synthetic import make_dataset

CFG = RunConfig(budget=12, prefilter_k=8, inner_k=3, search_epochs=15, final_epochs=30, cycles=1)


def splits_frame(data):
    return pl.DataFrame({
        "patient_id": data.patient_ids.tolist(),
        "role": data.role.tolist(),
        "fold": data.fold.tolist(),
    })  # fmt: skip


@pytest.mark.parametrize(
    "arm",
    [
        "vanilla",
        "filter",
        "transfer_l2sp",
        "fs_aco",
        "fs_gsk",
        "fs_imowoa",
        "fs_emofs",
        "fs_aga",
        "fs_bgwo2",
        "fs_agsk",
        "hp_pso",
        "hp_gwo",
        "hp_gsk",
        "hp_agsk",
        "bilevel_gwo",
        "bilevel_gsk",
        "bilevel_aco",
        "bilevel_imowoa",
        "bilevel_agsk",
        "control_fs_random",
        "control_hp_random",
    ],
)
def test_arm_covers_every_patient_once_and_scores(arm):
    data = make_dataset()
    out = run_arm(ARMS[arm], data, CFG)
    expected_evals = CFG.budget if ARMS[arm].mask_search or ARMS[arm].head_search else 0
    assert {report.search_evals for report in out.reports.values()} == {expected_evals}
    assert out.preds["patient_id"].n_unique() == len(data.patient_ids)
    assert out.preds.height == len(data.patient_ids)
    assert np.isfinite(out.preds["y_score"].to_numpy()).all()
    scores = score(out.preds, splits_frame(data), n_boot=20)
    assert set(scores["folds"]) == {f"fold_{k}" for k in range(5)}
    assert "spearman" in scores["external_test"]["metrics"] or scores["external_test"]["metrics"]
    assert len(fold_summary(scores)) > 0


def test_nic_arm_recovers_signal_better_than_noise():
    data = make_dataset()
    out = run_arm(ARMS["fs_gwo"], data, RunConfig(budget=60, prefilter_k=12, inner_k=3,
                                                   search_epochs=40, final_epochs=80))  # fmt: skip
    ext = out.preds.filter(out.preds["source"] == "external_test")
    y, s = ext["y_true"].to_numpy(), ext["y_score"].to_numpy()
    assert np.corrcoef(np.argsort(np.argsort(y)), np.argsort(np.argsort(s)))[0, 1] > 0.3


def test_log_transform_round_trip_and_decode_ranges():
    t = np.array([0.0, 1.2, 9.9, 250.0])
    assert np.allclose(from_log(to_log(t)), t, atol=1e-9)
    lo, hi = decode(np.zeros(PHI_DIM)), decode(np.ones(PHI_DIM))
    assert lo.hidden == 16 and hi.hidden == 256
    assert lo.lr == pytest.approx(10 ** -4.5) and hi.lr == pytest.approx(1e-2)
    assert lo.dropout == pytest.approx(0.05) and hi.dropout == pytest.approx(0.70)


def test_stats_helpers():
    per_fold = {"a": [0.1, 0.2, 0.3, 0.4, 0.5], "b": [0.2, 0.3, 0.4, 0.5, 0.6],
                "c": [0.0, 0.1, 0.2, 0.3, 0.4]}  # fmt: skip
    stat, p = friedman(per_fold)
    assert stat > 0 and 0 <= p <= 1
    adj = paired_vs_reference(per_fold, "a")
    assert set(adj) == {"b", "c"} and all(0 <= v <= 1 for v in adj.values())
    assert holm({"x": 0.01, "y": 0.04})["y"] >= 0.04
    assert jaccard_stability([np.array([1, 2, 3]), np.array([1, 2, 3])]) == 1.0
    share = backbone_share(np.array([0, 1, 5]), [slice(0, 4), slice(4, 8)], ["a", "b"])
    assert share == {"a": pytest.approx(2 / 3), "b": pytest.approx(1 / 3)}


def test_encode_decode_round_trip_with_hovernet():
    p4 = encode(DEFAULT_HEAD, has_hovernet=False)
    assert p4.shape == (PHI_DIM,)
    d4 = decode(p4, has_hovernet=False)
    assert d4.hidden == DEFAULT_HEAD.hidden
    assert d4.dropout == pytest.approx(DEFAULT_HEAD.dropout)
    assert d4.lr == pytest.approx(DEFAULT_HEAD.lr, rel=1e-5)
    assert d4.weight_decay == pytest.approx(DEFAULT_HEAD.weight_decay, rel=1e-5)

    p5 = encode(DEFAULT_HEAD, has_hovernet=True)
    assert p5.shape == (PHI_DIM_HOVER,)
    d5 = decode(p5, has_hovernet=True)
    assert d5.alpha_hover == pytest.approx(1.0, rel=1e-5)
    assert p5 == pytest.approx([0.5, 0.2308, 0.3908, 0.7143, 0.5], abs=5e-4)

    lo = decode(np.zeros(PHI_DIM_HOVER), has_hovernet=True)
    hi = decode(np.ones(PHI_DIM_HOVER), has_hovernet=True)
    assert (lo.dropout, lo.lr, lo.weight_decay, lo.alpha_hover) == pytest.approx(
        (0.05, 10**-4.5, 1e-7, 0.1)
    )
    assert (hi.dropout, hi.lr, hi.weight_decay, hi.alpha_hover) == pytest.approx(
        (0.70, 1e-2, 1.0, 10.0)
    )


def test_fit_predict_batched_recovers_linear_signal():
    rng = np.random.default_rng(42)
    x_tr = rng.normal(size=(80, 12)).astype(np.float32)
    y_tr = (1.5 * x_tr[:, 0] - 0.8 * x_tr[:, 1]).astype(np.float32)
    x_es = rng.normal(size=(20, 12)).astype(np.float32)
    y_es = (1.5 * x_es[:, 0] - 0.8 * x_es[:, 1]).astype(np.float32)
    x_va = rng.normal(size=(30, 12)).astype(np.float32)
    y_va = (1.5 * x_va[:, 0] - 0.8 * x_va[:, 1]).astype(np.float32)

    masks = np.array([[True] * 12, [False, False] + [True] * 10], dtype=bool)
    preds = fit_predict_batched(
        [x_tr], [y_tr], [x_es], [y_es], [x_va], masks, [DEFAULT_HEAD, DEFAULT_HEAD],
        max_epochs=100, seed=0,
    )
    mae_good = float(np.mean(np.abs(preds[0][0] - y_va)))
    mae_bad = float(np.mean(np.abs(preds[1][0] - y_va)))
    assert mae_good < mae_bad


def test_hovernet_aggregation_csv_dir_and_fusion_load(tmp_path):
    # 1. Raw HoVer-Net JSON -> 20-d vector
    jdir = tmp_path / "TCGA-AA-1001-01Z-00-DX1" / "json"
    jdir.mkdir(parents=True)
    nuc_json = {
        "nuc": {
            "1": {"type": 1, "contour": [[0, 0], [4, 0], [4, 4], [0, 4]]},
            "2": {"type": 2, "contour": [[10, 10], [16, 10], [16, 14], [10, 14]]},
        }
    }
    jf = jdir / "0_0.json"
    jf.write_text(json.dumps(nuc_json), encoding="utf-8")
    vec = aggregate_hovernet_jsons([jf])
    assert vec.shape == (HOVERNET_DIM,)
    assert vec[0] == pytest.approx(0.5) and vec[1] == pytest.approx(0.5)
    assert vec[5] > 0.0  # area

    # 2. cell_vec.json + json.tar.gz + zero-nuclei drop + multi-slide mean pooling
    s2 = tmp_path / "TCGA-AA-1001-01Z-00-DX2"
    s2.mkdir()
    (s2 / "cell_vec.json").write_text(
        json.dumps({"patient_id": "TCGA-AA-1001", "barcode": s2.name, "features": (vec * 3.0).tolist()}),
        encoding="utf-8",
    )
    s3 = tmp_path / "TCGA-AA-1002-01Z-00-DX1"
    s3.mkdir()
    with tarfile.open(s3 / "json.tar.gz", "w:gz") as tf:
        tf.add(jf, arcname="0_0.json")
    s_empty = tmp_path / "TCGA-AA-1003-01Z-00-DX1"
    s_empty.mkdir()
    (s_empty / "cell_vec.json").write_text(
        json.dumps({"patient_id": "TCGA-AA-1003", "features": [0.0] * 20}),
        encoding="utf-8",
    )

    hv_df = load_hovernet_dir(tmp_path, index_path=None)
    assert set(hv_df["patient_id"].to_list()) == {"TCGA-AA-1001", "TCGA-AA-1002"}
    assert list(hv_df.columns[1:]) == list(HOVERNET_FEATURES)
    # Multi-slide mean pooling: (vec + 3*vec)/2 = 2*vec
    p1_area = hv_df.filter(pl.col("patient_id") == "TCGA-AA-1001")["hv_morph_area"].item()
    assert p1_area == pytest.approx(float(vec[5] * 2.0), rel=1e-4)

    # 3. cell_features.csv (ID, f1..f20)
    csv_p = tmp_path / "cell_features.csv"
    pl.DataFrame(
        {"ID": ["TCGA-AA-1001-01Z-00-DX1", "TCGA-AA-1003"], **{f"f{i + 1}": [float(vec[i]), 0.0] for i in range(20)}}
    ).write_csv(csv_p)
    from_csv = load_hovernet_table(csv_p, index_path=None)
    assert from_csv["patient_id"].to_list() == ["TCGA-AA-1001"]


def test_run_and_write_resume_cross_arm_and_explain(tmp_path):
    data = make_dataset(widths={"a": 10, "hovernet": 20})
    data.cohort = np.array(
        ["TCGA-UCEC"] * 60 + ["TCGA-OV"] * 40 + ["TCGA-UCEC"] * 20 + ["CPTAC-UCEC"] * 24
    )
    splits_p = tmp_path / "splits.csv"
    pl.DataFrame(
        {
            "patient_id": data.patient_ids.tolist(),
            "cohort": data.cohort.tolist(),
            "tmb": data.tmb.tolist(),
            "role": data.role.tolist(),
            "fold": data.fold.tolist(),
        }
    ).write_csv(splits_p)
    emb_p = tmp_path / "emb.parquet"
    emb_dict = {"patient_id": data.patient_ids.tolist()}
    for j, name in enumerate(data.feature_names):
        emb_dict[name] = data.X[:, j]
    pl.DataFrame(emb_dict).write_parquet(emb_p)

    loaded = proposed_data.load(
        emb_p, splits_p, widths={"a": 10}, hovernet=emb_p, index_path=None
    )
    assert loaded.has_hovernet and loaded.X.shape[1] == 30

    out_dir = tmp_path / "runs"
    r1 = run_and_write(
        ARMS["filter"], loaded, CFG, out_dir, splits_p, emb_p, n_boot=20, collect_shap=True
    )
    assert r1["resumed"] is False
    assert "development" in r1["scores"] and "development_ucec" in r1["scores"]
    # Strict valid JSON check (no NaN tokens)
    raw_json = (out_dir / "filter" / "scores.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    # Second call resumes from cache BOTH without and with collect_shap=True
    r1_cached = run_and_write(
        ARMS["filter"], loaded, CFG, out_dir, splits_p, emb_p, n_boot=20, collect_shap=True
    )
    assert r1_cached["resumed"] is True
    assert r1_cached["shap_mod_df"].height > 0 and r1_cached["shap_feat_df"].height > 0

    r2 = run_and_write(ARMS["hovernet_only"], loaded, CFG, out_dir, splits_p, emb_p, n_boot=20)
    r3 = run_and_write(ARMS["fs_imowoa"], loaded, CFG, out_dir, splits_p, emb_p, n_boot=20)
    manifest_imowoa = json.loads((out_dir / "fs_imowoa" / "run_manifest.json").read_text(encoding="utf-8"))
    assert any(c["doi"] == "10.1038/s41598-024-75842-y" for c in manifest_imowoa["citations"])
    assert manifest_imowoa["phi_bounds"]["hidden_choices"] == [16, 32, 64, 128, 256]
    assert manifest_imowoa["phi_bounds"]["default_u0"][0] == pytest.approx(0.5)
    assert manifest_imowoa["target_transform"] == CFG.target_transform
    assert manifest_imowoa["max_cap"]["final"] == pytest.approx(
        2 * loaded.tmb[loaded.rows(role="development")].max()
    )
    saved_report = json.loads((out_dir / "filter" / "fit_reports.json").read_text(encoding="utf-8"))
    assert saved_report["final"]["n_selected_total"] == saved_report["final"]["n_selected"]
    score_payload = json.loads((out_dir / "filter" / "scores.json").read_text(encoding="utf-8"))
    assert "threshold_youden" in score_payload["external_test"]
    assert "mae_y" in score_payload["external_test"]["metrics"]
    assert "mae_tmb" in score_payload["external_test"]["metrics"]
    results = {"filter": r1_cached, "hovernet_only": r2, "fs_imowoa": r3}
    summary_df, paired_df = write_cross_arm_tables(results, out_dir)
    assert (out_dir / "ablation_results_summary.csv").is_file()
    assert (out_dir / "paired_vs_reference.csv").is_file()
    assert summary_df.height == 3 and paired_df.height == 2

    stab_df = export_feature_stability({k: v["reports"] for k, v in results.items()}, loaded, out_dir)
    assert stab_df.height > 0 and (out_dir / "selected_feature_stability.csv").is_file()

    shap_df = compute_shap_attribution(
        {},
        loaded,
        out_dir,
        cached_mod_dfs=[r1_cached["shap_mod_df"]],
        cached_feat_dfs=[r1_cached["shap_feat_df"]],
    )
    assert shap_df.height > 0
    assert (out_dir / "shap_modality_attribution.csv").is_file()
    assert (out_dir / "shap_beeswarm_bar.png").is_file()

    assert plot_bilevel_convergence(results, out_dir).is_file()
    preds_map = {k: pl.read_csv(out_dir / k / "patient_preds.csv") for k in results}
    assert plot_parity_scatter(preds_map, out_dir).is_file()


def test_dataset_unknown_cohort_not_truncated_and_hovernet_cptac_and_dir_merge(tmp_path):
    from mmf_tmb.proposed.data import Dataset
    from mmf_tmb.proposed.hovernet import (
        RAW_HOVERNET_COLS,
        canonical_patient_id,
        load_hovernet_dir,
    )

    ds = Dataset(
        patient_ids=np.array(["P0", "P1"]),
        X=np.zeros((2, 4), dtype=np.float32),
        tmb=np.array([1.0, 2.0]),
        role=np.array(["development", "development"]),
        fold=np.array([0, 1]),
        blocks=[slice(0, 4)],
        block_names=["uni"],
    )
    assert list(ds.cohort) == ["UNKNOWN", "UNKNOWN"]

    assert canonical_patient_id("C3L-00006-21", {"C3L-00006": "C3L-00006"}) == "C3L-00006"
    assert canonical_patient_id("C3N-00151-21", None) == "C3N-00151"

    # Directory containing both cell_features.csv (2 slides) and 1 per-slide subfolder merges both
    sub = tmp_path / "TCGA-AA-0001-01Z-00-DX1"
    sub.mkdir()
    (sub / "cell_vec.json").write_text(
        json.dumps({"patient_id": "TCGA-AA-0001", "features": [0.2] * 20}), encoding="utf-8"
    )
    csv_df = pl.DataFrame(
        {
            "ID": ["TCGA-AA-0001", "C3L-00006-21"],
            **{c: [0.9, 0.5] for c in RAW_HOVERNET_COLS},
        }
    )
    csv_df.write_csv(tmp_path / "cell_features.csv")
    merged = load_hovernet_dir(tmp_path, index_path=None)
    assert set(merged["patient_id"].to_list()) == {"TCGA-AA-0001", "C3L-00006"}
    # Subdirectory entry takes precedence over CSV for TCGA-AA-0001
    row1 = merged.filter(pl.col("patient_id") == "TCGA-AA-0001")
    assert np.isclose(row1["hv_prop_neoplastic"][0], 0.2)
