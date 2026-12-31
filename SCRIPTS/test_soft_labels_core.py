"""Testes do núcleo do Estágio 3. Rodam com pytest ou direto: python3 test_soft_labels_core.py"""
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import soft_labels_core as core
from soft_labels_core import (Centroids, check_compatible, centroid_mask, compute_centroids, entropy_stats,
                              infer_soft_labels, label_smoothing, make_stratified_split, output_csv_name,
                              run_config, shannon_entropy, soft_labels, validate_soft_output, write_csv_safe,
                              load_reference_dataset, discover_models, select_configs, enrich_config)

E0, E1 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
CENT = Centroids(nontoxic=E0, toxic=E1, metadata={"metric": "cosine", "model_name": "m"})


# ---------- matemática
def test_entropy_bounds_and_normalization():
    assert abs(shannon_entropy([0.5, 0.5]) - math.log(2)) < 1e-12
    assert shannon_entropy([1.0, 0.0]) == 0.0
    assert abs(shannon_entropy([0.5, 0.5], normalize=True) - 1.0) < 1e-12


def test_softmax_matches_manual_value_and_order():
    # x = e0: d_ntox = 0, d_tox = 1 (cosseno) -> P(tóxico) = 1/(1+e)
    r = soft_labels(np.array([E0]), CENT, T=1.0)
    assert abs(r["p_toxic"][0] - 1 / (1 + math.e)) < 1e-9
    assert abs(r["p_nontoxic"][0] + r["p_toxic"][0] - 1) < 1e-12
    assert r["p_nontoxic"][0] > r["p_toxic"][0]          # ordem [não tóxico, tóxico]


def test_equidistant_point_is_maximally_uncertain():
    r = soft_labels(np.array([[1.0, 1.0] / np.sqrt(2)]), CENT, T=0.3)
    assert abs(r["p_toxic"][0] - 0.5) < 1e-9
    assert abs(r["entropy"][0] - math.log(2)) < 1e-9
    assert r["distance_margin"][0] < 1e-9


def test_extreme_distances_stay_finite_and_normalized():
    far = np.array([[-1.0, 0.0], [0.0, -1.0], [1e3, 1e3]])
    cent = Centroids(nontoxic=E0, toxic=E1, metadata={"metric": "euclidean"})
    r = soft_labels(far, cent, T=0.05, metric="euclidean")
    assert np.isfinite(r["p_toxic"]).all()
    assert np.allclose(r["p_toxic"] + r["p_nontoxic"], 1.0)


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "a", None])
def test_invalid_temperature_rejected(bad):
    with pytest.raises(ValueError):
        soft_labels(np.array([E0]), CENT, T=bad)


def test_label_smoothing_formula_from_prompt():
    pn, pt = label_smoothing([1, 0], epsilon=0.1)
    assert np.allclose(pt, [0.95, 0.05]) and np.allclose(pn, [0.05, 0.95])
    assert np.allclose(pn + pt, 1.0)
    pn0, pt0 = label_smoothing([1, 0], epsilon=0.0)
    assert np.allclose(pt0, [1.0, 0.0])


# ---------- centroides e vazamento
def test_centroids_require_both_classes():
    with pytest.raises(ValueError, match="pelo menos um exemplo de cada classe"):
        compute_centroids(np.array([E0, E0]), [0, 0])


def test_centroid_mask_excludes_validation_test_and_augmented():
    df = pd.DataFrame({"label_original": [0, 1, 0, 1, 0, 1],
                       "split": ["train", "train", "validation", "test", "train", "train"],
                       "type": ["original", "original", "original", "original", "hard_negative", "hard_positive"]})
    m = centroid_mask(df, include_augmented=False)
    assert m.tolist() == [True, True, False, False, False, False]


def test_centroids_do_not_change_when_validation_or_test_rows_change():
    """Teste de vazamento: alterar embeddings/rótulos de validação/teste não pode mexer nos centroides."""
    rng = np.random.RandomState(0)
    train_x = rng.randn(20, 4); train_y = np.array([0, 1] * 10)
    df = pd.DataFrame({"label_original": np.r_[train_y, [0, 1, 0]],
                       "split": ["train"] * 20 + ["validation", "test", "validation"],
                       "type": "original"})
    emb_a = np.vstack([train_x, rng.randn(3, 4)])
    emb_b = emb_a.copy(); emb_b[20:] += 1000.0
    ca = compute_centroids(emb_a[centroid_mask(df)], df.loc[centroid_mask(df), "label_original"]).array
    cb = compute_centroids(emb_b[centroid_mask(df)], df.loc[centroid_mask(df), "label_original"]).array
    assert np.allclose(ca, cb)


def test_missing_split_column_raises():
    df = pd.DataFrame({"label_original": [0, 1]})
    with pytest.raises(ValueError, match="split"):
        centroid_mask(df)


def test_missing_class_in_train_raises():
    df = pd.DataFrame({"label_original": [1, 1], "split": ["train", "train"], "type": ["original"] * 2})
    with pytest.raises(ValueError, match="classe 0"):
        centroid_mask(df)


def test_centroid_file_roundtrip_and_no_silent_overwrite():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.npz"
        CENT.save(p)
        loaded = Centroids.load(p)
        assert np.allclose(loaded.array, CENT.array) and loaded.metadata["model_name"] == "m"
        with pytest.raises(FileExistsError):
            CENT.save(p)


# ---------- validações de entrada
def test_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="dimensão incompatível"):
        soft_labels(np.ones((2, 3)), CENT)


def test_nan_embedding_raises():
    with pytest.raises(ValueError, match="NaN"):
        soft_labels(np.array([[np.nan, 0.0]]), CENT)


def test_empty_input_returns_empty_not_crash():
    r = soft_labels(np.empty((0, 2)), CENT)
    assert all(len(v) == 0 for v in r.values())
    out = infer_soft_labels([], lambda t: np.zeros((len(t), 2)), CENT)
    assert len(out) == 0 and "soft_label_toxic" in out.columns


def test_infer_flags_empty_text_and_keeps_alignment():
    def enc(texts):
        return np.array([E1 for _ in texts])
    out = infer_soft_labels(["oi", "", "   ", None], enc, CENT, T=1.0)
    assert out["valid"].tolist() == [True, False, False, False]
    assert out.loc[0, "soft_label_toxic"] > 0.5
    assert out.loc[1:, "soft_label_toxic"].isna().all()


def test_checkpoint_compatibility_blocks_mixed_models():
    with pytest.raises(ValueError, match="foram calculados com"):
        check_compatible(CENT, model_name="outro-modelo")
    with pytest.raises(ValueError, match="dim"):
        check_compatible(CENT, dim=768)


def test_missing_checkpoint_directories_are_reported_not_fatal():
    with tempfile.TemporaryDirectory() as td:
        t = discover_models(td)
        assert (t["status"] == "missing").all() and len(t) == len(core.MODEL_CONFIGS)


def test_select_configs_modes():
    found = ["minilm", "bgem3"]
    ready, missing = select_configs("single", None, found)
    assert [c["name"] for c in ready] == ["minilm"]
    ready, missing = select_configs("selected", ["bgem3", "e5_base"], found)
    assert [c["name"] for c in ready] == ["bgem3"] and missing == ["e5_base"]
    with pytest.raises(ValueError, match="desconhecidos"):
        select_configs("selected", ["nao_existe"], found)


def test_enrich_config_keeps_unknown_when_meta_absent():
    cfg = enrich_config({"name": "x"}, None)
    assert cfg["loss"] == "unknown" and cfg["only_curated_generated"] == "unknown"
    cfg2 = enrich_config({"name": "x"}, {"config": {"loss": "mnrl", "pair_scheme": "spec"}})
    assert cfg2["loss"] == "mnrl" and cfg2["pair_scheme"] == "spec" and cfg2["hard_oversample"] == "unknown"


# ---------- dados
def test_load_reference_reports_dropped_rows():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "d.csv"
        pd.DataFrame({"text": ["a", "", None, "b", "b", "c"], "label": [0, 1, 1, 2, 1, 1]}).to_csv(p, index=False)
        d, rep = load_reference_dataset(p)
        assert rep["rows_empty_text"] == 2 and rep["rows_invalid_label"] == 1
        assert len(d) == rep["rows_final"] and set(d["label_original"]) == {0, 1}


def test_stratified_split_does_not_cross_groups():
    df = pd.DataFrame({"text": [f"t{i}" for i in range(40)] + [f"aug{i}" for i in range(40)],
                       "label_original": [i % 2 for i in range(40)] * 2,
                       "original_text": [f"g{i}" for i in range(40)] * 2})
    s = make_stratified_split(df, seed=1)
    assert (s.groupby("original_text")["split"].nunique() == 1).all()
    assert set(s["split"]) == {"train", "validation", "test"}


# ---------- saída e pipeline
def test_output_name_and_safe_write():
    assert output_csv_name("minilm_supcon_intent_os3_curFalse", 1.0) == "told_br_soft_labels_minilm_supcon_intent_os3_curFalse_T1.0.csv"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.csv"
        write_csv_safe(pd.DataFrame({"a": [1]}), p)
        with pytest.raises(FileExistsError):
            write_csv_safe(pd.DataFrame({"a": [2]}), p)


def test_validate_soft_output_catches_bad_rows():
    bad = pd.DataFrame({"soft_label_toxic": [0.7], "soft_label_nontoxic": [0.7], "label_original": [1]})
    with pytest.raises(ValueError, match="soma"):
        validate_soft_output(bad, 1)


def test_entropy_stats_keys_present_and_thresholds_distinct():
    s = entropy_stats(np.array([0.1, 0.4, 0.6, 0.69]))
    for k in ("std_entropy", "p25_entropy", "p75_entropy", "p90_entropy", "p95_entropy",
              "pct_entropy_gt_0.5", "pct_entropy_gt_0.69", "pct_entropy_norm_gt_0.5"):
        assert k in s
    assert s["pct_entropy_gt_0.5"] == 50.0


def _synthetic_df(n=60, seed=0):
    rng = np.random.RandomState(seed)
    y = np.array([0, 1] * (n // 2))
    emb = rng.randn(n, 8) * 0.1
    emb[y == 1, 0] += 1.0
    emb[y == 0, 1] += 1.0
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    df = pd.DataFrame({"text": [f"t{i}" for i in range(n)], "label_original": y,
                       "type": "original", "original_text": [f"t{i}" for i in range(n)]})
    df = make_stratified_split(df, seed=seed)
    return df, emb


def test_run_config_end_to_end_writes_named_csvs_and_refuses_overwrite():
    df, emb = _synthetic_df()
    cfg = {"name": "synthetic", "loss": "supcon", "pair_scheme": "intent", "hard_oversample": 3,
           "only_curated_generated": False}
    with tempfile.TemporaryDirectory() as td:
        res = run_config(df, emb, cfg, td, temperatures=[0.5, 1.0, 2.0, 5.0, 0.1], eps=0.1)
        names = sorted(Path(f).name for f in res["csv_files"])
        assert "told_br_soft_labels_synthetic_supcon_intent_os3_curFalse_T1.0.csv" in names
        assert len(names) == 5
        out = pd.read_csv(res["csv_files"][0])
        for c in ("text", "label_original", "soft_label_toxic", "soft_label_nontoxic", "entropy", "split", "temperature"):
            assert c in out.columns
        assert np.allclose(out["soft_label_toxic"] + out["soft_label_nontoxic"], 1.0)
        assert (res["summary"]["grid"] == "baseline").sum() == 1
        with pytest.raises(FileExistsError):
            run_config(df, emb, cfg, td, temperatures=[1.0])
        assert res["centroids"].metadata["n_nontoxic"] > 0


def test_run_config_rejects_misaligned_embeddings():
    df, emb = _synthetic_df()
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError, match="embeddings"):
            run_config(df, emb[:-1], {"name": "x"}, td)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
