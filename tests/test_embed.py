import numpy as np
import pandas as pd
from shapely.affinity import rotate
from shapely.geometry import box

from quadras.embed import (DEFAULTS, aligned_crop, auc, build_reference, group_folds, knn_score, l2n,
                           logreg_fit, merged_cfg, pool, random_negative_sites, score_reference_and_queries)
from quadras.verify import obb_frame


def test_defaults_off_and_merge_keeps_nested_defaults():
    assert DEFAULTS["enabled"] is False
    e = merged_cfg({"enabled": True, "negatives": {"random": 10}})
    assert e["enabled"] and e["negatives"]["random"] == 10 and e["negatives"]["rejected"] is True
    assert merged_cfg(None)["method"] == "knn"


def test_aligned_crop_rotates_long_axis_to_horizontal():
    # imagem 60 m a 0,12 m/px com uma barra branca de 30 x 4 m girada 35°
    import cv2
    n = 500
    img = np.zeros((n, n, 3), np.uint8)
    bar = rotate(box(15, 28, 45, 32), 35, origin=(30, 30))
    pts = np.array([(x / 0.12, (60 - y) / 0.12) for x, y in bar.exterior.coords], np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255))
    center, u, L, S = obb_frame(bar)
    crop = aligned_crop(img, (0, 0, 60, 60), center, u, 40.0, 224)
    assert crop.shape == (224, 224, 3)
    m = crop[..., 0] > 128
    rows, cols = m.any(1).sum(), m.any(0).sum()
    assert cols > 4 * rows        # barra ficou horizontal
    assert abs(cols * 40 / 224 - 30) < 2


def test_pool_is_unit_norm():
    raw = np.random.default_rng(0).normal(size=(5, 8))
    for how in ("cls", "mean", "both"):
        x = pool(raw, how)
        assert np.allclose(np.linalg.norm(x, axis=1), 1)
    assert pool(raw, "cls").shape[1] == 4 and pool(raw, "both").shape[1] == 8


def test_knn_score_prefers_positive_cluster():
    rng = np.random.default_rng(0)
    P = l2n(rng.normal([5, 0, 0], 0.3, (30, 3)))
    N = l2n(rng.normal([0, 5, 0], 0.3, (30, 3)))
    q = l2n(np.array([[5.0, 0.2, 0], [0.1, 5.0, 0]]))
    s = knn_score(q, P, N, 5)
    assert s[0] > 0 > s[1]


def test_logreg_separates():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(1, 0.5, (50, 4)), rng.normal(-1, 0.5, (80, 4))])
    y = np.r_[np.ones(50), np.zeros(80)]
    w, b = logreg_fit(X, y, 1e-3)
    assert auc((X @ w + b)[y == 1], (X @ w + b)[y == 0]) > 0.98


def test_group_folds_keep_cells_together():
    groups = ["a", "a", "b", "c", "c", "c", "d"]
    f = group_folds(groups, 3, 0)
    assert f[0] == f[1] and f[3] == f[4] == f[5]


def test_oof_scores_do_not_see_own_group():
    # um item positivo isolado num grupo só seu: fora da dobra ele não vê a si mesmo
    rng = np.random.default_rng(2)
    Xp = l2n(rng.normal([5, 0, 0], 0.2, (20, 3)))
    Xn = l2n(rng.normal([0, 5, 0], 0.2, (20, 3)))
    odd = l2n(np.array([[0.0, 0.0, 1.0]]))
    Xr = np.vstack([Xp, Xn, odd])
    yr = np.r_[np.ones(20), np.zeros(20), 1].astype(int)
    groups = [f"p{i}" for i in range(20)] + [f"n{i}" for i in range(20)] + ["odd"]
    e = {**DEFAULTS, "k": 1, "folds": 5}
    oof, q = score_reference_and_queries(Xr, yr, groups, Xp[:2], e, 0)
    assert abs(oof[-1]) < 0.5          # sem ver a si mesmo, o ponto estranho não tem nota alta
    assert (q > 0.5).all()


def test_build_reference_excludes_audit_cells():
    cand = pd.DataFrame({"cell_id": ["a", "a", "b", "c", "c"], "iou_osm": [0.5, 0.0, 0.6, 0.0, 0.0],
                         "score": [0.9, 0.06, 0.8, 0.07, 0.5]})
    f = pd.DataFrame({"verify_reason": ["linhas", "poliesportiva?", "linhas", "cor_estranha", "linhas"]})
    dist = pd.Series([0, 500, 0, 500, 500.0])
    e = merged_cfg({"negatives": {"lowscore_max": 0.1}})
    lab = build_reference(cand, f, dist, {"b"}, e)
    assert lab.tolist()[:2] == [1, 0] and np.isnan(lab[2]) and lab[3] == 0 and np.isnan(lab[4])


def test_random_negative_sites_avoid_points():
    s = pd.DataFrame({"cell_id": ["x"], "x0": [0.0], "y0": [0.0]})
    avoid = np.array([[125.0, 125.0]])
    r = random_negative_sites(s, 50, avoid, 60, 250, 0)
    assert len(r) == 50
    assert (np.hypot(r.cx - 125, r.cy - 125) >= 60).all()
    assert np.allclose(np.hypot(r.ux, r.uy), 1)
