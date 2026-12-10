import numpy as np
import pandas as pd

from quadras.estimate import bootstrap, detector_metrics, point_estimates
from quadras.sampling import phase2a, phase2b


def _toy():
    # 2 estratos; fase 2a com detector; fase 2b com verdade
    s = pd.DataFrame({
        "cell_id": [f"c{i}" for i in range(8)],
        "stratum": ["A"] * 4 + ["C"] * 4,
        "N_h": [4] * 4 + [100] * 4, "n_h": [4] * 4 + [4] * 4,
        "y_pred": [2, 1, 0, 0, 1, 0, 0, 0],
    })
    a = s.assign(has_det=(s.y_pred > 0).astype(int))
    a["n_hd"] = a.groupby(["stratum", "has_det"]).cell_id.transform("size")
    a["m_hd"] = a["n_hd"]
    a["y_true"] = [2, 2, 1, 0, 0, 0, 0, 1]
    a["n_tp"] = [2, 1, 0, 0, 0, 0, 0, 0]
    return s, a


def test_census_audit_recovers_expansion_exactly():
    s, a = _toy()
    pe = point_estimates(s, a)
    # A em censo: total verdadeiro 5. C: média y=0.25 * 100 = 25
    assert np.isclose(pe["exp"], 5 + 25)
    # com auditoria completa, diferença == expansão
    assert np.isclose(pe["dif"], pe["exp"])
    assert np.isclose(pe["raw"], 3 + 100 * 0.25)


def test_detector_metrics():
    _, a = _toy()
    m = detector_metrics(a)
    assert np.isclose(m["precision_unweighted"], 3 / 4)
    assert np.isclose(m["recall_unweighted"], 3 / 6)


def test_bootstrap_runs():
    s, a = _toy()
    b = bootstrap(s, a, 50, 0)
    assert len(b) > 0 and set(b.columns) == {"raw", "dif", "exp"}


def test_phase_sampling_sizes():
    cells = pd.DataFrame({"cell_id": range(100), "stratum": ["A"] * 10 + ["B"] * 90})
    s = phase2a(cells, {"A": "all", "B": 20}, 0)
    assert (s.stratum == "A").sum() == 10 and (s.stratum == "B").sum() == 20
    s["y_pred"] = [1] * 15 + [0] * 15
    a = phase2b(s, 3, 4, 0)
    assert len(a) == a.groupby(["stratum", "has_det"]).m_hd.first().sum()


def test_audit_draw_is_a_single_table_with_all_rounds():
    from quadras.sampling import audit_table, draw_audit
    s = pd.DataFrame({"cell_id": range(100), "stratum": "B", "y_pred": [1] * 10 + [0] * 90})
    au = {"with_detection": 3, "without_detection": 4, "later_rounds": [{"seed": 1, "without_detection": {"B": 20}}]}
    d = draw_audit(s, au, 0)
    assert d.cell_id.is_unique and d.rodada.value_counts().to_dict() == {2: 20, 1: 7}
    a = audit_table(s, d)
    assert a.groupby("has_det").m_hd.first().to_dict() == {0: 24, 1: 3}
    assert a.groupby("has_det").n_hd.first().to_dict() == {0: 90, 1: 10}


def test_frozen_design_keeps_substrata_when_model_changes():
    s, a = _toy()
    s = s.assign(d_design=(s.y_pred > 0).astype(int))
    base = point_estimates(s, a)
    # outro detector: ŷ muda, d não. Com auditoria completa a diferença continua == expansão
    s2 = s.assign(y_pred=[3, 0, 1, 0, 0, 1, 0, 0])
    a2 = a.drop(columns="y_pred").merge(s2[["cell_id", "y_pred"]], on="cell_id")
    pe = point_estimates(s2, a2)
    assert np.isclose(pe["dif"], pe["exp"]) and np.isclose(pe["exp"], base["exp"])


def test_count_metrics_perfect_detector():
    from quadras.estimate import count_metrics
    _, a = _toy()
    a = a.assign(y_pred=a.y_true)
    m = count_metrics(a)
    assert m["cell_mae"] == 0 and np.isclose(m["recall_count_weighted"], 1)


def test_census_estimator_exact_when_audit_is_census():
    from quadras.estimate import census_bootstrap, census_estimates
    rng = np.random.default_rng(0)
    pop = pd.DataFrame({"cell_id": range(200), "stratum": ["A"] * 50 + ["B"] * 150})
    pop["y_pred"] = rng.poisson(0.5, 200)
    pop["d"] = (pop.y_pred > 0).astype(int)
    pop["y_true"] = pop.y_pred + rng.integers(0, 2, 200)
    est = census_estimates(pop[["cell_id", "stratum", "d", "y_pred"]], pop)
    assert abs(est["dif"] - pop.y_true.sum()) < 1e-9
    assert abs(est["exp"] - pop.y_true.sum()) < 1e-9
    assert est["se_dif"] == 0.0
    # com auditoria parcial: unbiased em média sobre sorteios
    vals = []
    for k in range(300):
        a = pop.loc[[i for _, g in pop.groupby(["stratum", "d"]) for i in g.sample(10, random_state=k).index]]
        vals.append(census_estimates(pop[["cell_id", "stratum", "d", "y_pred"]], a)["dif"])
    assert abs(np.mean(vals) - pop.y_true.sum()) < 0.02 * pop.y_true.sum()
    b = census_bootstrap(pop[["cell_id", "stratum", "d", "y_pred"]], a, 50, 1)
    assert len(b) == 50 and (b.raw == pop.y_pred.sum()).all()
