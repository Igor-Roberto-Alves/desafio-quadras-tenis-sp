"""Etapa 8. Estimação do total em duas fases (double sampling), com IC.

Notação, para o estrato h e o sub-estrato d (d=1 com detecção, d=0 sem):
  N_h   células no estrato (fase 1, município inteiro)
  n_h   células com imagem + detector (fase 2a), n_hd por sub-estrato
  m_hd  células auditadas (fase 2b)
  ŷ_i   contagem do detector na célula i;  y_i contagem verdadeira (auditoria)

Estimador por diferença (modelo como variável auxiliar):
  T̂_dif = Σ_h (N_h/n_h) [ Σ_{i∈s_h} ŷ_i + Σ_d n_hd · média_{a_hd}(y − ŷ) ]
Estimador por expansão estratificada (não usa ŷ além de definir d):
  T̂_exp = Σ_h (N_h/n_h) Σ_d n_hd · média_{a_hd}(y)
Contagem bruta do detector expandida (sem correção):
  T̂_raw = Σ_h (N_h/n_h) Σ_{i∈s_h} ŷ_i

Desenho congelado: o sub-estrato d de cada célula da fase 2a é fixado quando a amostra
de auditoria é sorteada (coluna `d_design`). Trocar o detector depois muda ŷ, mas não d:
o estimador por diferença continua não viesado para qualquer ŷ que não tenha sido
treinado nas células auditadas, e os rótulos y continuam valendo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _design(sh: pd.DataFrame) -> pd.Series:
    """Sub-estrato d (1 = com detecção) definido no sorteio da auditoria."""
    return sh["d_design"] if "d_design" in sh else (sh["y_pred"] > 0).astype(int)


def _per_stratum(s: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, sh in s.groupby("stratum"):
        N, n = sh["N_h"].iloc[0], len(sh)
        sum_pred = sh["y_pred"].sum()
        dif_corr, exp_sum = 0.0, 0.0
        for d in (0, 1):
            n_hd = int((_design(sh) == d).sum())
            if n_hd == 0:
                continue
            ahd = a[(a.stratum == h) & (a.has_det == d)]
            if len(ahd) == 0:
                raise ValueError(f"sub-estrato ({h}, d={d}) com {n_hd} células e nenhuma auditada")
            dif_corr += n_hd * (ahd.y_true - ahd.y_pred).mean()
            exp_sum += n_hd * ahd.y_true.mean()
        rows.append({"stratum": h, "N_h": N, "n_h": n, "w": N / n,
                     "raw": N / n * sum_pred, "dif": N / n * (sum_pred + dif_corr), "exp": N / n * exp_sum})
    return pd.DataFrame(rows)


def point_estimates(s: pd.DataFrame, a: pd.DataFrame) -> dict:
    t = _per_stratum(s, a)
    return {"raw": t.raw.sum(), "dif": t.dif.sum(), "exp": t.exp.sum(), "by_stratum": t}


def analytic_se_dif(s: pd.DataFrame, a: pd.DataFrame) -> float:
    """Aproximação: variância da fase 2a sobre ŷ + variância da correção na fase 2b."""
    V = 0.0
    for h, sh in s.groupby("stratum"):
        N, n = sh["N_h"].iloc[0], len(sh)
        if n > 1 and n < N:
            V += N**2 * (1 - n / N) * sh.y_pred.var(ddof=1) / n
        for d in (0, 1):
            n_hd = int((_design(sh) == d).sum())
            ahd = a[(a.stratum == h) & (a.has_det == d)]
            m = len(ahd)
            if m > 1 and n_hd > 0:
                e = ahd.y_true - ahd.y_pred
                V += (N / n) ** 2 * n_hd**2 * (1 - m / n_hd) * e.var(ddof=1) / m
    return float(np.sqrt(V))


def bootstrap(s: pd.DataFrame, a: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    """Bootstrap em duas fases: reamostra s_h dentro de h e a_hd dentro de (h, d)
    de forma independente (aproximação). Estrato em censo (n_h = N_h) não é reamostrado."""
    rng = np.random.default_rng(seed)
    out = []
    sg = {h: g for h, g in s.groupby("stratum")}
    ag = {k: g for k, g in a.groupby(["stratum", "has_det"])}
    for _ in range(B):
        sb = []
        for h, g in sg.items():
            if len(g) == g["N_h"].iloc[0]:
                sb.append(g)
            else:
                sb.append(g.iloc[rng.integers(0, len(g), len(g))])
        ab = [g.iloc[rng.integers(0, len(g), len(g))] for g in ag.values()]
        try:
            pe = point_estimates(pd.concat(sb), pd.concat(ab))
        except ValueError:
            continue
        out.append({"raw": pe["raw"], "dif": pe["dif"], "exp": pe["exp"]})
    return pd.DataFrame(out)


def detector_metrics(a: pd.DataFrame) -> dict:
    """Precisão e revocação no nível de quadra, na amostra auditada (não ponderadas)
    e ponderadas pelo inverso da probabilidade de inclusão."""
    w = a["N_h"] / a["n_h"] * a["n_hd"] / a["m_hd"]
    tp, pred, true = a.n_tp, a.y_pred, a.y_true
    def ratio(num, den, ww):
        d = (den * ww).sum()
        return float((num * ww).sum() / d) if d else float("nan")
    one = pd.Series(1.0, index=a.index)
    return {
        "precision_unweighted": ratio(tp, pred, one), "recall_unweighted": ratio(tp, true, one),
        "precision_weighted": ratio(tp, pred, w), "recall_weighted": ratio(tp, true, w),
        "audited_cells": int(len(a)), "audited_true_courts": int(true.sum()),
        "audited_pred": int(pred.sum()), "audited_tp": int(tp.sum()),
    }


def count_metrics(a: pd.DataFrame) -> dict:
    """Métricas no nível de célula que valem para qualquer detector (não precisam de n_tp):
    Σmin(y, ŷ)/Σy aproxima a revocação e Σmin(y, ŷ)/Σŷ a precisão (limites superiores),
    ponderadas pelo inverso da probabilidade de inclusão."""
    w = a["N_h"] / a["n_h"] * a["n_hd"] / a["m_hd"]
    y, yh = a["y_true"], a["y_pred"]
    mn = np.minimum(y, yh)
    return {
        "cell_mae": float((y - yh).abs().mean()), "cell_bias_mean": float((y - yh).mean()),
        "recall_count_weighted": float((mn * w).sum() / (y * w).sum()),
        "precision_count_weighted": float((mn * w).sum() / max((yh * w).sum(), 1e-9)),
        "exact_cells_share": float((y == yh).mean()),
    }


# ---------------------------------------------------------------------------------------------
# Censo do detector: ŷ conhecido em todas as N células do município.
#   T̂_cen = Σ_i ŷ_i + Σ_{h,d} N_hd · média_{a_hd}(y − ŷ)
# d vem do detector zero-shot da rodada principal (desenho congelado), estendido às N células.
# A auditoria a_hd é uma amostra equiprovável das células da população em (h, d): s_h é AAS de
# U_h, e a_hd é AAS de s_h ∩ U_hd. Com N_hd conhecido não há mais variância de fase 2a.
#   V̂ = Σ_{h,d} N_hd² (1 − m_hd/N_hd) S²_hd / m_hd,   S²_hd = variância de (y − ŷ) em a_hd
# ---------------------------------------------------------------------------------------------
def _census_parts(pop: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (h, d), g in pop.groupby(["stratum", "d"]):
        ah = a[(a.stratum == h) & (a.d == d)]
        if len(ah) == 0:
            raise ValueError(f"sub-estrato ({h}, {d}) sem células auditadas")
        r = ah.y_true - ah.y_pred
        rows.append({"stratum": h, "d": int(d), "N_hd": len(g), "m_hd": len(ah), "raw": float(g.y_pred.sum()),
                     "correction": len(g) * float(r.mean()), "exp": len(g) * float(ah.y_true.mean()),
                     "var_corr": (len(g) ** 2 * (1 - len(ah) / len(g)) * float(r.var(ddof=1)) / len(ah)
                                  if len(ah) > 1 else 0.0)})
    t = pd.DataFrame(rows)
    t["dif"] = t.raw + t.correction
    return t


def census_estimates(pop: pd.DataFrame, a: pd.DataFrame) -> dict:
    """pop: cell_id, stratum, d, y_pred (todas as células). a: auditadas com stratum, d, y_pred, y_true."""
    t = _census_parts(pop, a)
    by = t.groupby("stratum")[["N_hd", "m_hd", "raw", "correction", "dif", "exp"]].sum().reset_index()
    return {"raw": float(t.raw.sum()), "dif": float(t.dif.sum()), "exp": float(t.exp.sum()),
            "se_dif": float(np.sqrt(t.var_corr.sum())), "by_stratum": by, "by_substratum": t}


def census_bootstrap(pop: pd.DataFrame, a: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    """Reamostra só a auditoria dentro de (h, d); a parte do censo (Σ ŷ, N_hd) é fixa."""
    rng = np.random.default_rng(seed)
    base = _census_parts(pop, a)[["stratum", "d", "N_hd", "raw"]]
    ag = {k: g for k, g in a.groupby(["stratum", "d"])}
    out = []
    for _ in range(B):
        dif = exp = 0.0
        for r in base.itertuples():
            g = ag[(r.stratum, r.d)]
            gb = g.iloc[rng.integers(0, len(g), len(g))]
            dif += r.raw + r.N_hd * float((gb.y_true - gb.y_pred).mean())
            exp += r.N_hd * float(gb.y_true.mean())
        out.append({"raw": float(base.raw.sum()), "dif": dif, "exp": exp})
    return pd.DataFrame(out)
