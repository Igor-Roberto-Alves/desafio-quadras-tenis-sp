"""Fase 2a (células com imagem + detector) e fase 2b (auditoria manual).

Desenho em duas fases (double sampling):
  fase 1   todas as N células, estrato h conhecido via OSM
  fase 2a  amostra aleatória simples s_h de n_h células em cada estrato (A = censo)
  fase 2b  dentro de s_h, sub-estratos d in {com detecção, sem detecção};
           amostra aleatória a_hd de m_hd células auditadas à mão
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def phase2a(cells: pd.DataFrame, n_per_stratum: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for h, grp in cells.groupby("stratum"):
        n = n_per_stratum.get(h, 0)
        n = len(grp) if n == "all" else min(int(n), len(grp))
        idx = np.sort(rng.choice(grp.index.to_numpy(), size=n, replace=False))
        parts.append(cells.loc[idx].assign(N_h=len(grp), n_h=n))
    return pd.concat(parts).reset_index(drop=True)


def phase2b(s: pd.DataFrame, with_det: int, without_det: int, seed: int) -> pd.DataFrame:
    """`s` precisa da coluna y_pred (contagem do detector). Devolve a amostra de auditoria."""
    rng = np.random.default_rng(seed + 1)
    s = s.assign(has_det=(s["y_pred"] > 0).astype(int))
    parts = []
    for (h, d), grp in s.groupby(["stratum", "has_det"]):
        m = with_det if d == 1 else without_det
        m = min(m, len(grp))
        idx = np.sort(rng.choice(grp.index.to_numpy(), size=m, replace=False))
        parts.append(s.loc[idx].assign(n_hd=len(grp), m_hd=m))
    return pd.concat(parts).reset_index(drop=True)


def add_extra_audit(s: pd.DataFrame, a: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Anexa à amostra de auditoria `a` as células sorteadas depois entre as SEM detecção (AAS entre as
    não auditadas de cada estrato; a união continua sendo AAS do sub-estrato). Atualiza m_hd."""
    x = s[s.cell_id.isin(extra.cell_id) & ~s.cell_id.isin(a.cell_id)]
    if len(x) != len(extra) or (x.y_pred > 0).any():
        raise ValueError("audit_extra.csv não bate com a amostra: células ausentes, repetidas ou com detecção")
    n_hd = s.assign(has_det=(s.y_pred > 0).astype(int)).groupby(["stratum", "has_det"]).size()
    x = x.assign(has_det=0, n_hd=[int(n_hd.loc[(h, 0)]) for h in x.stratum], m_hd=0)
    out = pd.concat([a, x[a.columns]], ignore_index=True)
    out["m_hd"] = out.groupby(["stratum", "has_det"]).cell_id.transform("size")
    return out
