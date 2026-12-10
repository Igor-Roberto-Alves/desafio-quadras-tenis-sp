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


def audit_table(s: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Tabela da amostra de auditoria a partir das células escolhidas (`cell_id`, `rodada`).
    n_hd = tamanho do sub-estrato na fase 2a; m_hd = células auditadas nele."""
    s = s.assign(has_det=_det(s))
    s["n_hd"] = s.groupby(["stratum", "has_det"]).cell_id.transform("size")
    a = chosen[["cell_id", "rodada"]].merge(s, on="cell_id", how="left")
    if a.has_det.isna().any() or a.cell_id.duplicated().any():
        raise ValueError("amostra de auditoria não bate com a fase 2a: células ausentes ou repetidas")
    a["m_hd"] = a.groupby(["stratum", "has_det"]).cell_id.transform("size")
    return a[[*s.columns.drop("n_hd"), "n_hd", "m_hd"]]


def draw_audit(s: pd.DataFrame, au: dict, seed: int, excluded=()) -> pd.DataFrame:
    """Sorteio da auditoria (`cell_id`, `stratum`, `rodada`). A rodada 1 sorteia em todos os sub-estratos
    (h, d); as de `later_rounds` acrescentam células SEM detecção, entre as ainda não auditadas (a união
    continua sendo amostra aleatória simples do sub-estrato). `excluded` fica fora das rodadas seguintes."""
    s = s.assign(has_det=_det(s))
    first = phase2b(s.assign(y_pred=s.has_det), au["with_detection"], au["without_detection"], seed)
    parts = [first[["cell_id", "stratum"]].assign(rodada=1)]
    used = set(first.cell_id) | set(excluded)
    for k, r in enumerate(au.get("later_rounds", []), start=2):
        rng = np.random.default_rng(r["seed"])
        for h, n in r["without_detection"].items():
            pool = s[(s.stratum == h) & (s.has_det == 0) & ~s.cell_id.isin(used)].sort_values("cell_id")
            pick = pool.iloc[np.sort(rng.choice(len(pool), min(n, len(pool)), replace=False))]
            used |= set(pick.cell_id)
            parts.append(pick[["cell_id", "stratum"]].assign(rodada=k))
    return pd.concat(parts, ignore_index=True)


def _det(s: pd.DataFrame) -> pd.Series:
    """Sub-estrato d: o do desenho congelado, se houver; senão, a detecção atual."""
    return s["d_design"].astype(int) if "d_design" in s else (s["y_pred"] > 0).astype(int)
