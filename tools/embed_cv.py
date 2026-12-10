"""Compara configurações da nota DINOv2 só com rótulos fracos (OSM), nunca com a auditoria.

  uv run python tools/embed_cv.py outputs/experiments/<exp>/interim/embed_reference.npz

Avaliação fixa para todas as configurações: AUC fora da dobra (dobras por célula) das
positivas OSM contra as negativas "limpas" (recortes aleatórios + rejeitadas duras sem OSM),
e fração das candidatas fora da referência que passam no limiar de 97% das positivas.
Negativas de score baixo, quando usadas, entram só no treino.
"""
import sys

import numpy as np

sys.path.insert(0, "src")
from quadras.embed import HARD_REJECT, auc, fit_score, group_folds, pool  # noqa: E402

z = np.load(sys.argv[1], allow_pickle=False)
free = ~z["audit"]
pos = free & (z["iou_osm"] >= 0.3)
rej = free & (z["iou_osm"] < 0.1) & np.isin(z["verify_reason"], HARD_REJECT) & ~pos
low = free & (z["score"] < 0.10) & (z["osm_dist"] >= 150) & ~pos & ~rej
other = ~(pos | rej)
print(f"pos={pos.sum()} rej={rej.sum()} low={low.sum()} random={len(z['Xn_raw'])} "
      f"candidatas fora da ref={other.sum()} (auditadas={z['audit'].sum()})")

for pl in ("cls", "mean", "both"):
    Xc, Xn = pool(z["Xc_raw"], pl), pool(z["Xn_raw"], pl)
    for method, k in (("knn", 5), ("knn", 15), ("logreg", None)):
        for use_low in (False, True):
            e = {"method": method, "k": k or 5, "logreg_l2": 1e-2}
            ev_X = np.vstack([Xc[pos], Xc[rej], Xn])
            ev_y = np.r_[np.ones(pos.sum()), np.zeros(rej.sum() + len(Xn))].astype(int)
            ev_g = np.r_[z["cell_id"][pos], z["cell_id"][rej], z["neg_cell"]]
            ex_X = Xc[low] if use_low else np.zeros((0, Xc.shape[1]))
            ex_g = z["cell_id"][low] if use_low else np.zeros(0, str)
            folds = group_folds(np.r_[ev_g, ex_g], 5, 0)
            fe, fx = folds[:len(ev_g)], folds[len(ev_g):]
            oof = np.full(len(ev_y), np.nan)
            for f in range(5):
                tr_X = np.vstack([ev_X[fe != f], ex_X[fx != f]])
                tr_y = np.r_[ev_y[fe != f], np.zeros((fx != f).sum())].astype(int)
                oof[fe == f] = fit_score(tr_X, tr_y, ev_X[fe == f], e)
            t = np.quantile(oof[ev_y == 1], 0.03)
            tr_X = np.vstack([ev_X, ex_X])
            tr_y = np.r_[ev_y, np.zeros(len(ex_X))].astype(int)
            q = fit_score(tr_X, tr_y, Xc[other], e)
            n_rej = rej.sum()
            print(f"{pl:5s} {method:6s} k={k or '-':>2} low={'y' if use_low else 'n'}  "
                  f"AUC(pos|rnd+rej)={auc(oof[ev_y == 1], oof[ev_y == 0]):.3f}  "
                  f"AUC(pos|rej)={auc(oof[ev_y == 1], oof[pos.sum():pos.sum() + n_rej]):.3f}  "
                  f"pass_other={np.mean(q >= t):.3f}")
