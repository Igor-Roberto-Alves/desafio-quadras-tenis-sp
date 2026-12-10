"""Tabela única com todas as rodadas (amostra de 3.334 células e censo de 25.142), lida dos
estimate.json de cada saída. Nada é digitado à mão: rode `make summary` depois de qualquer rodada.

Saídas: outputs/tables/summary_runs.csv e outputs/SUMMARY.md
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

# (nome, escopo, detector, conf efetivo, guardas, pasta de saída)
RUNS = [
    ("principal", "amostra", "zero-shot", 0.25, "geometria+cor", "outputs"),
    ("conf015", "amostra", "zero-shot", 0.15, "geometria+cor", "outputs/experiments/conf015"),
    ("conf010", "amostra", "zero-shot", 0.10, "geometria+cor", "outputs/experiments/conf010"),
    ("conf005", "amostra", "zero-shot", 0.05, "geometria+cor", "outputs/experiments/conf005"),
    ("conf010_embed_and", "amostra", "zero-shot", 0.10, "geometria+cor+DINO", "outputs/experiments/conf010_embed_and"),
    ("conf005_embed_and", "amostra", "zero-shot", 0.05, "geometria+cor+DINO", "outputs/experiments/conf005_embed_and"),
    ("conf010_embed_only", "amostra", "zero-shot", 0.10, "DINO", "outputs/experiments/conf010_embed_only"),
    ("conf005_embed_only", "amostra", "zero-shot", 0.05, "DINO", "outputs/experiments/conf005_embed_only"),
    ("finetune", "amostra", "ajustado CPU", 0.25, "geometria+cor", "outputs/experiments/finetune"),
    ("finetune_conf010", "amostra", "ajustado CPU", 0.10, "geometria+cor", "outputs/experiments/finetune_conf010"),
    ("finetune_gpu", "amostra", "ajustado GPU", 0.25, "geometria+cor", "outputs/experiments/finetune_gpu"),
    ("censo", "censo", "zero-shot", 0.25, "geometria+cor", "outputs/census"),
    ("censo_conf005", "censo", "zero-shot", 0.05, "geometria+cor", "outputs/census_conf005"),
    ("censo_finetune", "censo", "ajustado CPU", 0.25, "geometria+cor", "outputs/census_finetune"),
    ("censo_finetune_gpu", "censo", "ajustado GPU", 0.25, "geometria+cor", "outputs/census_finetune_gpu"),
]


def main() -> None:
    rows = []
    for name, scope, det, conf, guards, out in RUNS:
        f = Path(out) / "tables" / "estimate.json"
        if not f.exists():
            continue
        e = json.loads(f.read_text())
        m = e.get("detector_metrics", {})
        lo, hi = e["ci95_difference_bootstrap"]
        rows.append({
            "rodada": name, "escopo": scope, "detector": det, "conf": conf, "guardas": guards,
            "contagem_detector": e.get("detector_census_count", e.get("detector_raw_expanded")),
            "estimativa": e["estimate_difference"], "ic95_inf": lo, "ic95_sup": hi, "largura_ic": round(hi - lo, 1),
            "revocacao": round(m.get("recall_count_weighted", float("nan")), 3),
            "precisao": round(m.get("precision_count_weighted", float("nan")), 3),
            "erro_medio_celula": round(m.get("cell_mae", float("nan")), 3),
            "celulas_exatas": round(m.get("exact_cells_share", float("nan")), 3),
            "atualizado": pd.Timestamp(f.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M"),
        })
    df = pd.DataFrame(rows)
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)
    df.to_csv("outputs/tables/summary_runs.csv", index=False)
    md5 = hashlib.md5(Path("data/labels/main/labels.csv").read_bytes()).hexdigest()
    stale = [r["rodada"] for r in rows if pd.Timestamp(r["atualizado"]) <
             pd.Timestamp(Path("data/labels/main/labels.csv").stat().st_mtime, unit="s").floor("min")]
    head = ["rodada", "escopo", "detector", "conf", "guardas", "contagem_detector", "estimativa", "ic95_inf",
            "ic95_sup", "largura_ic", "revocacao", "precisao", "erro_medio_celula"]
    lines = ["# Resumo das rodadas", "",
             "Gerado por `make summary` (`tools/summary.py`) a partir de `outputs/**/tables/estimate.json`.",
             f"Rótulos: `data/labels/main/labels.csv` (md5 `{md5}`).", "",
             "- **amostra:** detector em 3.334 células; a contagem é a do detector expandida, sem correção.",
             "- **censo:** detector nas 25.142 células; a contagem é a soma direta.",
             "- **revocação e precisão:** por contagem, ponderadas pela probabilidade de inclusão, nas células auditadas.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in head) + " |")
    if stale:
        lines += ["", f"**Atenção:** estimadas antes da última mudança dos rótulos: {', '.join(stale)}. "
                  "Rode `make estimate` ou o `estimate` da rodada."]
    Path("outputs/SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(df[head].to_string(index=False))


if __name__ == "__main__":
    main()
