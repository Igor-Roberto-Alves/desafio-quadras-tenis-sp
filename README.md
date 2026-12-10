# Desafio 2 · Quantas quadras de tênis descobertas existem em São Paulo?

> CloudWalk × IMPA Tech. Definições em [`docs/definicoes.md`](docs/definicoes.md).
> Imagens: ortofotos GeoSampa (Prefeitura de São Paulo). Dados vetoriais: © colaboradores do OpenStreetMap.

## Overview
Estima o número de quadras de tênis **descobertas** no **município** de São Paulo combinando
OpenStreetMap, imagens aéreas, um detector de caixas orientadas e **auditoria por amostragem estratificada**.
O resultado é um número com **intervalo de confiança**, um mapa auditável de cada quadra e as métricas de erro do detector.

**Resultado (ortofoto 2020): ≈ 1.040 quadras de tênis descobertas, IC 95% [859, 1.246].**
O OpenStreetMap tem 663 (incluindo algumas cobertas). O detector sem correção, expandido para a cidade, conta 798:
ele inventa pouco (precisão 0,86), mas perde cerca de um terço das quadras (revocação ponderada 0,66), e a auditoria
manual de 394 células corrige isso. Os rótulos foram feitos por IA e ainda não têm conferência humana.
Método, números e limitações em [`REPORT.md`](REPORT.md).

## Architecture
```
osm.py ─────────────► linha de base + rótulos fracos
grid.py ──► imagery.py ──► detect.py ──► postprocess.py ──► verify.py ──► sampling.py ──► estimate.py ──► report.py
(tiles)     (download,     (YOLO OBB)    (centróide na      (zoom 0,12 m/px:  (estratos,     (estratificado,  (mapa, tabelas)
             cache)                       célula, filtros    linhas, gradiente, auditoria)   diferença, IC)
                                          geométricos)       círculo, paleta)
cli.py: cada etapa é um subcomando idempotente; logs JSONL em outputs/logs/
```

## How to Run
```bash
uv sync                 # Python 3.12, versões fixadas em uv.lock
make all                # ponta a ponta no município: ~1 h 15 em CPU (download 19 min, detecção 37 min)
make pilot              # versão rápida: fase 1 num retângulo de Pinheiros/Morumbi
make test               # testes unitários
make reproduce          # TUDO: all + experimentos + censos (a maior parte de um dia em CPU)
make reestimate         # recalcula todas as estimativas depois de mudar rótulos
```
`make all` = `setup weights phase1 phase2`. A fase 1 vai até a planilha de auditoria e a fase 2 estima, gera o mapa e o
explorador. Os rótulos da auditoria já estão versionados em `data/labels/main/labels.csv`.
Saídas: `outputs/tables/estimate.json`, `outputs/maps/quadras.html`, `outputs/explorer/index.html`, logs JSONL em `outputs/logs/`.

### Experimentos e censo
```bash
make experiments-conf-dino   # limiar do YOLO 0,05–0,25 e guarda por DINOv2
make experiments-finetune    # ajuste fino curto em CPU e avaliação na auditoria
make census                  # detector nas 25.142 células + correção pela auditoria
make summary                 # tabela de todas as rodadas em outputs/SUMMARY.md
```

### Ajuste fino em GPU (Google Colab, opcional)

O treino em CPU (`make finetune-train`) cabe em ~5 épocas em 3 h. Com GPU dá para fazer 50 ou mais em menos de 1 h.

1. **Montar e empacotar o dataset.** Rode `make finetune-data finetune-pack`. Sai `dist/finetune_dataset.zip`: 375 recortes, rótulos OSM, pseudo-rótulos e o yaml, ~110 MB. As células auditadas ficam fora. O hash está em `dist/finetune_dataset.json`.
2. **Treinar.** Suba o zip para a raiz do Google Drive (o upload direto pelo Colab corrompe arquivos acima de ~100 MB). Abra [`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) no Colab, escolha GPU (T4) e rode tudo. O notebook monta o Drive e confere tamanho e hash antes de descompactar. O notebook mede o zero-shot e o modelo ajustado na mesma validação e baixa `finetune_gpu_entrega.zip`.
3. **Trazer os pesos para o projeto:**
   ```bash
   unzip finetune_gpu_entrega.zip -d outputs/experiments/finetune_gpu_colab
   cp outputs/experiments/finetune_gpu_colab/yolo11s-obb-sp-gpu.pt models/
   ```
4. **Avaliar e rodar no município:**
   ```bash
   make experiments-finetune-gpu   # amostra principal, mesmos rótulos
   make census-finetune-gpu        # município inteiro
   ```

## Demo Guide
1. `make osm` → `outputs/tables/osm_summary.json` (a linha de base, em menos de 1 min).
2. Abra `outputs/explorer/index.html`: o pipeline com arquivos, configuração e trechos de código; o funil 782 → 543 → 524;
   e, para cada etapa de classificação, os exemplos que caíram e o motivo. Cada exemplo tem link direto `#d=<id>`.
3. `make estimate` recalcula a estimativa depois de mudar rótulos. O desenho fica congelado em
   `data/labels/main/design_phase2a.csv`, então dá para trocar o detector (`detector.weights` ou `detector.conf` num yaml
   com `base: default.yaml` e outro `outputs:`) e reestimar com os mesmos rótulos.
4. Troque região, tamanho de tile, detector, limiares do verificador ou desenho amostral em `configs/*.yaml`.

## Resultados e limitações

| | Valor |
|---|---|
| Estimativa (diferença) | **1.039**, IC 95% [859, 1.246] |
| Só auditoria (expansão) | 1.025 [792, 1.261] |
| Detector bruto expandido | 798 [683, 919] |
| OSM | 663 |
| Precisão / revocação do detector (ponderadas) | 0,86 / 0,66 |
| Células auditadas | 394 (de 3.334 com imagem; 25.142 no município) |

Limitações principais:
- quadras sob árvores não aparecem na foto;
- os rótulos foram feitos por IA e ainda falta a conferência humana;
- quadras raras em células sem detecção dominam a largura do IC;
- o detector principal é zero-shot. O ajuste fino curto achou mais quadras, mas errou demais (REPORT, seção 8.2).

## Status da implementação
- [x] Esqueleto, configuração com herança, logger JSONL, CLI por etapas idempotentes
- [x] OSM via Overpass, grade, estratos, amostragem em duas fases
- [x] Download GeoSampa (WMS, cache, retomada, limite de taxa)
- [x] Detecção zero-shot na amostra (3.334 células, 782 detecções, 543 candidatas)
- [x] Verificação independente a 0,12 m/px; limiares só com o OSM
- [x] Auditoria de 394 células, estimativa com IC, desenho congelado para comparar detectores
- [x] Segunda rotulagem cega de 30 células (κ = 0,74) e adjudicação das 6 divergências
- [x] Experimentos: limiar menor, DINOv2 e ajuste fino curto (REPORT, seção 8)
- [x] Mapa, explorador interativo, `REPORT.md`
- [ ] Censo do detector no município inteiro (em execução)
- [ ] Conferência humana dos rótulos
