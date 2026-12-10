# Resumo das rodadas

Gerado por `make summary` (`tools/summary.py`) a partir de `outputs/**/tables/estimate.json`.
Rótulos: `data/labels/main/labels.csv` (md5 `c974f1f74884caa04767811a6951e60c`).

- **amostra:** detector em 3.334 células; a contagem é a do detector expandida, sem correção.
- **censo:** detector nas 25.142 células; a contagem é a soma direta.
- **revocação e precisão:** por contagem, ponderadas pela probabilidade de inclusão, nas células auditadas.

| rodada | escopo | detector | conf | guardas | contagem_detector | estimativa | ic95_inf | ic95_sup | largura_ic | revocacao | precisao | erro_medio_celula |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| principal | amostra | zero-shot | 0.25 | geometria+cor | 798.2 | 1039.4 | 859.3 | 1246.5 | 387.2 | 0.668 | 0.873 | 0.15 |
| conf015 | amostra | zero-shot | 0.15 | geometria+cor | 849.6 | 1023.4 | 833.0 | 1234.2 | 401.2 | 0.691 | 0.832 | 0.15 |
| conf010 | amostra | zero-shot | 0.1 | geometria+cor | 901.9 | 1069.7 | 877.1 | 1283.8 | 406.7 | 0.691 | 0.826 | 0.152 |
| conf005 | amostra | zero-shot | 0.05 | geometria+cor | 960.6 | 1092.5 | 898.4 | 1312.5 | 414.1 | 0.714 | 0.819 | 0.147 |
| conf010_embed_and | amostra | zero-shot | 0.1 | geometria+cor+DINO | 829.8 | 1040.6 | 846.1 | 1255.0 | 408.9 | 0.661 | 0.832 | 0.16 |
| conf005_embed_and | amostra | zero-shot | 0.05 | geometria+cor+DINO | 874.5 | 1062.0 | 865.7 | 1276.7 | 411.0 | 0.678 | 0.829 | 0.155 |
| conf010_embed_only | amostra | zero-shot | 0.1 | DINO | 882.1 | 1062.5 | 866.5 | 1288.7 | 422.2 | 0.661 | 0.802 | 0.173 |
| conf005_embed_only | amostra | zero-shot | 0.05 | DINO | 923.9 | 1074.9 | 868.8 | 1304.3 | 435.5 | 0.678 | 0.795 | 0.17 |
| finetune | amostra | ajustado CPU | 0.25 | geometria+cor | 1454.8 | 990.6 | 356.5 | 1465.3 | 1108.8 | 0.777 | 0.535 | 0.188 |
| finetune_conf010 | amostra | ajustado CPU | 0.1 | geometria+cor | 2768.7 | 900.7 | -44.8 | 1672.4 | 1717.2 | 0.831 | 0.294 | 0.34 |
| censo | censo | zero-shot | 0.25 | geometria+cor | 808.0 | 1030.9 | 883.7 | 1212.9 | 329.2 | 0.673 | 0.854 | 0.15 |
| censo_conf005 | censo | zero-shot | 0.05 | geometria+cor | 1025.0 | 1131.1 | 971.8 | 1305.9 | 334.1 | 0.719 | 0.799 | 0.15 |
