# Relatório técnico · Quadras de tênis descobertas no município de São Paulo

> CloudWalk × IMPA Tech, Desafio 2. Este documento descreve método, resultados e limitações.
> Para rodar, veja o [README](README.md). As definições congeladas estão em [docs/definicoes.md](docs/definicoes.md).

## 1. Resposta

| | Valor |
|---|---|
| **Estimativa (censo do detector + auditoria)** | **≈ 1.030 quadras** (1.031) |
| **IC 95% (bootstrap, B = 2.000)** | **[884, 1.213]** |
| IC 95% analítico (aproximação normal) | [876, 1.186] |
| Mesma estimativa pela amostra de 3.334 células | 1.039 [859, 1.246] |
| Contagem do detector no município, sem correção | 808 |
| Quadras de tênis no OpenStreetMap (todas, com e sem cobertura) | 663 |
| Células auditadas à mão | 394 |
| Data de referência | voo da ortofoto GeoSampa 2020 |

O "número exato" pedido não é observável: a foto tem data, sombras, árvores e casos de fronteira. A resposta é uma
**estimativa com intervalo de confiança**, um **mapa auditável** de cada quadra detectada
([outputs/census/maps/quadras.html](outputs/census/maps/quadras.html)) e a **medida do erro do detector** (seção 6).
O intervalo mede o erro de sorteio. Não mede o erro de rotulagem (seção 9).

Leitura rápida:
- o OSM tem 663 quadras, contra cerca de 1.030 estimadas, e os 663 ainda incluem algumas cobertas;
- o detector inventa pouco (precisão ≈ 0,85), mas perde cerca de um terço das quadras (revocação ≈ 0,67);
- a auditoria corrige essa perda, e por isso a estimativa fica acima das 808 que o detector conta.

## 2. Definições

Resumo de [docs/definicoes.md](docs/definicoes.md):
- **Área:** o município (IBGE 3550308, ~1.521 km²).
- **Unidade:** cada superfície de jogo conta 1.
- **Pertencimento:** a quadra é da célula que contém o centro dela.
- **Descoberta:** sem telhado nem balão. Uma cobertura que esconde mais da metade da quadra conta como coberta.
- **Precisa de marcação de tênis visível.**
- **Ficam fora:** poliesportivas (marcação de futsal ou basquete), beach tennis, padel e quadras abandonadas.

## 3. Dados

| Fonte | Uso | Observação |
|---|---|---|
| OpenStreetMap (Overpass): `leisure=pitch` + `sport~tennis` | Estratificação, calibração de limiares (rótulo fraco), comparação | 663 quadras (656 polígonos, 7 pontos); só 1 com `covered`/`indoor`; mediana 465 m² |
| Ortofoto GeoSampa `ORTO_RGB_2020` (WMS, EPSG:31983) | Imagem do detector e do verificador | Tiles de 300 m em 1.024 px (0,29 m/px); recortes de verificação a 0,12 m/px |
| YOLO11s-OBB pré-treinado no DOTA v1 | Detector de caixas orientadas, classe `tennis court` | Usado sem ajuste fino na rodada principal (ver seção 8) |
| Limite municipal IBGE | Recorte | |

Sentinel-2 foi descartado: a 10 m/px, uma quadra vira cerca de 2 × 1 pixels.

## 4. Desenho amostral

O município é dividido em **25.142 células de 250 × 250 m**, que são a unidade de sorteio e de contagem. As células se
dividem em três estratos, pelo que o OSM já sabe:

| Estrato | Critério | N células | Fase 2a: imagem + detector | Candidatas finais |
|---|---|---:|---:|---:|
| A | tem quadra OSM | 334 | 334 (censo) | 446 |
| B | sem OSM, centro a ≤ 1 km de uma quadra OSM | 5.945 | 1.500 (sorteio) | 73 |
| C | o resto | 18.863 | 1.500 (sorteio) | 5 |

É uma **amostragem em duas fases**:
- **Fase 2a:** o detector conta em 3.334 células.
- **Fase 2b (auditoria):** dentro de cada estrato h, as células da fase 2a se dividem em "com detecção" e "sem detecção"
  (d), e um sorteio aleatório simples escolhe as que são conferidas à mão.

A amostra auditada é uma só, com **394 células** (`data/labels/main/audit_sample.csv`):

| Estrato | Com detecção: auditadas / total | Sem detecção: auditadas / total |
|---|---:|---:|
| A | 30 / 181 | 30 / 153 |
| B | 30 / 47 | 225 / 1.453 |
| C | 4 / 4 | 75 / 1.496 |

**Como foi sorteada** (`draw_audit` em `src/quadras/sampling.py`, sementes em `configs/default.yaml`). Foram três rodadas:

| Rodada | Células | O que entrou |
|---|---:|---|
| 1 | 154 | até 30 de cada grupo (h, d) |
| 2 | 90 | 45 de B e 45 de C, sem detecção: os grupos de maior peso |
| 3 | 150 | B sem detecção, que respondia por 87% da variância |

As rodadas 2 e 3 sortearam apenas entre células ainda não auditadas do mesmo grupo, e nenhuma célula foi trocada ou
descartada. A união é uma amostra aleatória simples em cada grupo. Ressalva: ampliar a amostra foi decidido depois de ver
que o intervalo estava largo, então a alocação é adaptativa. A seção 7 mostra a estimativa a cada rodada.

Cada tile tem 25 m de borda para não cortar quadras. A regra do centro impede contar a mesma quadra duas vezes.

**Desenho congelado.** O sub-estrato d de cada célula fica gravado em `data/labels/main/design_phase2a.csv` no momento
do sorteio. Se o detector for trocado depois, ŷ muda, mas d não. O estimador continua não viesado para qualquer detector
que não tenha sido treinado nem calibrado nas células auditadas, e os mesmos rótulos servem para comparar modelos.

## 5. Pipeline

Cada etapa é um subcomando idempotente (`src/quadras/cli.py`) que grava saídas e logs JSONL em `outputs/logs/`.

| Etapa | Módulo | O que faz | Números da rodada |
|---|---|---|---|
| OSM | `osm.py` | Overpass + limite IBGE | 663 quadras |
| Grade | `grid.py` | células de 250 m, estratos | 25.142 células |
| Amostra | `sampling.py` | fase 2a | 3.334 células |
| Download | `imagery.py` | WMS com cache, retomada, 3 req/s | 783 MB em 19 min |
| Detector | `detect.py` | YOLO11s-OBB, score ≥ 0,25 | 782 detecções; 0,66 s/tile em CPU (37 min) |
| Geometria | `postprocess.py` | pixels → metros; centro no núcleo; área 130–600 m²; proporção 1,6–4 | 543 candidatas (233 fora do núcleo, 6 pequenas) |
| Verificação | `verify.py` | recorte a 0,12 m/px alinhado à caixa | 524 aprovadas, 19 rejeitadas |
| Auditoria | `audit.py` | fase 2b, mosaicos e planilha | 394 células |
| Estimativa | `estimate.py` | diferença, expansão, bootstrap | seção 6 |
| Relatório | `report.py`, `explorer.py` | mapa, figuras, explorador interativo | `outputs/maps/`, `outputs/explorer/` |

**O verificador** é um segundo classificador, independente e sem treino:
1. Um filtro top-hat realça as linhas pintadas.
2. O perfil das linhas é correlacionado com a planta oficial (23,77 × 10,97 m), testando deslocamento, ±2° e escala de 0,92 a 1,04.
3. Mede a fração do gradiente alinhada aos lados da caixa.
4. Uma transformada de Hough procura o círculo central, que indica quadra poliesportiva.
5. A cor do piso é comparada com uma paleta Lab (k-means sobre as quadras do OSM) e com alertas de piscina, vegetação e área escura.

Os limiares mantêm 97% das candidatas que casam com o OSM e **nunca usam a auditoria**. Das 19 rejeitadas, 13 são
poliesportivas. Na inspeção visual, cerca de 15 das 19 rejeições estão corretas.

## 6. Auditoria e estimação

**Rotulagem.** Para cada célula auditada:
- `n_tp`: quantas caixas contadas pelo detector são quadras válidas;
- `n_missed`: quantas quadras válidas existem no núcleo sem caixa, incluindo as que o verificador rejeitou por engano;
- `y_true = n_tp + n_missed`.

Os rótulos foram feitos sobre folhas de 768 px por célula e recortes a 0,12 m/px de cada caso duvidoso. A seção 9
detalha quem rotulou.

**Estimador por diferença**, com o modelo como variável auxiliar:

T̂ = Σ_h (N_h / n_h) · [ Σ_{i ∈ s_h} ŷ_i + Σ_d n_hd · média_{a_hd}(y − ŷ) ]

O IC vem de um bootstrap que reamostra a fase 2a dentro de cada estrato e a fase 2b dentro de cada (h, d). O estrato A,
que é censo, não é reamostrado. O erro-padrão analítico soma a variância da fase 2a sobre ŷ e a da correção na fase 2b.

| Estrato | N_h | n_h | Bruto expandido | Diferença | Expansão |
|---|---:|---:|---:|---:|---:|
| A | 334 | 334 | 446 | 579 | 537 |
| B | 5.945 | 1.500 | 289 | 435 | 463 |
| C | 18.863 | 1.500 | 63 | 25 | 25 |
| **Total** | 25.142 | 3.334 | **798** | **1.039** | **1.025** |

**Métricas do detector na auditoria** (`outputs/tables/estimate.json`):

| | Não ponderada | Ponderada (1/π) |
|---|---:|---:|
| Precisão (n_tp / ŷ) | 0,88 | 0,86 |
| Revocação (n_tp / y) | 0,69 | 0,66 |
| Células com contagem exata | 88% | |
| Quadras: verdadeiras / previstas / acertos | 156 / 123 / 108 | |

Contra o OSM, no estrato A, o detector encontra cerca de 60% dos 656 polígonos.

**Por que o detector perde quadras.**
- O modelo foi treinado no DOTA, com imagens de outras cidades, outra resolução e outro aspecto de piso.
- Os casos perdidos são quadras na sombra de prédios, entre casas, sob árvores e em blocos de saibro coladas, em que ele marca só uma ou duas.
- Baixar o limiar quase não ajuda: ele não chega a propor caixa para boa parte delas (seção 8.1).

**Onde erra por excesso:** poliesportivas que passaram pelo verificador, uma piscina e contornos de quadras abandonadas.

## 7. Sensibilidade

O peso de cada quadra perdida depende do sub-estrato:

| Sub-estrato | Auditadas / células | Quadras achadas | Peso por quadra |
|---|---:|---:|---:|
| A sem / com detecção | 30/153 · 30/181 | 19 · 73 | 5,1 · 6,0 |
| B sem detecção | 225/1.453 | 4 | 26 |
| B com detecção | 30/47 | 58 | 6,2 |
| **C sem detecção** | 75/1.496 | 0 | **251** |
| C com detecção | 4/4 | 2 | 12,6 |

| Cenário (partindo dos rótulos atuais) | Estimativa |
|---|---:|
| Rótulos atuais | 1.039 |
| Células incertas (43) com `n_missed = 0` | 921 |
| Células incertas com um acerto a menos | 917 |
| Sem a célula de B sem detecção com 2 quadras (`328250_7385750`) | 988 |
| Uma única quadra numa célula de C sem detecção | 1.290 |

Em C sem detecção não encontrei quadra em 75 células. Isso dá variância estimada zero ali, o que **subestima** a incerteza:
o intervalo não reflete a possibilidade de haver quadras raras nesses 1.496 recortes da fase 2a.

**Efeito do tamanho da amostra** (rodadas da seção 4):

| Etapa | Células | Estimativa | IC 95% |
|---|---:|---:|---:|
| Rodada 1, após adjudicação | 154 | 1.345 | [845, 2.200] |
| Rodada 1, após a revisão dos rótulos (4 mudanças) | 154 | 1.321 | [829, 2.178] |
| Rodadas 1 e 2 | 244 | 1.167 | [868, 1.571] |
| **Rodadas 1 a 3 (amostra usada)** | 394 | **1.039** | **[859, 1.246]** |

Cada valor está dentro do intervalo do anterior. A queda vem de achar menos quadras nas células sem detecção do que a
primeira amostra pequena sugeria.

**Variância que resta** (decomposição aproximada): B sem detecção, 46%; sorteio da fase 2a em B, 31%; estrato A, 13%;
B com detecção, 7%; C, 3%.

## 8. Experimentos de melhoria do detector

Como o desenho está congelado (seção 4), cada experimento troca só ŷ e é avaliado com os mesmos rótulos. Nenhum
experimento usa as células auditadas para treino ou calibração. Com um detector diferente, `n_tp` não se aplica, e as
métricas são por contagem na célula.

### 8.1 Limiar de confiança menor e guarda por embedding (DINOv2)

A ideia: deixar o YOLO propor mais caixas e barrar os erros depois, com o verificador de linhas e cor e com a
similaridade de embeddings. Detalhes em [RESULTS_conf_dino.md](outputs/experiments/RESULTS_conf_dino.md).

| Limiar · guardas | Contadas | Estimativa [IC 95%] | Revocação | Precisão |
|---|---:|---|---:|---:|
| **0,25 · linhas e cor (principal)** | 524 | 1.039 [859, 1.246] | 0,67 | 0,87 |
| 0,10 · linhas e cor | 572 | 1.070 [877, 1.284] | 0,69 | 0,83 |
| 0,05 · linhas e cor | 601 | 1.093 [898, 1.313] | 0,71 | 0,82 |
| 0,05 · só DINOv2 | 591 | 1.075 [869, 1.304] | 0,68 | 0,79 |
| 0,05 · linhas e cor + DINOv2 | 568 | 1.062 [866, 1.277] | 0,68 | 0,83 |

- Baixar o limiar troca precisão por pouca revocação, e o IC não estreita.
- O verificador barra as caixas erradas melhor que o DINOv2. O DINOv2 separa quadras de recortes aleatórios (AUC ≈ 0,99), mas não de poliesportivas e quadras apagadas (AUC 0,60–0,80), que são os erros que importam.
- Decisão: manter 0,25 com linhas e cor.

### 8.2 Ajuste fino do YOLO11s-OBB em São Paulo

375 recortes fora da auditoria, com rótulos fracos do OSM e pseudo-rótulos; 5 épocas em CPU (2,7 h). Detalhes em
[RESULTS_finetune.md](outputs/experiments/RESULTS_finetune.md).

| Modelo (limiar 0,25) | mAP50 de validação | Revocação | Precisão | Estimativa [IC 95%] |
|---|---:|---:|---:|---|
| **zero-shot** | 0,29 | 0,67 | 0,87 | 1.039 [859, 1.246] |
| ajustado | 0,41 | 0,78 | 0,53 | 991 [357, 1.465] |

- O ajuste acha mais quadras, mas inventa muito mais.
- O IC fica quase três vezes mais largo: uma caixa falsa numa célula sem detecção pesa 26 (B) ou 251 (C).
- Decisão: **não adotar**. A melhora no mAP de validação não se traduziu em melhora do estimador.
- Foi um treino curto, com rótulos ruidosos. O notebook [`finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) treina mais épocas em GPU; esse modelo não faz parte dos resultados.

### 8.3 Censo: detector no município inteiro

O detector zero-shot (limiar 0,25, mesmos filtros) passou em **todas as 25.142 células** (`make census`), e a mesma
auditoria de 394 células corrige o total. Aqui não há sorteio da fase 2a: ŷ é conhecido em toda a cidade e a única
incerteza vem da correção. As 3.334 células da amostra mantêm o d do sorteio; nas demais, d é a detecção do censo
(`data/labels/main/design_census.csv`).

| Estrato | Células | Contado pelo detector | Correção | Estimativa |
|---|---:|---:|---:|---:|
| A | 334 | 446 | +133 | 579 |
| B | 5.945 | 263 | +148 | 411 |
| C | 18.863 | 99 | −58 | 41 |
| **Total** | 25.142 | **808** | **+223** | **1.031** [884, 1.213] |

- **A amostra previu bem o censo:** a contagem expandida era 798, e o censo contou 808.
- **A estimativa quase não mudou** (1.039 para 1.031), e o IC ficou mais estreito (de 387 para 329 de largura).
- **Ponto fraco:** a correção de C com detecção (−58) vem de só 4 células auditadas, extrapoladas para 77. Nas 18.786 células de C sem detecção, a auditoria viu 75 e não achou quadra.
- Mapa de todas as detecções: [outputs/census/maps/quadras.html](outputs/census/maps/quadras.html).

**Sensibilidade ao limiar no município inteiro** (`make census-conf005`):

| Limiar | Contado pelo detector | Estimativa [IC 95%] | Revocação | Precisão | A | B | C |
|---|---:|---|---:|---:|---:|---:|---:|
| **0,25 (principal)** | 808 | 1.031 [884, 1.213] | 0,67 | 0,85 | 579 | 411 | 41 |
| 0,05 | 1.025 | 1.131 [972, 1.306] | 0,72 | 0,80 | 582 | 446 | 103 |

Os intervalos se sobrepõem, mas a diferença de 100 quadras é maior do que a vista na amostra (1.039 para 1.093). Mais da
metade dela está no estrato C. Com limiar 0,05 aparecem caixas novas em células de C sem detecção, e as 75 células
auditadas ali não têm nenhuma delas. Por isso a correção não as alcança e o intervalo não reflete essa dúvida. A
estimativa principal continua a de 0,25, escolhida antes deste resultado.

## 9. Qualidade dos rótulos

- **Todos os rótulos foram feitos por um assistente de IA (Claude)** e ainda não foram validados por uma pessoa. A coluna `labeler` distingue as células da rodada 1 (`claude`, 154) das rodadas 2 e 3 (`claude-extra`, 240).
- A rodada 1 teve revisão das células de maior peso, uma segunda rotulagem cega de 30 células (seção 9.1) e uma segunda passada de revisão, que mudou 4 rótulos, todos removendo quadras. 43 células estão marcadas como incertas.
- **As rodadas 2 e 3 tiveram uma passada só**, com ampliação dos casos suspeitos e sem segundo rotulador. Quadra não vista aqui baixa a estimativa e estreita o IC por engano.
- A conferência humana é o passo pendente mais importante.

### 9.1 Concordância entre rotuladores

**Protocolo.** Foram sorteadas 30 células da auditoria, 5 por sub-estrato (h, d). Um segundo rotulador (outra instância do
Claude, `labeler=claude-blind`) as rotulou do zero. Ele recebeu as mesmas folhas e as mesmas definições, mas não viu os
rótulos nem as notas da primeira rodada (`data/labels/blind/`).

| Medida (30 células) | Valor |
|---|---:|
| `y_true` idêntico | 80% (24/30) |
| `n_tp` idêntico | 90% |
| Presença (y > 0) concordante | 87%, κ de Cohen = 0,74 |
| Erro absoluto médio em y | 0,23 quadra por célula |
| Total de quadras: 1ª rodada / cega | 31 / 24 |

**As 6 divergências** são todas da primeira rodada contando a mais: 4 em A, 1 em B com detecção e 1 em C com detecção.
**Nenhuma está nas células sem detecção de B e C**, que têm peso 192 e 627. Em todas, a causa é a mesma fronteira de
definição: quadras com marcação de futsal ou basquete além das linhas de tênis, ou um layout de vôlei (~9 × 18 m).

**Adjudicação.** O primeiro rotulador (Claude) reviu as 6 com recortes a 0,12 m/px e marcações de futsal ou basquete eram visíveis em 5. A sexta é a
quadra de 9 × 18 m. Pela regra de `docs/definicoes.md` (qualquer marcação de futsal ou basquete deixa a quadra de fora),
foi adotado o rótulo cego nas 6, com a nota "adjudicado". A estimativa da época foi de 1.398 para 1.345. A versão anterior
ficou em `labels.pre_adjudication.csv`.

**Leitura.** A primeira rodada tendia a contar poliesportivas com linhas de tênis. O erro foi sistemático (viés de
+0,23 por célula na amostra de 30) e não aleatório, e a adjudicação o corrige onde foi observado. Nas outras células da
rodada 1 pode haver o mesmo viés. A revisão humana deve começar pelas células incertas, procurando poliesportivas.

## 10. Limitações

1. **Quadras sob árvores ou totalmente na sombra.** São descobertas pela definição, mas invisíveis na foto. O modelo e a auditoria perdem as mesmas quadras, então a estimativa é um limite inferior para elas.
2. **Casos de fronteira de definição.** Poliesportivas com linhas de tênis, telas de sombreamento e quadras apagadas. As regras estão escritas, mas a aplicação depende do rotulador.
3. **Uma data só.** A resposta vale para o voo de 2020.
4. **Rotulador não humano** (seção 9). A discordância na rotulagem cega (31 contra 24 quadras em 30 células) é da ordem da largura do IC.
5. **Eventos raros** (seção 7). As células sem detecção de B têm 4 quadras em 225 e as de C, nenhuma em 75. O IC é sensível a elas.
6. **Detector sem ajuste fino na rodada principal.** A versão curta que testei não serviu (seção 8.2).
7. **OSM como estrato e como rótulo fraco.** O OSM define os estratos e calibra os limiares, mas não entra no estimador. Um OSM ruim aumenta a variância, não o viés.

## 11. Reprodutibilidade

- A amostra auditada está em `data/labels/main/audit_sample.csv`. Se o arquivo for apagado, `make audit` a sorteia de novo com as mesmas sementes.
- Semente 20261205, configuração versionada em `configs/` (herança via `base:`) e ambiente fixado em `uv.lock`.
- `make all`: setup, pesos, fase 1 e fase 2 de ponta a ponta, já com os 394 rótulos. Cerca de 1 h 15 em CPU livre (19 min de download, 37 min de detecção). Uma execução limpa, do zero numa pasta nova e com a máquina ocupada, levou 2 h 39 e reproduziu a estimativa da época com diferença de uma quadra (uma caixa no limiar do verificador).
- `make reproduce`: tudo, ou seja, `make all`, experimentos 8.1 e 8.2 e os censos. Leva a maior parte de um dia em CPU.
- `make reestimate`: recalcula todas as estimativas depois de mudar rótulos. Precisa dos arquivos locais gerados por `make all`.
- `make summary`: reúne os resultados de todas as rodadas em `outputs/SUMMARY.md`.
- `make test`: testes unitários do estimador, do desenho congelado, da geometria e do verificador.
- Saídas: `outputs/tables/`, `outputs/figures/`, `outputs/maps/quadras.html`, `outputs/explorer/index.html`.
