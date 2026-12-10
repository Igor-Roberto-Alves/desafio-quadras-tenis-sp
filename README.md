# Quantas quadras de tênis descobertas existem em São Paulo?

> CloudWalk × IMPA Tech · Desafio 2

## A resposta

**Cerca de 1.030 quadras, com intervalo de confiança de 95% entre 884 e 1.213** (município de São Paulo, ortofoto de 2020).

| | Quadras |
|---|---:|
| **Estimativa final** (detector no município inteiro + auditoria manual) | **1.031** · IC 95% [884, 1.213] |
| A mesma conta usando só uma amostra de 3.334 células | 1.039 · IC 95% [859, 1.246] |
| O que o detector sozinho contou | 808 |
| O que está mapeado no OpenStreetMap | 663 |

O enunciado pede o "número exato", mas nenhuma foto aérea permite isso: há sombras, árvores e casos de fronteira.
Por isso a resposta é uma estimativa com a incerteza declarada, um mapa de cada quadra encontrada e a medida de quanto o
método erra.

O relatório técnico completo está em [`REPORT.md`](REPORT.md), e as regras de contagem em
[`docs/definicoes.md`](docs/definicoes.md).

## Confira em um minuto

Os resultados intermediários e os rótulos estão no repositório. Não é preciso baixar imagens para refazer a conta:

```bash
uv sync                                                # instala o ambiente (baixa o PyTorch, só na primeira vez)
make test                                              # 29 testes
make estimate                                          # 1.039, pela amostra
make estimate_census CONFIG=configs/census.yaml        # 1.031, pelo município inteiro
```

Para ver as quadras no mapa, abra no navegador `outputs/census/maps/quadras.html`. Para ver o pipeline etapa por etapa,
com os exemplos descartados e o motivo, abra `outputs/explorer/index.html`.

## A ideia em três passos

1. **Um detector propõe.** Uma rede neural (YOLO11s-OBB, já treinada em imagens aéreas) marca retângulos que parecem quadras.
2. **Filtros descartam.** Tamanho e proporção precisam fazer sentido, e um recorte ampliado precisa ter as linhas de uma quadra de tênis.
3. **Uma auditoria corrige.** 394 células sorteadas são conferidas uma a uma (neste trabalho, por um assistente de IA). A diferença entre o que existe e o que o detector contou, medida ali, é somada de volta no total, e é daí que sai o intervalo de confiança.

O passo 3 é o centro do trabalho. O detector sozinho conta 808 e erra para os dois lados: inventa algumas quadras e,
principalmente, deixa de ver cerca de um terço delas.

| Quadra aprovada, com a planta oficial por cima | As linhas que o filtro enxerga | Poliesportiva, que não conta |
|---|---|---|
| ![Quadra de tênis com a planta oficial sobreposta](docs/img/quadra_planta.jpg) | ![Mapa das linhas pintadas](docs/img/quadra_linhas.jpg) | ![Quadra poliesportiva](docs/img/poliesportiva.jpg) |

## O que conta como quadra

- Município de São Paulo, na data do voo das ortofotos (2020).
- Cada superfície de jogo conta 1. Um clube com 6 quadras conta 6.
- Descoberta: sem telhado nem balão.
- Precisa de marcação de tênis visível.
- Não contam: poliesportivas (com marcação de futsal ou basquete), beach tennis, padel e quadras abandonadas.

## Pipeline

```mermaid
flowchart LR
  OSM[OpenStreetMap<br>663 quadras] --> G[Grade<br>25.142 células de 250 m]
  G --> I[Ortofotos<br>GeoSampa 2020]
  I --> D[YOLO11s-OBB<br>caixas orientadas]
  D --> P[Filtros de<br>geometria]
  P --> V[Verificador<br>linhas e cor]
  V --> A[Auditoria manual<br>394 células]
  A --> E[Estimativa<br>1.031 e IC 95%]
```

| # | Etapa | Código | O que faz |
|---|---|---|---|
| 1 | OSM | `osm.py` | quadras já mapeadas e limite do município |
| 2 | Grade e sorteio | `grid.py`, `sampling.py` | divide a cidade em células e escolhe a amostra |
| 3 | Imagens | `imagery.py` | baixa cada célula com 25 m de borda, com cache e retomada |
| 4 | Detector | `detect.py` | YOLO11s-OBB, com confiança mínima de 0,25 |
| 5 | Geometria | `postprocess.py` | converte para metros e conta a quadra só na célula do seu centro |
| 6 | Verificador | `verify.py` | recorte a 12 cm por pixel: planta oficial, bordas, círculo central e cor |
| 7 | Auditoria | `audit.py` | sorteia células e gera os mosaicos e a planilha de rótulos |
| 8 | Estimativa | `estimate.py` | estimador por diferença e bootstrap |
| 9 | Saídas | `report.py`, `explorer.py` | mapa, figuras e explorador |

Cada etapa é um subcomando de `src/quadras/cli.py`, que pode ser rodado de novo sozinho e grava um log em `outputs/logs/`.

## Como o número é calculado

A cidade é dividida em três grupos (estratos), pelo que o OpenStreetMap já sabe:

| Estrato | Critério | Células | Detector | Correção da auditoria | Estimativa |
|---|---|---:|---:|---:|---:|
| A | tem quadra no OSM | 334 | 446 | +133 | 579 |
| B | sem quadra, mas a até 1 km de uma | 5.945 | 263 | +148 | 411 |
| C | o resto | 18.863 | 99 | −58 | 41 |
| **Total** | | **25.142** | **808** | **+223** | **1.031** |

Para cada célula auditada, anoto `y` (quadras que existem) e comparo com `ŷ` (quadras que o detector contou). Dentro de
cada estrato, separando as células com e sem detecção, a média de `y − ŷ` é multiplicada pelo número de células do grupo:

```
total = Σ ŷ  (todas as células)  +  Σ grupos [ nº de células × média de (y − ŷ) na auditoria ]
```

Esse é o **estimador por diferença**. Ele continua válido mesmo com um detector ruim: um detector pior apenas deixa o
intervalo mais largo. O intervalo vem de um bootstrap com 2.000 reamostragens.

![Distribuição bootstrap das estimativas do censo](docs/img/bootstrap_censo.png)

**Detector, medido na auditoria:** precisão 0,85 (das quadras que ele aponta, quantas são reais) e revocação 0,67
(das quadras reais, quantas ele encontra).

**Se o limiar mudar.** No município inteiro, com confiança 0,05 o detector conta 1.025 e a estimativa vai a
1.131 [972, 1.306]. A principal continua a de 0,25. A diferença vem em boa parte de caixas em regiões onde a auditoria
quase não tem amostra (REPORT, seção 8.3).

**A amostra previu o censo.** Antes de rodar o município inteiro, a amostra de 3.334 células previa 798 detecções.
O censo contou 808.

## O que foi testado para melhorar

| Tentativa | Revocação | Precisão | IC 95% | Decisão |
|---|---:|---:|---|---|
| Configuração usada (confiança 0,25) | 0,67 | 0,87 | [859, 1.246] | **adotada** |
| Confiança 0,05, para propor mais caixas | 0,71 | 0,82 | [898, 1.313] | ganha pouco e perde precisão |
| Confiança 0,05 + embeddings DINOv2 como filtro | 0,68 | 0,83 | [866, 1.277] | não supera o filtro de linhas |
| Ajuste fino do YOLO com o OSM (5 épocas em CPU) | 0,78 | 0,53 | [357, 1.465] | acha mais, mas inventa demais |

Todas as linhas usam a mesma amostra e os mesmos rótulos. Detalhes:
[`RESULTS_conf_dino.md`](outputs/experiments/RESULTS_conf_dino.md) e
[`RESULTS_finetune.md`](outputs/experiments/RESULTS_finetune.md).

## Como rodar do zero

**Requisitos:** Linux, [`uv`](https://docs.astral.sh/uv/), `make` e internet. Não precisa de GPU. Reserve cerca de 5 GB
para a rodada principal e 12 GB para rodar tudo.

| Comando | O que faz | Tempo em CPU |
|---|---|---|
| `make weights pilot` | testa o pipeline num retângulo de Pinheiros/Morumbi | poucos minutos |
| `make all` | rodada principal, do OSM à estimativa | ~1 h 15 |
| `make census` | detector nas 25.142 células | 5 a 8 h |
| `make experiments-conf-dino` | limiar de confiança e DINOv2 | horas |
| `make experiments-finetune` | ajuste fino e avaliação | ~4 h |
| `make reproduce` | tudo acima, mais os censos extras | a maior parte de um dia |
| `make summary` | tabela de todas as rodadas em `outputs/SUMMARY.md` | segundos |

`make all` e `make census` retomam de onde pararam se forem interrompidos. O OSM usado está salvo em `data/raw/`, então a
rodada não muda quando o mapa online muda. Uma execução limpa de `make all` reproduziu a estimativa com diferença de uma
quadra (uma caixa no limiar do verificador).

### Saídas principais

| Arquivo | Conteúdo |
|---|---|
| `outputs/tables/estimate.json` | estimativa pela amostra, intervalos e métricas |
| `outputs/census/tables/estimate.json` | estimativa pelo município inteiro |
| `outputs/census/maps/quadras.html` | mapa de todas as detecções |
| `outputs/census/maps/quadras_detectadas.geojson` | as mesmas quadras para abrir num SIG |
| `outputs/explorer/index.html` | explorador do pipeline |
| `data/labels/main/labels.csv` | rótulos da auditoria, célula a célula |

## Estrutura do repositório

```
src/quadras/    código do pipeline (um módulo por etapa)
configs/        um YAML por rodada; os demais herdam de default.yaml
tools/          experimentos, sorteio da auditoria extra e utilitários
tests/          testes do estimador, da geometria e do verificador
data/raw/       OSM e limite municipal
data/labels/    desenho da amostra e rótulos
outputs/        tabelas, mapas, figuras e resultados dos experimentos
notebooks/      ajuste fino em GPU no Google Colab (opcional)
```

Região, tamanho das células, detector, limiares e tamanho da auditoria mudam em `configs/`, sem mexer no código.

### Ajuste fino em GPU (opcional, não entra nos resultados)

1. Depois de `make all`, rode `make finetune-data finetune-pack`.
2. Suba `dist/finetune_dataset.zip` para a raiz do Google Drive e rode [`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) com GPU.
3. Copie os pesos baixados para `models/yolo11s-obb-sp-gpu.pt` e rode `make experiments-finetune-gpu`.

## Quanto confiar no número

- **Os rótulos da auditoria foram feitos por um assistente de IA (Claude) e ainda não têm conferência humana.** Numa segunda rotulagem cega de 30 células, os totais foram 31 e 24 quadras; as divergências eram quadras poliesportivas e foram decididas pela definição.
- **O intervalo mede o erro do sorteio, não o de rotulagem.**
- **Quadras escondidas sob árvores ficam de fora.** Nem o detector nem a auditoria as veem, então o número tende a ser um piso para elas.
- **Quadras raras pesam muito.** Nas células do estrato C sem detecção não apareceu quadra em 75 conferidas; se houver alguma, o intervalo não a reflete bem.
- **A resposta vale para 2020.**

## Problemas comuns

- **Erro 502 ao baixar os pesos (`make weights`)**: o download vem das releases do GitHub e às vezes falha. Rode de novo.
- **Overpass indisponível**: só acontece se `data/raw/osm_tennis_overpass.json` for apagado.
- **`recortes ausentes`**: o download foi interrompido. Rode `make download` de novo.

## Créditos

Imagens: ortofotos GeoSampa, Prefeitura de São Paulo. Dados vetoriais: © colaboradores do OpenStreetMap.
Detector: Ultralytics YOLO11 (AGPL-3.0), pesos pré-treinados no conjunto DOTA.
