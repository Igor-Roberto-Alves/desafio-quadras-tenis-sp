# Definições do problema (congelar antes de contar)

| Ambiguidade | Decisão | Justificativa |
|---|---|---|
| Que São Paulo | Município (admin_level 8, ~1.521 km²) | Recorte administrativo inequívoco |
| Unidade de contagem | Cada superfície de jogo = 1 | Um clube com 6 quadras conta 6 |
| Célula de contagem | A quadra pertence à célula de 250 m que contém o **centro** dela | Cada quadra cai em uma única célula; nada é contado duas vezes |
| Descoberta | Sem cobertura visível; telhado ou balão inflável = coberta | Observável na imagem |
| Cobertura parcial | Tela, toldo ou lona que esconde **mais da metade** da quadra = coberta; tela de sombreamento que deixa as linhas visíveis = descoberta | Regra objetiva para os casos de fronteira encontrados na auditoria |
| O que é quadra de tênis | Superfície com geometria de tênis **e** marcação de tênis visível (linhas de fundo, de saque e laterais) | Sem marcação não dá para distinguir de piscina, laje ou quadra genérica |
| Poliesportivas com linhas de tênis | Fora: qualquer marcação de futsal ou basquete (círculo central, garrafão, áreas) | Uso principal não é tênis |
| Beach tennis, padel | Fora | Outro esporte, outra geometria |
| Quadras abandonadas | Fora quando só resta o contorno no terreno, sem piso jogável | Não são quadras em uso |
| Quadras sob árvores | Descobertas pela definição, mas contam só se a marcação estiver visível na foto | Limitação declarada: a ortofoto não as vê e a contagem fica subestimada |
| Data | Data do voo das ortofotos usadas (GeoSampa ORTO_RGB_2020) | A resposta vale para essa data |
