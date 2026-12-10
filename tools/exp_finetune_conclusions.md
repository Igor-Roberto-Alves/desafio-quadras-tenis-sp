## 6. Conclusões

1. **O ajuste acha mais quadras.** No limiar 0,25, a revocação ponderada por contagem sobe de 0,67 para 0,78, e o mAP50 de validação de 0,29 para 0,41.
2. **Mas inventa muito mais.** A precisão cai de 0,87 para 0,53 e o erro médio por célula sobe de 0,15 para 0,19.
3. **O IC fica quase três vezes mais largo** (1.109 contra 387). Uma caixa falsa numa célula sem detecção de B ou C entra na correção com peso de cerca de 26 ou 250.
4. **A estimativa continua compatível** (991 contra 1.039), como esperado: a auditoria corrige o viés de qualquer detector.
5. **Decisão: não adotar.** O modelo principal continua o zero-shot. Por isso o censo com o modelo ajustado (`make census-finetune`) não foi rodado.
6. **Limite do experimento.** Foram só 5 épocas em CPU, com rótulos fracos do OSM. Isso não mostra que ajuste fino não funciona, só que esta versão curta não serve. Um treino mais longo em GPU (`notebooks/finetune_colab.ipynb`) é o próximo passo.
