# Complemento de 28/11/2026

Produzido **depois** da execução definitiva, sem executar modelos e sem alterar
o código congelado (`2a6d8f9`). Ver `../registro_execucao_para_conferencia.md`.

- `recontagem_variaveis_efetivas.py`: conta, por origem da avaliação longa
  (215), as colunas com ao menos um valor no treino.
  Comando: `python recontagem_variaveis_efetivas.py data/processed/features_monthly_modeling.csv variaveis_efetivas_por_origem.csv`
- `variaveis_efetivas_por_origem.csv`: resultado por origem (alvo, tamanho do
  treino, número de variáveis efetivas e colunas descartadas).
- `recontagem.log`: distribuição obtida — 48:85, 49:1, 51:1, 52:1, 53:9, 54:118.
- `hardware.txt`: processador e memória da máquina da execução.

Base lida: SHA-256 `a686e62b07f1a507ee4fa3b53c1057c940e965c8838c941ccc855d6c27c0df2a`.
