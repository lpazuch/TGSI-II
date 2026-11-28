# Registro da execução definitiva para conferência (28/11/2026)

Este documento reúne o registro da rodada definitiva de 27/11/2026, para apoiar
a reprodução independente e o confronto numérico da orientação. Ele **não**
substitui essa reprodução: todos os valores abaixo vêm da execução do
acadêmico. Nenhum experimento foi reexecutado para este documento. O
protocolo, os hiperparâmetros, as sementes e a base permanecem os de
`2a6d8f9`.

Os caminhos são relativos a esta pasta, salvo indicação.

## 1. Ficha de execução

| Registro | Situação | Evidência |
|---|---|---|
| Commit e estado do clone | `2a6d8f9f566ba3ea0db7754b5ae78a42af8cd48b`, árvore limpa (0 alterações) | `logs/run_info.txt` |
| Data e duração | 27/11/2026, 18:20:52 → 18:29:11 (−03), código de saída 0 | idem |
| Ambiente | Python 3.12.6; macOS 26.5 (Darwin 25.5.0); arm64; Apple M2, 8 núcleos, 8 GB de memória; `pip freeze` completo | `ambiente/ambiente.txt`; processador e memória registrados depois, em 28/11, na mesma máquina (`complemento_2026-11-28/hardware.txt`) |
| Comandos | `build_dataset.py`, `pytest -v`, `run_experiments.py` (com `PYTHONWARNINGS=default`) | `README.md` |
| Sementes e paralelismo | `random_state=42` no Random Forest e no XGBoost; permutação da ablação com semente 42 e 30 repetições; Random Forest com `n_jobs=-1` | `experiments/*.py` e `docs/methodology.md` §15.1 (raiz do repositório) |
| Hash da base | `a686e62b07f1a507ee4fa3b53c1057c940e965c8838c941ccc855d6c27c0df2a` (239 × 60); conferido de novo em 28/11 | `dataset_manifest.json`; `ambiente/sha256_data_processed.txt` |
| Suíte automatizada | 47 de 47 testes aprovados (43,1 s) | `logs/pytest.log` |
| Inventário de saídas e hashes | SHA-256 dos 17 arquivos de dados (CSV e JSON), todos conferidos de novo em 28/11; as 15 figuras (PNG) não têm hash registrado | `ambiente/sha256_resultados.txt` |
| Avisos e convergência | nenhum aviso, erro ou falha de convergência | `logs/run_experiments.log` |
| Repetibilidade local | `holdout_12m.py` reexecutado no mesmo ambiente: diferença máxima 0,0 nas previsões | `README.md` |
| Critério de tolerância | a definir pela orientação antes do confronto | — |

## 2. Resultados do acadêmico

MAE e RMSE em R$/saca; MAPE em %; R² adimensional.

**Holdout de 12 origens** (alvos de abr/2025 a mar/2026; treino de 227 a 238 pares)

| Modelo | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Persistência | 2,974671 | 3,984019 | 2,228277 | 0,267561 |
| ARIMA(1,1,0) | 2,789578 | 3,984010 | 2,085035 | 0,267565 |
| Random Forest | 2,666973 | 4,093350 | 2,014489 | 0,226810 |
| XGBoost | 2,763086 | 4,036116 | 2,090956 | 0,248281 |

**Avaliação longa** (215 previsões, alvos de mai/2008 a mar/2026; MAE)

| Modelo | Pré-choque (140) | Choque (36) | Pós-choque (39) | Total (215) |
|---|---|---|---|---|
| Persistência | 2,544723 | 6,270615 | 4,592410 | 3,540034 |
| ARIMA(1,1,0) | 2,448449 | 6,235535 | 4,012124 | 3,366209 |
| Random Forest | 3,643610 | 15,127692 | 5,695384 | 5,938709 |
| XGBoost | 3,408015 | 18,220110 | 6,121478 | 6,380389 |

O pós-choque tem 39 previsões e não as 40 das versões históricas. A diferença
corresponde à exclusão de abril de 2026.

**Diebold-Mariano** (perda absoluta, correção HLN; p bruto / p com Newey-West;
Bonferroni sobre os seis pares de cada amostra, nível 0,0083)

| Par (A − B) | Holdout (n = 12) | Avaliação longa (n = 215) |
|---|---|---|
| ARIMA − persistência | 0,6029 / 0,4178 | 0,0970 / 0,0907 |
| ARIMA − RF | 0,9003 / 0,8524 | < 0,0001 / 0,0001 |
| ARIMA − XGBoost | 0,9709 / 0,9639 | < 0,0001 / 0,0003 |
| Persistência − RF | 0,6826 / 0,5708 | < 0,0001 / 0,0002 |
| Persistência − XGBoost | 0,6770 / 0,6286 | < 0,0001 / 0,0008 |
| RF − XGBoost | 0,8048 / 0,7672 | 0,1064 / 0,2947 |

Os recortes pré-choque, choque e pós-choque, e a perda quadrática, estão em
`resultados/diebold_mariano/dm_results.csv`. Na amostra longa, a linha aparece
com o rótulo legado `walkforward_216`, mas n = 215.

**Ablação por família e janela:** está em `resultados/ablation/ablation_metrics.csv`,
com as janelas de 12 e 60 origens e as configurações `todas_54`, `relevantes`
(preço em reais + câmbio, 7 colunas), `sem_preco_brl` e `sem_cambio`. A
importância por permutação está em `resultados/ablation/importance.csv`. As
famílias não selecionadas não foram ablacionadas individualmente.

## 3. Dimensionalidade efetiva por origem

Recontada em 28/11 a partir da base, sem executar modelos
(`complemento_2026-11-28/`):

| Variáveis efetivas | Origens | Alvos |
|---|---|---|
| 48 | 85 | mai/2008 a mai/2015 |
| 49 | 1 | jun/2015 |
| 51 | 1 | jul/2015 |
| 52 | 1 | ago/2015 |
| 53 | 9 | set/2015 a mai/2016 |
| 54 | 118 | jun/2016 a mar/2026 |
| **Total** | **215** | |

A distribuição coincide com a informada no REV-03. As colunas da umidade do
solo entram nesta ordem: primeiro o valor corrente, depois as defasagens e a
média móvel e, por último, a anomalia. O arquivo
`complemento_2026-11-28/variaveis_efetivas_por_origem.csv` lista, por origem, o
tamanho do treino e as colunas descartadas.

## 4. O que a execução não guardou

Itens que a rodada definitiva **não** gravou. Obtê-los como saída primária
exigiria alterar o código de saída (não o protocolo) e executar tudo de novo.
Nada foi alterado sem autorização da orientação.

1. **Previsões por origem da ablação:** foram salvas apenas as métricas
   agregadas por configuração e janela.
2. **Tamanho do treino e número de atributos por origem na avaliação longa:**
   `shock_period_walkforward.csv` não tem essas colunas. Elas podem ser
   reconstruídas de forma determinística a partir da base (seção 3), mas não
   são saída da própria execução.
3. **Atributos efetivos no holdout:** não registrados por origem. O treino tem
   no mínimo 227 pares e todas as 54 colunas têm valores, o que a recontagem
   confirma (54 a partir de jun/2016).
4. **Processador e memória:** registrados depois da execução, na mesma máquina.
5. **Hashes das figuras:** o inventário cobre só os arquivos de dados. Os PNG
   estão versionados no Git, cujo histórico identifica o conteúdo.
