# Rodada de confirmação no commit consolidado (02/12/2026)

Esta rodada repete, do zero, toda a execução experimental sobre a versão
consolidada do repositório, conforme solicitado pela orientação em 02/12/2026.
O protocolo, os hiperparâmetros, as sementes e a base continuam os aprovados em
`2a6d8f9`. Entre `2a6d8f9` e o commit executado, nenhum arquivo de código, de
testes, de dados ou de dependências mudou (`src/`, `experiments/`, `scripts/`,
`tests/`, `configs/`, `data/`, `requirements.txt`, `pyproject.toml`). Os commits
intermediários alteraram só a documentação.

## Ficha

| Item | Valor | Evidência |
|---|---|---|
| Commit executado | `3ce202190fe34350b058b1a78064281c6ac33695`, branch `revisao-2026-11-24`, clone novo do GitHub, árvore limpa | `logs/run_info.txt` |
| Ambiente | ambiente virtual novo, criado conforme o README (`python3.12 -m venv`, `pip install -r requirements.txt`, `pip install -e .[dev]`); Python 3.12.6; macOS 26.5, arm64, Apple M2 | `ambiente/ambiente.txt` (com `pip freeze`) |
| Início / fim | 02/12/2026 15:35:22 → 15:56:25 (−03); código de saída 0 nas três etapas | `logs/run_info.txt` |
| Base | reconstruída a partir de `data/raw/` em clone sem `data/processed/`. `features_monthly_modeling.csv`: 239 linhas × 60 colunas (54 variáveis explicativas e 6 de identificação e alvo); entradas de abr/2006 a fev/2026; alvos de mai/2006 a mar/2026; SHA-256 `a686e62b07f1a507ee4fa3b53c1057c940e965c8838c941ccc855d6c27c0df2a` | `dataset_manifest.json`; `logs/build_dataset.log`; `ambiente/sha256_data_processed.txt` |
| Testes | 47 de 47 aprovados | `logs/pytest.log` |
| Experimentos | holdout de 12 meses, resíduos e sensibilidade do ARIMA, correlação cruzada, avaliação longa (choque), seleção e ablação, Diebold-Mariano; nenhum aviso, erro ou falha de convergência (`PYTHONWARNINGS=default`) | `logs/run_experiments.log`; `resultados/` |
| Sementes | `random_state=42` no Random Forest e no XGBoost; ablação com 30 permutações e semente 42 | `docs/methodology.md` §15.1 |

Comandos:

    PYTHONPATH=src python scripts/build_dataset.py
    PYTHONPATH=src python -m pytest -v
    PYTHONWARNINGS=default PYTHONPATH=src python -u scripts/run_experiments.py

## Comparação com a execução definitiva de 27/11/2026

`conferencia/comparacao_2026-11-27.csv` compara os 32 arquivos gerados (17 de
dados e 15 figuras) com `../2026-11-27_execucao_definitiva/resultados/`.

- **Entrada e base:** os hashes de `data/raw/` e de `data/processed/` são
  idênticos aos de 27/11.
- **Idênticos byte a byte:** 24 arquivos: as 15 figuras, os resultados do
  ARIMA (resíduos e sensibilidade), da correlação cruzada, as origens do
  holdout e as métricas por período da avaliação longa (arredondadas a seis
  casas pelo código).
- **Diferença no último dígito:** 8 arquivos (previsões do holdout e da
  avaliação longa, ablação, importância e Diebold-Mariano), com diferença
  absoluta máxima de 2,2 × 10⁻¹³. A diferença aparece só nas previsões do
  Random Forest e no que delas depende. O Random Forest usa `n_jobs=-1`, e a
  soma das previsões das árvores em paralelo pode ocorrer em ordem diferente
  a cada execução, o que muda o último bit do número de ponto flutuante. Não
  há diferença em nenhuma casa decimal publicada.
- **Bibliotecas:** as versões fixadas no `requirements.txt` são as mesmas.
  Mudaram só pacotes indiretos (`fonttools` 4.68.0 → 4.69.1, `pytest` 9.2.0
  → 9.1.1). O ambiente de 27/11 tinha ainda `defusedxml` e `lxml`, que não
  são dependências do projeto.

Os resultados das versões anteriores à correção do REV-01 continuam
preservados em `../2026-11-24_provisorio_sem_abril/` e `../rev04/`. As
diferenças entre eles e os atuais estão explicadas em `docs/methodology.md`
§13 e §14.

## Conferência com o artigo

`conferencia/confere_artigo.py` compara, com o arredondamento do artigo, os
números das Tabelas 2, 3 e 4 e do texto das Seções 4.4 e 4.5 com os arquivos
desta rodada. Resultado: **76 de 76 valores conferem**
(`conferencia/conferencia_artigo.csv`).

    python conferencia/confere_artigo.py resultados conferencia/conferencia_artigo.csv

## Licença e dados pessoais

As previsões trazem a coluna `actual`, uma adaptação da série CEPEA sob
CC BY-NC 4.0 (`data/raw/LICENSE-CEPEA.md`). Os caminhos locais foram
substituídos por `<repo>`, `<scratchpad>` e `<home>`. Nenhum arquivo contém
credenciais.
