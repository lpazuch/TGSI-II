# Execução definitiva — 27/11/2026

| Item | Valor |
|---|---|
| Commit do código | `2a6d8f9f566ba3ea0db7754b5ae78a42af8cd48b` (árvore limpa) |
| Base | `dataset_manifest.json`: 239 linhas, 60 colunas, SHA-256 `a686e62b07f1a507ee4fa3b53c1057c940e965c8838c941ccc855d6c27c0df2a` |
| Execução | 18:20:52 → 18:29:11 (−03), código de saída 0 (`logs/run_info.txt`) |
| Avisos / convergência | nenhum aviso, erro ou falha de convergência em `logs/run_experiments.log` (`PYTHONWARNINGS=default`) |
| Reprodução | `holdout_12m.py` reexecutado no mesmo ambiente: previsões idênticas (diferença máxima 0,0) |

**Conteúdo:**
- `resultados/<experimento>/`: previsões por origem, métricas, testes
  estatísticos, tabelas e todas as figuras geradas.
- `logs/`: saída de `build_dataset.py`, dos 47 testes e de
  `run_experiments.py`. Os caminhos locais foram trocados por `<repo>`,
  `<scratchpad>` e `<home>`.
- `ambiente/`:
  - `ambiente.txt`: Python, sistema operacional, arquitetura e `pip freeze`;
  - `sha256_data_raw.txt`, `sha256_data_processed.txt` e
    `sha256_resultados.txt`: hashes da entrada, da base e dos resultados.

**Configurações, hiperparâmetros e sementes:** estão em
`docs/methodology.md` §15.1. Os comandos foram:

    PYTHONPATH=src python scripts/build_dataset.py
    PYTHONPATH=src python -m pytest -v
    PYTHONWARNINGS=default PYTHONPATH=src python -u scripts/run_experiments.py

**Licença:** as previsões contêm a coluna `actual`, uma adaptação da série
CEPEA sob CC BY-NC 4.0 (`data/raw/LICENSE-CEPEA.md`).

**Rótulo legado:** a amostra longa é identificada como `walkforward_216` em
`diebold_mariano/dm_results.csv`. Ela tem n = 215 previsões; o nome foi
mantido para não alterar o código congelado.
