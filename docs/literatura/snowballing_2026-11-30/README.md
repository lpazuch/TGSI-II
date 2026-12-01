# Snowballing registrado — 30/11/2026

Este é um registro do snowballing feito em 30/11/2026 para reforçar a seção 3 (Trabalhos Relacionados), segundo Wohlin (2014). Ele substitui o levantamento exploratório do TGSI I, que não tinha registro. Foi feita **uma iteração** de busca para trás e para frente a partir de nove sementes, em duas levas no mesmo dia:

- **leva 1:** as três sementes já discutidas no artigo;
- **leva 2:** seis sementes adicionais, também tiradas do levantamento bibliográfico do TGSI I.

## Conjunto inicial

| Leva | Código | Trabalho | OpenAlex |
|---|---|---|---|
| 1 | XIA2024 | Xia (2024), ARIMA × LSTM para preços agrícolas | W4393586214 |
| 1 | GASTLI2021 | Gastli, Nassar e Karray (2021), satélite e CNN-LSTM | W3204546865 |
| 1 | YAZDANPANAH2024 | Yazdanpanah et al. (2024), DS-NLMS, soja no Brasil | W4404577340 |
| 2 | RAY2023 | Ray et al. (2023), ARIMA-LSTM com Random Forest, *Applied Soft Computing* | W4387826795 |
| 2 | GUINDANI2024 | Guindani et al. (2024), mineração de texto sobre métodos de previsão de commodities agrícolas, *Heliyon* | W4404554663 |
| 2 | CHEN2025 | Chen et al. (2025), aprendizado profundo para futuros de soja, *Front. Agric. Sci. Eng.* | W4411075675 |
| 2 | FRAYDASILVA2022 | Fray da Silva et al. (2022), tendência do preço da soja com preços e sentimento de textos | W4226020273 |
| 2 | PATIL2023 | Patil et al. (2023), aprendizado de máquina para preços agrícolas, *IJETT* | W4389570280 |
| 2 | MENG2010 | Meng e Sun (2010), flutuação do preço da soja e teoria do caos, ICCMS | W1997533342 |

Patil et al. (2023) é o trabalho que o artigo citava, por engano, como "Nguyen et al. (2024)".

## Fontes e procedimento

- **Fonte principal:** API do OpenAlex, consultada em 30/11/2026.
  - Busca para trás: campo `referenced_works` de cada semente.
  - Busca para frente: filtro `cites:` com a semente.
  - Script: `coleta_openalex.py` (paginação por `page=`, porque a paginação por cursor passou a exigir chave de API).
- **Resumos que faltavam no OpenAlex:** buscados no Crossref e no Semantic Scholar.
- **Triagem da leva 1:** por título e resumo, para todos os trabalhos. As decisões estão em `triagem.py` e o resultado, sem os resumos, em `triagem_iteracao1.csv`.
- **Triagem da leva 2:** em duas fases.
  - **Fase 1:** regra explícita no título (`regra_titulo.py`). Passa o trabalho cujo título menciona preço, produto ou commodity agrícola e previsão; os demais são excluídos como E1.
  - **Fase 2:** leitura do resumo, com as decisões em `triagem_iteracao2.py`. O resultado, sem os resumos, está em `triagem_iteracao2.csv` (coluna `fase`).

Os resumos não são versionados, por serem material das editoras.

## Critérios definidos antes da triagem

Para ser **incluído**, o trabalho precisava atender a todos os critérios:

- **I1:** estudo primário que prevê o preço de produto agrícola;
- **I2:** compara o modelo com ao menos uma alternativa ou baseline;
- **I3:** publicado em periódico ou em anais de evento (preprints excluídos);
- **I4:** escrito em inglês ou português.

O trabalho era **excluído** em qualquer destes casos:

| Código | Motivo |
|---|---|
| E1 | prevê apenas produtividade ou produção, ou o objeto não é produto agrícola |
| E3 | revisão, bibliometria, livro, capítulo de livro, dissertação, material editorial ou duplicata |
| E4 | idioma fora de I4 |
| E5 | sem resumo disponível para a triagem |
| E6 | sistema ou aplicação sem comparação de modelos relatada |

Entre os incluídos, foram **selecionados** os trabalhos que cobrem pelo menos duas das cinco dimensões:

| Código | Dimensão |
|---|---|
| X | variáveis exógenas |
| V | validação temporal explícita (walk-forward ou rolling, com controle de vazamento) |
| C | avaliação em período de choque |
| S | baseline ingênuo ou teste de significância |
| G | soja ou outro grão |

Uma dimensão só foi marcada quando aparece de forma explícita no resumo.

**Regra para a discussão no artigo:** são discutidos individualmente os selecionados que cobrem ao menos três dimensões e têm DOI verificável, além do único que avalia período de crise (dimensão C).

## Contagens

| Etapa | Leva 1 | Leva 2 | Total |
|---|---|---|---|
| Registros recuperados (para trás + para frente) | 67 (20 + 47) | 477 (183 + 294) | 544 |
| Distintos e novos (sem duplicatas internas nem com a leva 1) | 67 | 458 | 525 |
| Excluídos pelo título (fase 1) | — | 373 | 373 |
| Resumos lidos | 67 | 85 | 152 |
| Excluídos na leitura do resumo | 45 | 34 | 79 |
| Incluídos | 22 | 51 | 73 |
| Selecionados (≥2 dimensões) | 4 | 15 | 19 |

Motivos de exclusão na leitura do resumo:

- leva 1: E1 32, E5 5, I2 3, E6 2, E3 2, E4 1;
- leva 2: E3 10, E5 10, I2 5, I3 5, E1 2, E6 2.

Na leva 2, os registros brutos por semente foram:

- RAY2023: 49 para trás, 220 para frente;
- GUINDANI2024: 64 para trás, 34 para frente;
- FRAYDASILVA2022: 63 para trás, 2 para frente;
- PATIL2023: 30 para frente;
- MENG2010: 7 para trás, 3 para frente;
- CHEN2025: 5 para frente.

Nenhuma referência de PATIL2023 e CHEN2025 está no OpenAlex. Na leva 1, as referências de YAZDANPANAH2024 também não estão no OpenAlex, no Crossref nem no Semantic Scholar, porque a editora as omitiu. Nesses três casos, a busca para trás depende da lista de referências do PDF e não foi feita.

## Selecionados

| Leva | Trabalho | Dim. | DOI | No artigo |
|---|---|---|---|---|
| 1 | Harrath e Bhutta (2026), AIBThings: milho; XGBoost/LightGBM com clima e fenologia; walk-forward; Diebold-Mariano; ablação | XVSG | 10.1109/AIBThings71029.2026.11771319 | sim |
| 2 | Wang et al. (2026), *Systems* 14(9): futuros de soja de Dalian; protocolo causal; passeio aleatório e Diebold-Mariano | XVSG | 10.3390/systems14091152 | sim |
| 1 | Orozco Cirilo et al. (2026), *Forecasting* 8(5): trigo, milho e soja, mensal; persistência e ARIMA(1,1,0); Diebold-Mariano | VSG | 10.3390/forecast8050092 | sim |
| 2 | Li et al. (2026), *Foods* 15(13): alho, cebolinha e gengibre; walk-forward; persistência; Diebold-Mariano | XVS | 10.3390/foods15132305 | sim |
| 2 | Murtani, Kobi e Imelda (2026), *MALCOM* 6(1): onze alimentos na Indonésia; walk-forward | XVG | 10.57152/malcom.v6i1.2572 | não: o DOI não resolvia em 30/11 |
| 2 | Benjamim et al. (2026), *Rev. Geopolítica* 17(6): futuros de soja e notícias do agronegócio brasileiro; benchmark ingênuo; MCS | XSG | 10.56238/revgeov17n6-094 | sim |
| 2 | Lourdeena, Graceline Jasmine e Febin Daya (2026), *Front. Artif. Intell.* 9: arroz na Índia; clima; Diebold-Mariano | XSG | 10.3389/frai.2026.1815838 | sim |
| 2 | Ojeda Beltran et al. (2026), *Expert Syst. Appl.* 299: milho na Colômbia; CBOT; Diebold-Mariano | XSG | 10.1016/j.eswa.2025.129822 | sim |
| 1 | Harbaoui (2025), ICAISC: trigo; ARIMA × LSTM no período pós-crise (COVID-19 e guerra) | CG | 10.1109/ICAISC64594.2025.10959395 | sim (único com C) |
| 1 | Park e Hong (2026), *Korean J. Agric. Sci.* 53(3): cebola; walk-forward sem vazamento; Diebold-Mariano | VS | 10.7744/kjoas.530305 | não (2 dim.) |
| 2 | Nove trabalhos com duas dimensões (XG ou VG): ver `triagem_iteracao2.csv` | — | — | não |

Ağan e Çelik (2025, *Borsa Istanbul Review*) avaliam commodities agrícolas em nove crises. O trabalho ficou como incluído, mas não foi selecionado: o texto completo não pôde ser acessado em 30/11 e o resumo não informa quais são as commodities.

## Limites

- Só uma iteração. Não houve uma segunda rodada a partir dos novos incluídos.
- Uma única base bibliográfica principal (OpenAlex), cuja cobertura de anais e de referências é incompleta.
- Na leva 2, a fase 1 excluiu trabalhos só pelo título.
- A triagem foi feita por uma só pessoa, por título e resumo, sem leitura integral. A síntese da seção 3 também se baseia nos resumos, e os textos completos devem ser lidos antes da versão final.
