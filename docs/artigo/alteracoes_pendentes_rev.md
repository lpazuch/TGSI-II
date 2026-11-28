# Alterações no artigo (REV-01 a REV-08) — execução definitiva de 27/11/2026

O artigo `TGSI II - Artigo - Final.docx` foi atualizado com **controle de
alterações** (autor "Claude", 124 edições). A revisão pode ser feita no Word
em **Revisão → Aceitar/Rejeitar**. Todos os números vêm da execução
definitiva: código `2a6d8f9`, base `a686e62b…`, com detalhes em
`docs/methodology.md` §15.

| Local | Item | O que mudou |
|---|---|---|
| Abstract e Resumo | REV-08 | 239 meses; alinhamento das variáveis à data de publicação; novo ranking do holdout (RF 2,667; XGB 2,763; ARIMA 2,790; persistência 2,975) sem diferença significativa; 215 previsões; ablação sem melhoria consistente |
| Introdução | REV-01 | menção ao alinhamento das variáveis à data de disponibilidade |
| Quadro 1 | REV-08 | razão choque/pré-choque de 2,5× a 5,3× |
| §4.1 | REV-01/02/03 | regra de disponibilidade e latências estimadas (não limites comprovados); 239 pares, alvos até mar/2026, exclusão de abr/2026; imputados não são medições reais |
| §4.2 | REV-03/05 | descarte de variáveis vazias no treino; origens e treino do holdout; janelas do ARIMA; redação do orientador para a manutenção do (1,1,0); novo Ljung-Box, ACF e CCF |
| §4.3 | REV-03/07/08 | texto do holdout reescrito; Tabela 2; sensibilidade; choque (215, novos MAE); 48 a 54 variáveis e transição da umidade do solo; diferenças e sobreposição entre as amostras; Tabela 3; texto do orientador sobre não equivalência; Bonferroni e Newey-West revistos |
| §4.4 | REV-06 | critério heurístico; dependência da janela; ablação só sobre as selecionadas; janelas sobrepostas; câmbio selecionado nos dois modelos; Tabela 4; leitura da ablação reescrita, já que o holdout favoreceu o conjunto completo; texto do orientador sobre o condicionamento do resultado |
| §4.5 | REV-01/03/05/07 | sobreposição e não equivalência; imputação; latências estimadas e versões consolidadas; Ljung-Box nos lags 12, 18 e 24; texto do REV-05 sobre o conjunto de teste; teste de disponibilidade |
| §5 | REV-06/08 | conclusões refeitas com os novos resultados |
| Figuras 1 a 10 | REV-08 | substituídas pelas da execução definitiva. A troca de imagem não aparece no controle de alterações |

**Não verificado visualmente:** o arquivo foi validado (estrutura XML e
controle de alterações), mas não foi renderizado aqui. Confira no Word a
paginação, as tabelas e as figuras.

# Respostas aos 21 comentários da revisão da orientação (docx de 24/11/2026)

Aplicadas sobre a versão acima, também com controle de alterações (autor
"Claude"). Nenhum experimento novo foi executado. Rejeitar todas as alterações
devolve o mesmo texto da versão anterior a esta revisão (conferido com pandoc).

| # | Tipo | Resposta | Local |
|---|---|---|---|
| 1 | Rec. | Título qualificado: "…com Controle de Vazamento Temporal na Validação e nas Transformações". "Livre de/sem vazamento" trocado por "com controle de vazamento temporal" (Introdução, Quadro 1, §4.1, §4.3, §5). Resumo/Abstract: "corrigiu as fontes de vazamento temporal identificadas" | Título, Resumo, Abstract, §1, Quadro 1, §4.1, §4.3, §5 |
| 2 | Rec. | ACF/PACF por extenso. Também CEPEA/ESALQ, NDVI, BRL/USD, DS-NLMS, LSTM, CNN, CBOT, PTAX, POWER/NASA, INMET, AppEEARS, MODIS, SMAP e HLN na primeira ocorrência do corpo | §1, §2, §3, §4.1, §4.2, §4.3 |
| 3 | Obrig. | Jiang et al. (2025) → Albelali e Ahmed (2025) | §2 |
| 4 | Rec. | RMSE, MAPE e R²: nome, sigla e interpretação mínima | §2 |
| 5 | Obrig. | §3 declara que o levantamento foi exploratório, iniciado no TGSI I, sem registro de datas, quantidades nem critérios formais de exclusão. "Busca para frente" foi reescrita como consultas a bases, porque o texto original descrevia buscas em bases, e não pelos trabalhos que citam os artigos-semente. **Os artigos-semente não estão identificados: falta confirmação do autor** | §3 |
| 6 | Rec. | Os três trabalhos são justificados por dois critérios verificáveis (preveem preço agrícola e comparam o modelo com ao menos uma alternativa) e pela cobertura das dimensões do Quadro 1. A escolha é declarada qualitativa e a revisão, exploratória | §3 |
| 7, 8 | Obrig. | Já atendidos no REV-02: alvos até mar/2026, exclusão de abr/2026, exportação de 07/04/2026 | §4.1 |
| 9 | Obrig. | Já atendido no REV-03: coluna sem valores no treino é descartada; 48 a 54 variáveis | §4.2, §4.5 |
| 10 | Rec. | Composição corrigida: 6 colunas para câmbio, Brent, precipitação, temperatura média, NDVI e umidade do solo; 5 para umidade relativa e vento (sem anomalia); 1 para as temperaturas máxima e mínima; 4 de calendário; 2 de preço. Total 54 em 13 variáveis de origem, conferido com `tests/test_ablation_groups.py`. Lista completa: `docs/verification_evidence/rev01_disponibilidade_54_variaveis.csv` | §4.2, §4.4 |
| 11 | Rec. | Anomalias sem mês-calendário anterior (primeiros anos; antes do SMAP) ficam ausentes e são imputadas pela mediana do treino | §4.2 |
| 12 | Rec. | AIC por extenso | §4.2 |
| 13 | Rec. | HAC por extenso | §4.3 |
| 14 | Rec. | Já atendido no REV-07: configurações leves e não independência das amostras | §4.3, §4.5 |
| 15 | Obrig. | §4.4 renomeada para "Seleção de variáveis e ablação das variáveis relevantes". O texto explica que não é a ablação por grupos (econômicas, climáticas, sensoriamento) prevista no TGSI I. Resumo, Abstract e Introdução ajustados. Nenhuma ablação por grupo foi executada (o código tem `feature_group`, mas a execução definitiva só tem as configurações `todas_54`, `relevantes`, `sem_preco_brl` e `sem_cambio`) | §1, §4.4, Resumo, Abstract |
| 16 | Rec. | Conclusão delimitada: t+1, variáveis em nível, ponto único, janelas | §4.4, §5 |
| 17 | Obrig. | Já atendido no REV-01 (regra de disponibilidade) | §4.1 |
| 18 | Rec. | Repositório público https://github.com/lpazuch/TGSI-II e commit `2a6d8f9`. A tag `tgsi-ii-final` só será citada depois de criada | §4.5 |
| 19 | Rec. | Já atendido no REV-07/08: significância só nas 215 previsões; holdout sem diferença | §5 |
| 20 | Rec. | Trabalhos futuros explicam que a previsão do câmbio, o LSTM e os intervalos de previsão do TGSI I não foram executados e por quê. Isso resolve também a remissão do §2 aos "trabalhos futuros" | §5 |
| 21 | Obrig. | Nova referência ALBELALI; AHMED (ordem alfabética), JIANG excluída. **Data de acesso "12 abr. 2026" mantida: confirmar se corresponde à consulta real** | Referências |

Também foram corrigidas as propriedades do arquivo (título, descrição e
categoria ainda diziam "TGSI I").
