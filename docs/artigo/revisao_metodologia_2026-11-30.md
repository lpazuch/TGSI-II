# Revisão crítica da metodologia do artigo — 30/11/2026

Esta é uma leitura da versão `dea4c65` do artigo, feita do ponto de vista de um avaliador. Ela atende ao pedido do orientador de 30/11: "revisa com bastante atenção a seção de metodologia para evitar que descontem nota novamente". Nada foi alterado no artigo. Cada item traz uma proposta e aguarda decisão do autor.

Prioridade: **A** = risco de desconto; **B** = fragilidade que um avaliador atento aponta; **C** = acabamento.

## 1. Estrutura

| # | Pri. | Onde | Problema | Proposta |
|---|---|---|---|---|
| 1 | A | Seções 4 e 1 | Não há uma seção ou subseção de **método**. A §4 ("Solução Proposta") mistura método, resultados (4.3 e 4.4) e limitações (4.5). O leitor não encontra, num só lugar, a classificação da pesquisa (quantitativa, experimental), as etapas, as questões que se quer responder e os critérios de decisão. | Abrir a §4 com uma subseção curta, "Método de pesquisa" ou "Delineamento experimental", contendo: o tipo de pesquisa; 2 ou 3 questões de pesquisa (por exemplo: os modelos de árvore superam o ARIMA e a persistência sob o mesmo protocolo? as variáveis exógenas reduzem o erro em t+1?); as etapas (dados → variáveis → protocolos → métricas → testes); os critérios fixados antes dos resultados (MAE como métrica principal, Diebold-Mariano a 5% com Bonferroni, critério de relevância de média − 2 dp). Outra opção é separar uma seção de Resultados. |
| 2 | A | §4 | Os critérios de decisão estão espalhados: a métrica principal está na §2, o nível de significância e a correção de Bonferroni no meio da §4.3, o critério de relevância na §4.4. Isso dá a impressão de que foram escolhidos depois de ver os resultados. | Reunir esses critérios no item 1 e declarar que foram definidos antes da execução definitiva (o que é verdade: protocolo de `2a6d8f9`). |
| 3 | B | §4.2 / §4.5 | O ambiente computacional não aparece no artigo: linguagem, bibliotecas e versões (statsmodels, scikit-learn, xgboost), sementes (42), número de execuções. O texto só diz que "as versões das bibliotecas são fixadas". | Uma frase no item 1 ou na §4.2: "Python 3.12, statsmodels 0.14.6, scikit-learn 1.8.0, xgboost 3.2.0; sementes fixas (42); versões em `requirements.txt`". |

## 2. Protocolo e validade

| # | Pri. | Onde | Problema | Proposta |
|---|---|---|---|---|
| 4 | A | §4.3, 2º parágrafo | A **análise de sensibilidade** projeta de uma só vez os 24 meses finais da série, que incluem o holdout. O texto conclui "evidenciando robustez na escolha do histórico", o que sugere que o resultado justificou a janela usada. Isso conflita com o discurso de não tocar no teste e com o protocolo de um passo. | Declarar que é uma análise descritiva, feita sobre a série completa e não usada para nenhuma decisão (a janela expansiva foi fixada antes). Trocar "evidenciando robustez na escolha do histórico" por "indicando baixa sensibilidade do ARIMA ao tamanho da janela nesse período". |
| 5 | A | §4.1 | A latência zero do CEPEA e da PTAX não está explícita. O aceite do REV-01, no e-mail de autorização de 27/11, condicionou a execução a explicitar no artigo a disponibilidade aproximada. O texto lista as latências do Brent, do POWER, do SMAP e do NDVI, mas não diz que o preço e a PTAX entram no próprio mês, sem verificar o horário de divulgação em cada origem. | Acrescentar meia frase na lista de latências (é o ajuste que havia sido retirado do commit de 28/11, agora justificado pelo e-mail de autorização, e não pelo relatório). |
| 6 | B | §4.3 | O **período de choque** (2020–2022) não tem limites exatos nem a indicação de quando foi definido. O código (`experiments/shock_period_analysis.py`) define o choque como jan/2020–dez/2022, o que bate com as 36 previsões. | Explicitar "meses-alvo de janeiro de 2020 a dezembro de 2022". Se o período foi fixado no TGSI I, dizer isso também. |
| 7 | B | §4.2 | Os **hiperparâmetros fixos** (400 árvores, profundidade 8; XGBoost 300/3/0,03) não têm origem declarada. "Sem busca sobre os dados de teste" diz o que não foi feito, mas não de onde vieram os valores. | Dizer de onde vêm (por exemplo, valores herdados do TGSI I, escolhidos sem busca sistemática) e que foram congelados antes da execução definitiva. |
| 8 | B (descartado) | §4.3 | Na amostra de 215 previsões, o **treino mínimo de 24 meses** com 48 a 54 variáveis desfavorece as árvores nas primeiras origens (2008–2010). Isso pesa no MAE pré-choque e no Diebold-Mariano da amostra longa. A §4.3 menciona o treino mínimo, mas não discute o efeito. | Uma frase na §4.5: o resultado da amostra longa pode refletir em parte o treino curto das primeiras origens. **Descartado em 30/11:** o recorte das previsões já salvas não confirma a hipótese (razão de MAE RF/ARIMA de 1,39 em mai/2008–dez/2010, contra 1,51 em 2011–2019 e 1,42 no pós-choque). |
| 9 | B | §4.3, fim do 1º parágrafo | A frase "coerente com o comportamento próximo de um passeio aleatório típico de preços de commodities negociadas em mercado" não tem citação nem teste. | Citar uma fonte (por exemplo, Hyndman e Athanasopoulos sobre o passeio aleatório em séries financeiras, ou literatura de eficiência de mercado) ou suavizar para "coerente com a forte persistência da série". |
| 10 | B | §4.4 | Na validação da seleção (abr/2019–mar/2021) o MAE de referência é de cerca de 31 R$/saca por causa do choque. O texto já reconhece que a seleção depende da janela. O avaliador pode perguntar por que essa janela foi escolhida. | Declarar o motivo (últimos 24 meses antes da janela de 60 origens, fixados antes de ver os resultados), se foi esse o caso. |

## 3. Clareza e acabamento

| # | Pri. | Onde | Problema | Proposta |
|---|---|---|---|---|
| 11 | C | §4.1, 1º parágrafo | A solução é apresentada como "avaliada ... sobre um holdout de 12 meses", mas a amostra de 215 previsões também sustenta as conclusões. | Mencionar os dois protocolos já na abertura (fica resolvido no item 1). |
| 12 | C | §4.1 | A agregação mensal do NDVI (composições de 16 dias) não está descrita: média das composições disponíveis no mês, depois do deslocamento pela latência. | Meia frase. |
| 13 | C | §4.2 | Ficou um parágrafo muito longo, que mistura engenharia de variáveis, a correção das anomalias, a remoção da conversão de moeda e o pareamento. | Dividir em dois parágrafos: variáveis e correções de vazamento. |
| 14 | C | Abstract/Resumo | "Após a correção do vazamento temporal" soa absoluto (comentário 1); "A ablação mostrou" perdeu "das variáveis selecionadas" (comentário 15, obrigatório). | Já registrado nas pendências. Ajustar junto. |

