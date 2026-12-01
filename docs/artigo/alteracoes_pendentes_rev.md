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

# Revisão da metodologia (30/11/2026)

Atende ao pedido do orientador de 30/11 ("revisa com bastante atenção a seção de metodologia"). Os ajustes foram aplicados com controle de alterações sobre a versão do autor (`dea4c65`). Rejeitá-los devolve exatamente essa versão (conferido com pandoc). A análise completa, com os 14 pontos, está em `revisao_metodologia_2026-11-30.md`. Foram aplicados os itens de prioridade A e B (1 a 10), exceto o 8. Nenhum experimento foi reexecutado.

| Item | Local | Ajuste |
|---|---|---|
| 1 | nova §4.1 | "Método de pesquisa": tipo de pesquisa, duas questões, cinco etapas. As subseções seguintes foram renumeradas (4.2 a 4.6), assim como as remissões internas e a frase de organização da Introdução |
| 2 | §4.1 | critérios de decisão fixados antes da execução definitiva (MAE principal, Diebold-Mariano a 5% com Bonferroni, critério de relevância); ambiente (Python 3.12, statsmodels 0.14.6, scikit-learn 1.8.0, xgboost 3.2.0, semente 42) |
| 4 | §4.4 | a sensibilidade passa a ser declarada descritiva, por incluir o holdout; "robustez na escolha do histórico" → "baixa sensibilidade do ARIMA ao tamanho da janela" |
| 5 | §4.2 | latência zero do CEPEA e da PTAX explicitada (condição do aceite do REV-01, no e-mail de 27/11) |
| 6 | §4.4 | choque = meses-alvo de jan/2020 a dez/2022, recorte do TGSI I (`pipeline_tgsi/scripts/shock_period_analysis.py`) |
| 7 | §4.3 | hiperparâmetros herdados da primeira etapa (400 árvores já no `holdout_12m.py` do TGSI I), mantidos sem nova busca |
| 8 | — | **não aplicado.** A hipótese do treino curto não se sustenta: nas origens de mai/2008 a dez/2010, a razão de MAE RF/ARIMA é 1,39, contra 1,51 em 2011–2019 e 1,42 no pós-choque (`shock_period_walkforward.csv`) |
| 9 | §4.4 | "passeio aleatório" sem fonte → forte persistência da série, com remissão a Hyndman e Athanasopoulos (2021) |
| 10 | §4.5 | a janela de seleção corresponde aos 24 meses-alvo anteriores a abr/2021, primeiro alvo da janela de 60 (conferido em `ablation_metrics.json`: datas de entrada de mar/2019 a fev/2021) |

# Anexo A: relatório de revisão (30/11/2026)

O orientador pediu, em 30/11, que o relatório entre só como anexo, listado no índice. As alterações abaixo foram feitas com controle de alterações e seguem a ABNT NBR 6022 (anexo como elemento pós-textual, depois das referências, identificado como "ANEXO A –" seguido do título e citado no texto).

| Local | Ajuste |
|---|---|
| Introdução | frase remetendo ao Anexo A para o processo de revisão e de reprodução independente |
| Depois das Referências | nova página (quebra de página antes) com o título em maiúsculas, negrito e centralizado, como pede o MDT/UFSM (seção 5.2): "ANEXO A – RELATÓRIO DE REVISÃO METODOLÓGICA E REPRODUÇÃO EXPERIMENTAL INDEPENDENTE"; abaixo, um marcador para inserir a versão final do relatório |

**Pendente:**
- inserir o relatório final, que o orientador ainda vai concluir;
- confirmar onde fica o "índice", já que o modelo SBC do artigo não tem sumário;
- **limite de páginas:** as normas do TGSI admitem 20 páginas de texto e 5 de anexos; o relatório do orientador tem 22 páginas. **Decisão do orientador (e-mail de 01/12/2026):** incluir o relatório na íntegra e deixar a questão para a banca; se a banca achar conveniente, faz-se um resumo depois. Nada a cortar por enquanto.
- **defesa:** marcar antes de 14/12/2026 (o orientador sai de férias a partir dessa data); formato a definir.

# Referências com DOI incorreto (30/11/2026)

Aplicado com controle de alterações (rejeitável).

| Referência | Ajuste |
|---|---|
| NGUYEN et al. (2024) | o DOI leva a outro artigo da *Sustainability* (Deng, Li e Li), e o título citado corresponde a Patil et al. (2023), na *Int. J. of Engineering Trends and Technology*, com outros autores e outro periódico. A referência e a frase da §2 que a citava foram excluídas. "A superioridade, porém, não é incondicional:" → "Essa flexibilidade, porém, não garante vantagem:" |
| HOSSEINI et al. (2021) | DOI `…9554238` → `…9554856` (conferido no Crossref: título, evento e páginas) |
| SIKALUBYA et al. (2019) | DOI `…00155` → `…00100` (conferido no Crossref) |

# Seção 3: snowballing registrado (30/11/2026)

Atende ao comentário 5 da orientação e ao e-mail de 30/11 ("com um pouquinho mais de artigos e um bom texto"). O registro completo está em `docs/literatura/snowballing_2026-11-30/` (protocolo, scripts, decisão sobre cada trabalho). Aplicado com controle de alterações.

| Local | Ajuste |
|---|---|
| §3, 1º parágrafo | o texto que declarava o levantamento exploratório e sem registro foi substituído pelo protocolo executado, começando pela continuidade (01/12, a pedido do autor): o levantamento iniciado no TGSI I forneceu o conjunto inicial e, ao final do TGSI II, a busca foi ampliada e registrada por snowballing. A data de execução (30/11/2026) foi retirada do texto do artigo a pedido do autor e permanece no README do snowballing e nas datas de acesso das referências. O protocolo inclui: nove sementes do TGSI I, uma iteração para trás e para frente no OpenAlex, critérios de inclusão e exclusão, contagens (525 → 152 resumos lidos → 73 incluídos → 19 com ≥2 dimensões) e limites |
| §3, dois parágrafos novos | síntese dos selecionados com ≥3 dimensões e DOI verificável (Orozco Cirilo et al., Wang et al., Benjamim et al., Harrath e Bhutta, Ojeda Beltran et al., Lourdeena et al., Li et al.) e do único que avalia período de crise (Harbaoui) |
| §3.1 | o Quadro 1 passa a ser descrito como comparação com os três trabalhos do conjunto inicial; o parágrafo de análise deixa de afirmar que os aspectos "não são tratados conjuntamente nos demais trabalhos" e indica os dois trabalhos mais próximos do protocolo |
| Referências | 8 novas, em ordem alfabética, com DOI conferido no Crossref |

**Pendente (autor):**
- a síntese foi escrita a partir dos resumos. Ler o texto completo dos 8 trabalhos citados antes da versão final;
- conferir a forma de entrada dos nomes: OROZCO CIRILO e OJEDA BELTRAN (sobrenomes compostos em espanhol; o Crossref registra "Cirilo" e "Beltran") e LOURDEENA, J. S.; GRACELINE JASMINE, S.; FEBIN DAYA, J. L. (nomes indianos; o Crossref registra as iniciais como sobrenome);
- decidir se o Quadro 1 ganha colunas para Orozco Cirilo et al. (2026) e Wang et al. (2026), os mais próximos do protocolo. Isso custa largura de página.

# Revisão dos textos frente ao relatório oficial (01/12/2026)

O autor definiu como oficial o relatório do orientador na versão 0.1, de 27/11/2026 (22 páginas), que entra na íntegra e sem alterações no Anexo A. O artigo foi conferido contra os itens REV-01 a REV-10 e a seção 12 do relatório. Os REV-01, 03, 05, 06 e 07 já estavam atendidos no texto: disponibilidade aproximada, 48 a 54 variáveis efetivas, imputação que não equivale a medição real, AIC e teste não historicamente intocado, ablação restrita às famílias selecionadas, Bonferroni por amostra e não equivalência. Os ajustes abaixo foram aplicados com controle de alterações (data 01/12/2026).

| Local | Ajuste | Motivo |
|---|---|---|
| Abstract/Resumo | "Após a correção do vazamento temporal" → "Após a correção de duas fontes identificadas de vazamento temporal" | comentário 1; o relatório (5.1) não afirma que toda forma de vazamento tenha sido eliminada |
| Abstract/Resumo | "A ablação mostrou" → "A seleção de variáveis e a ablação mostraram" | comentário 15; distinção entre seleção e ablação (relatório, seção 12) |
| Introdução | "trabalho de graduação (TGSI I)" → "Trabalho de Graduação em Sistemas de Informação (TGSI I)" | a sigla TGSI não era desenvolvida (relatório, seção 12) |
| Introdução, §4.3 e §5 | "auditoria" → "revisão metodológica" | o relatório (seção 1) diz que não constitui auditoria externa |
| Introdução | "processo de revisão metodológica e de reprodução experimental independente ... documentado no Anexo A" → relatório na versão de 27/11/2026, que registra o processo até a autorização da execução definitiva | a v0.1 é anterior à execução e declara a reprodução independente como pendente |
| §4.2 e §4.4 | "versão preliminar" → "versão preliminar do TGSI I" | evita confusão com a "versão preliminar" (v0.1) do relatório e com as métricas históricas de outubro que ele traz |
| §4.4 | "sugere a explicação" → "sugere uma explicação" | o relatório (seção 12): a análise de choque descreve desempenho e não demonstra causalidade |
| §4.6 | SHA-256 desenvolvida; hash da base de modelagem (a686e62b…) associado ao commit 2a6d8f9 | REV-08 (números associados ao hash e ao commit); hash confirmado no clone limpo de 30/11 |
| Anexo A | marcador: inserir a versão 0.1, de 27/11/2026, na íntegra e sem alterações (22 páginas) | decisão do autor (01/12) e do orientador (íntegra, banca decide sobre resumo) |

**Pendente:**
- **decisão do autor (01/12):** o relatório não entra no docx. Ao gerar o PDF final, juntar as 22 páginas de `Relatorio_Revisao_Independente_TGSI_II_Leonardo_v0.1.pdf` logo depois da página de título do Anexo A e apagar o marcador entre colchetes antes de exportar;
- o título do artigo (delimitação, citada na seção 12 do relatório) continua em aberto;
- o relatório cita uma "atribuição bibliográfica a conferir". A única encontrada, "Nguyen et al. (2024)", já foi corrigida em 30/11.

# Anexo A no formato das Normas do TGSI (01/12/2026)

O autor decidiu seguir as Normas do TGSI à frente do MDT. Para o artigo final, as Normas pedem o template da SBC (Art. 8º e Art. 12) e limitam o trabalho a 25 páginas, sendo 5 de anexos. Fora isso, não definem formatação própria para anexos; os anexos 1 a 6 das Normas são formulários administrativos.

| Local | Antes (MDT 5.2) | Agora (template SBC) |
|---|---|---|
| Título do Anexo A | maiúsculas, negrito explícito, centralizado | "Anexo A – Relatório de Revisão Metodológica e Reprodução Experimental Independente", no estilo Título 1 e com o mesmo alinhamento de "Referências"; mantida a quebra de página antes |

Ficam fora, por serem exigências do MDT não previstas nas Normas do TGSI: paginação contínua carimbada nas páginas do relatório, título e documento na mesma página, capa e folha de aprovação. Ao gerar o PDF final, basta juntar as 22 páginas do relatório depois da página de título do Anexo A.
