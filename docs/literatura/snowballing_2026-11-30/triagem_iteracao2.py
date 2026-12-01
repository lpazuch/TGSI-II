"""Triagem da rodada 2 do snowballing (30/11/2026).

Uso: python triagem_iteracao2.py it1b_uniq.json triagem_iteracao2.csv

Entrada: trabalhos novos (sem duplicatas com a rodada 1) coletados por
coleta_openalex.py a partir das seis sementes adicionais.
Fase 1: regra de titulo (regra_titulo.py); quem nao passa e excluido como E1.
Fase 2: leitura do resumo, com as decisoes codificadas abaixo. Resumos que
faltavam no OpenAlex foram buscados no Crossref e no Semantic Scholar.
"""
import csv, json, sys
from collections import Counter

from regra_titulo import passa

EXC = {
 # E3: revisao, livro, capitulo de livro, bibliometria
 **{i: ("E3", "revisão de literatura ou bibliometria") for i in
    "W3013187307 W4386134484 W4405747815 W4411256549 W4414653502 W7149464019 W7169728867".split()},
 **{i: ("E3", "capítulo de livro") for i in "W3154657007 W7167831315 W7168079218".split()},
 # I3: nao publicado em periodico ou anais
 **{i: ("I3", "preprint (SSRN ou arXiv)") for i in
    "W4413188167 W7131296503 W7152628533 W7163522280 W7165636907".split()},
 # E5: sem resumo no OpenAlex, no Crossref e no Semantic Scholar
 **{i: ("E5", "sem resumo disponível") for i in
    """W2040388435 W2069291493 W2774610454 W4398776270 W4403779179 W4411121175 W4413862179
    W4415014436 W4416612765 W7222485805""".split()},
 "W4407819673": ("E1", "índice geral de commodities da China, não produto agrícola"),
 "W7160645685": ("E1", "commodities em geral (energia, finanças), sem produto agrícola especificado"),
 "W2082365972": ("I2", "avalia só a rede BP, sem modelo alternativo"),
 "W7220703536": ("I2", "compara apenas especificações SARIMA"),
 "W7222537633": ("I2", "avalia só o ARIMA"),
 "W4417442766": ("I2", "avalia só o SARIMA"),
 "W4413527283": ("I2", "compara apenas núcleos da regressão por processo gaussiano"),
 "W4412803418": ("E6", "sistema de inteligência de mercado; comparação não relatada"),
 "W7133340688": ("E6", "sistema com painel web; comparação não relatada"),
}
# Dimensoes do Quadro 1 marcadas so quando explicitas no resumo:
# X exogenas, V validacao temporal explicita (walk-forward/rolling, controle de vazamento),
# C periodo de choque, S baseline ingenuo ou teste de significancia, G soja ou graos
DIM = {
 "W7213284862": "XVSG", "W7166578777": "XVS", "W7216561642": "XVG", "W7163914395": "XSG",
 "W7225738114": "XSG", "W4414567971": "XSG", "W7207530883": "VG", "W4417319000": "XG",
 "W7116877559": "XG", "W7125970377": "XG", "W7129103239": "XG", "W7162393686": "XG",
 "W7162665384": "XG", "W4405730187": "XG", "W2889862419": "XG",
 "W4285741959": "S", "W7202282483": "S", "W4394844411": "C",
 "W2808873517": "G", "W3128601027": "G", "W4407837676": "G", "W4414445628": "G", "W7130308014": "G",
 "W2745434016": "X", "W7117458463": "X", "W7123335378": "X", "W7151556146": "X", "W7160400489": "X",
 "W7225991511": "X", "W4403528214": "X", "W4410316597": "X",
}

d = json.load(open(sys.argv[1]))
rows = []
for r in d:
    if not passa(r["title"]):
        code, why = "E1", "título não trata de previsão de preço agrícola (fase 1)"
    else:
        code, why = EXC.get(r["id"], ("", ""))
    dims = DIM.get(r["id"], "") if not code else ""
    sel = "selecionado" if not code and len(dims) >= 2 else ("incluído" if not code else "excluído")
    rows.append({"semente": r["seed"], "direcao": "para trás" if r["direction"] == "backward" else "para frente",
                 "openalex": r["id"], "doi": (r["doi"] or "").replace("https://doi.org/", ""),
                 "ano": r["year"], "tipo": r["type"], "veiculo": r["venue"] or "", "titulo": r["title"] or "",
                 "fase": 1 if not passa(r["title"]) else 2,
                 "decisao": sel, "criterio": code, "motivo": why, "dimensoes": dims})
w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
print(Counter(r["fase"] for r in rows))
print(Counter(r["decisao"] for r in rows))
print(Counter(r["criterio"] for r in rows if r["criterio"] and r["fase"] == 2))
for r in rows:
    if r["decisao"] == "selecionado":
        print(r["ano"], r["dimensoes"], r["semente"], r["direcao"], r["doi"], r["titulo"][:70])
