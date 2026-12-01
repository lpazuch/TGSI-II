import csv, json, sys
d = json.load(open(sys.argv[1]))
EXC = {
 # E1: nao preve preco de produto agricola
 **{i: ("E1", "não prevê preço de produto agrícola") for i in """W2064675550 W2588222330 W2555658613 W4403762675 W4407274833
 W4402936357 W7135086685 W7164176348 W7220845046 W2102148524 W3105640742 W2040395995 W2604645045 W2068253265
 W3000098473 W4229921563 W3047562107 W2805388006 W2532939453 W4404756614 W4224308360 W4406412004 W4385437029
 W4392564598 W7128692732 W4285733716 W4322743891 W4403041627 W4229000611 W4309345821 W4411336598""".split()},
 "W4383502170": ("E1", "aplicativo de mercado; não é estudo de previsão"),
 "W7204087533": ("E6", "sistema de apoio à decisão; previsão de preço é um componente, sem comparação relatada"),
 "W7162420154": ("E6", "sistema de comércio eletrônico; comparação entre modelos não relatada no resumo"),
 "W3184908879": ("E3", "dissertação dos mesmos autores da semente GASTLI2021"),
 "W7110785502": ("E3", "material editorial (paratext)"),
 "W7171520673": ("E4", "texto em indonésio"),
 "W7163699456": ("I2", "avalia só LSTM, sem modelo alternativo"),
 "W2045301678": ("I2", "avalia só a rede BP melhorada, sem comparação relatada"),
 "W7169603054": ("I2", "compara apenas configurações de uma rede NAR"),
 "W4411831165": ("E5", "sem resumo disponível; comparação entre modelos não verificável"),
 "W4318620369": ("E5", "sem resumo disponível"),
 "W4287515020": ("E5", "sem resumo disponível"),
 "W4412921892": ("E5", "sem resumo disponível"),
 "W7154888350": ("E5", "sem resumo disponível"),
}
# dimensoes do Quadro 1 para a etapa de selecao: X exogenas, V validacao temporal explicita/walk-forward,
# C periodo de choque, S teste de significancia ou baseline ingenuo, G soja ou graos
DIM = {
 "W7214397954": "VSG", "W7235584828": "XVSG", "W7213545023": "VS", "W4415071086": "C",
 "W4409642575": "CG", "W4417195354": "S", "W4417165000": "X", "W3111115317": "X",
 "W3090011912": "X", "W7202277896": "G", "W7160905375": "G", "W7164011170": "S",
}
rows = []
for r in d:
    code, why = EXC.get(r["id"], ("", ""))
    dims = DIM.get(r["id"], "") if not code else ""
    sel = "selecionado" if not code and len(dims) >= 2 else ("incluído" if not code else "excluído")
    rows.append({"semente": r["seed"], "direcao": "para trás" if r["direction"] == "backward" else "para frente",
                 "openalex": r["id"], "doi": (r["doi"] or "").replace("https://doi.org/", ""),
                 "ano": r["year"], "tipo": r["type"], "veiculo": r["venue"] or "", "titulo": r["title"] or "",
                 "decisao": sel, "criterio": code, "motivo": why, "dimensoes": dims})
w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
from collections import Counter
print(Counter(r["decisao"] for r in rows)); print(Counter(r["criterio"] for r in rows if r["criterio"]))
for r in rows:
    if r["decisao"] == "selecionado": print(r["ano"], r["dimensoes"], r["titulo"][:80])
