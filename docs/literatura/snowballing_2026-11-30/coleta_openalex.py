"""Snowballing (Wohlin, 2014): busca para tras (referencias) e para frente
(citacoes) no OpenAlex a partir de um conjunto de sementes.

Uso: python coleta_openalex.py saida.json ID1=Wxxx ID2=Wyyy ...
Grava, para cada trabalho encontrado, a semente, a direcao e os metadados
(o resumo e usado so na triagem e nao e versionado)."""
import json, sys, time, urllib.request

SEL = "id,doi,display_name,publication_year,type,primary_location,cited_by_count,abstract_inverted_index,language"


def get(url):
    err = None
    for k in range(6):
        time.sleep(1)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(5 * (k + 1))
    raise err


def abstract(inv):
    if not inv:
        return ""
    return " ".join(w for _, w in sorted((p, w) for w, ps in inv.items() for p in ps))


def row(w, seed, direction):
    loc = (w.get("primary_location") or {}).get("source") or {}
    return {"seed": seed, "direction": direction, "id": w["id"].split("/")[-1], "doi": w.get("doi"),
            "title": w.get("display_name"), "year": w.get("publication_year"), "type": w.get("type"),
            "venue": loc.get("display_name"), "cited_by": w.get("cited_by_count"),
            "lang": w.get("language"), "abstract": abstract(w.get("abstract_inverted_index"))}


def main():
    out = []
    seeds = dict(a.split("=") for a in sys.argv[2:])
    for seed, wid in seeds.items():
        s = get(f"https://api.openalex.org/works/{wid}?select=referenced_works")
        refs = [r.split("/")[-1] for r in s.get("referenced_works", [])]
        for i in range(0, len(refs), 50):
            ids = "|".join(refs[i:i + 50])
            d = get(f"https://api.openalex.org/works?filter=openalex:{ids}&per-page=50&select={SEL}")
            out += [row(w, seed, "backward") for w in d["results"]]
        page = 1
        while True:  # paginacao por page= (cursor exige chave de API)
            d = get(f"https://api.openalex.org/works?filter=cites:{wid}&per-page=100"
                    f"&page={page}&select={SEL}")
            out += [row(w, seed, "forward") for w in d["results"]]
            if len(d["results"]) < 100:
                break
            page += 1
    json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    print(Counter((r["seed"], r["direction"]) for r in out))
    print(len({r["id"] for r in out}), "unicos")


if __name__ == "__main__":
    main()
