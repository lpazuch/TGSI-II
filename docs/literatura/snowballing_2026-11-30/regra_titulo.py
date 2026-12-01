"""Fase 1 da triagem da rodada 2: regra explicita aplicada ao titulo.
Passa o trabalho cujo titulo menciona (a) preco, (b) produto agricola ou
commodity agricola e (c) previsao. Os demais sao excluidos como E1 por titulo."""
import re

PRICE = re.compile(r"\bpric(e|es|ing)\b", re.I)
AGRI = re.compile(r"\b(agri\w*|crops?|commodit\w*|food\w*|soy\w*|corn|maize|wheat|rice|grains?|cereals?|"
                  r"vegetables?|fruits?|cotton|coffee|cocoa|sugar|palm|oilseeds?|livestock|hogs?|pork|cattle|beef|"
                  r"tomato\w*|onions?|potato\w*|garlic|chil(i|li|ies)|peppers?|apples?|bananas?|farm\w*|horticult\w*|"
                  r"arecanuts?|brinjal|peanut|jute|egg|sesame|hibiscus|turmeric|pulses?|staple|produce)\b", re.I)
FORECAST = re.compile(r"forecast|predict|projection", re.I)


def passa(titulo: str) -> bool:
    t = titulo or ""
    return bool(PRICE.search(t) and AGRI.search(t) and FORECAST.search(t))
