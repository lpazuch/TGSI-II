"""Recontagem posterior (28/11/2026) das variaveis efetivas por origem da
avaliacao longa (215 previsoes, treino minimo de 24 pares).

Nao executa modelos: le a base de modelagem e conta, para cada origem, quantas
das 54 colunas tem ao menos um valor nao ausente nas linhas de treino (as
anteriores a origem). E' o mesmo criterio do SimpleImputer(median) do
scikit-learn 1.8, que descarta colunas sem nenhum valor no ajuste.

Uso: python recontagem_variaveis_efetivas.py <features_monthly_modeling.csv> <saida.csv>
"""
import csv
import sys
from collections import Counter

B = ["usd_brl", "brent_usd_bbl", "precipitation_mm", "temperature_mean_c",
     "relative_humidity_pct", "wind_speed_ms", "ndvi", "soil_moisture_m3m3"]
FEATURES = (
    B + ["month", "quarter", "soy_planting_window", "soy_harvest_window",
         "temperature_max_c", "temperature_min_c", "soy_price_brl_bag", "soy_price_usd_bag"]
    + [f"{b}_{s}" for b in B for s in ("lag_1", "lag_2", "lag_3", "rolling_mean_3")]
    + [f"{b}_month_anomaly" for b in ("usd_brl", "brent_usd_bbl", "precipitation_mm",
                                       "temperature_mean_c", "ndvi", "soil_moisture_m3m3")]
)
MIN_TRAIN = 24


def present(value: str) -> bool:
    return value.strip().lower() not in ("", "nan", "none")


def main(src: str, dst: str) -> None:
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    assert len(FEATURES) == 54
    out, dist = [], Counter()
    for i in range(MIN_TRAIN, len(rows)):
        kept = [f for f in FEATURES if any(present(rows[j][f]) for j in range(i))]
        dropped = [f for f in FEATURES if f not in kept]
        dist[len(kept)] += 1
        out.append({"target_month": rows[i]["target_month"], "n_train": i,
                    "n_features_efetivas": len(kept), "descartadas": ";".join(dropped)})
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("origens:", len(out), "distribuicao:", sorted(dist.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
