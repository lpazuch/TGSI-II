"""Confere os numeros das Tabelas 2, 3 e 4 e do texto da Secao 4.4 do artigo
com os resultados da rodada de confirmacao (arredondados como no artigo)."""
import sys, pandas as pd
R = sys.argv[1]
fmt = lambda v, d: f"{v:.{d}f}".replace(".", ",").replace("-", "−")
rows = []
def chk(item, artigo, valor, d):
    rows.append((item, artigo, fmt(valor, d), artigo == fmt(valor, d)))
ab = pd.read_csv(f"{R}/ablation/ablation_metrics.csv")
h = ab[ab.window == "holdout_12m"]
nome = {"arima_1_1_0": "ARIMA(1,1,0)", "persistencia": "Persistência", "random_forest": "Random Forest", "xgboost": "XGBoost"}
T2 = {"arima_1_1_0": ("2,790", "3,984", "2,085", "0,268"), "persistencia": ("2,975", "3,984", "2,228", "0,268"),
      "random_forest": ("2,667", "4,093", "2,014", "0,227"), "xgboost": ("2,763", "4,036", "2,091", "0,248")}
for m, vals in T2.items():
    r = h[(h.model == m) & (h.config.isin(["referencia", "todas_54"]))].iloc[0]
    for k, a in zip(["mae", "rmse", "mape", "r2"], vals):
        chk(f"Tabela 2 – {nome[m]} – {k.upper()}", a, r[k], 3)
sp = pd.read_csv(f"{R}/shock_period/shock_period_metrics.csv")
TX = {("arima_1_1_0", "pre_shock"): "2,448", ("arima_1_1_0", "shock"): "6,236", ("arima_1_1_0", "pos_shock"): "4,012",
      ("naive_last_value", "pre_shock"): "2,545", ("naive_last_value", "shock"): "6,271", ("naive_last_value", "pos_shock"): "4,592",
      ("random_forest", "pre_shock"): "3,644", ("random_forest", "shock"): "15,128", ("random_forest", "pos_shock"): "5,695",
      ("xgboost", "pre_shock"): "3,408", ("xgboost", "shock"): "18,220", ("xgboost", "pos_shock"): "6,121"}
for (m, p), a in TX.items():
    chk(f"Seção 4.4 – MAE {m} {p}", a, sp[(sp.model == m) & (sp.period == p)].mae.iloc[0], 3)
dm = pd.read_csv(f"{R}/diebold_mariano/dm_results.csv")
dm = dm[dm.loss == "absoluta"]
T3 = [("arima_1_1_0", "persistencia", "−0,54", "0,603", "−1,67", "0,097"),
      ("arima_1_1_0", "random_forest", "0,13", "0,900", "−5,97", "<0,001"),
      ("arima_1_1_0", "xgboost", "0,04", "0,971", "−6,05", "<0,001"),
      ("persistencia", "random_forest", "0,42", "0,683", "−6,04", "<0,001"),
      ("persistencia", "xgboost", "0,43", "0,677", "−5,87", "<0,001"),
      ("random_forest", "xgboost", "−0,25", "0,805", "−1,62", "0,106")]
for a_, b_, d12, p12, d215, p215 in T3:
    for amostra, d, p in (("holdout_12m", d12, p12), ("walkforward_216", d215, p215)):
        r = dm[(dm["sample"] == amostra) & (dm.model_a == a_) & (dm.model_b == b_)].iloc[0]
        chk(f"Tabela 3 – {a_} × {b_} – DM* {amostra}", d, r.dm_hln, 2)
        if p == "<0,001":
            rows.append((f"Tabela 3 – {a_} × {b_} – p {amostra}", p, f"{r.p_value:.2e}", r.p_value < 0.001))
        else:
            chk(f"Tabela 3 – {a_} × {b_} – p {amostra}", p, r.p_value, 3)
T4 = {("random_forest", "todas_54"): ("2,667", "8,004"), ("random_forest", "relevantes"): ("3,287", "7,659"),
      ("random_forest", "sem_preco_brl"): ("11,113", "19,114"), ("random_forest", "sem_cambio"): ("3,798", "6,308"),
      ("xgboost", "todas_54"): ("2,763", "10,649"), ("xgboost", "relevantes"): ("3,782", "9,774"),
      ("xgboost", "sem_preco_brl"): ("15,862", "24,012"), ("xgboost", "sem_cambio"): ("3,199", "6,347"),
      ("arima_1_1_0", "referencia"): ("2,790", "4,478"), ("persistencia", "referencia"): ("2,975", "4,842")}
jan = sorted(ab.window.unique())
for (m, c), (v12, v60) in T4.items():
    for w, a in (("holdout_12m", v12), ([x for x in jan if x != "holdout_12m"][0], v60)):
        chk(f"Tabela 4 – {m} {c} – {w}", a, ab[(ab.window == w) & (ab.model == m) & (ab.config == c)].mae.iloc[0], 3)
im = pd.read_csv(f"{R}/ablation/importance.csv")
for m, fam, a, d in (("random_forest", "preco_brl", "0,53", 2), ("xgboost", "preco_brl", "0,93", 2),
                     ("random_forest", "cambio", "0,068", 3), ("xgboost", "cambio", "0,089", 3)):
    q = im[(im.model == m) & (im.family.str.contains(fam.split("_")[0]))]
    q = q[q.family.str.contains("brl")] if fam == "preco_brl" else q
    chk(f"Seção 4.5 – importância {m} {fam}", a, q.delta_mae_mean.iloc[0], d)
df = pd.DataFrame(rows, columns=["item", "artigo", "confirmacao_02_12", "confere"])
df.to_csv(sys.argv[2], index=False)
print(len(df), "valores;", int(df.confere.sum()), "conferem")
print(df[~df.confere].to_string())
