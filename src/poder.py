"""Poder da hipotese primaria (S_prob -> r, defasagem 1), pedido na revisao da banca simulada.

O autoteste mede so falso positivo (tamanho). Aqui se mede o contrario: com que frequencia o teste detecta um
efeito que EXISTE. Para cada ativo com serie diaria:
  - o retorno real e deslocado circularmente (quebra qualquer relacao real com o sentimento, mas mantem a
    distribuicao, as caudas e a autocorrelacao do retorno);
  - injeta-se um efeito conhecido: r*_t = r_desloc_t + b * z(S_{t-1}) * dp(r), com b = rho / sqrt(1 - rho^2),
    de modo que corr(r*_t, S_{t-1}) ~ rho;
  - aplica-se o mesmo teste da primaria (Granger F, defasagem 1, alfa 5%) e conta-se a fracao de rejeicoes.
O efeito minimo detectavel (EMD) e o menor rho com poder >= 80% (interpolacao linear na grade).
Tambem se reporta a correlacao observada corr(r_t, S_{t-1}) com IC de 95% (Fisher), que delimita o efeito real.

O efeito e injetado no indice MEDIDO. Um efeito sobre o sentimento "verdadeiro" teria de ser maior, porque o
erro do classificador atenua a correlacao.

Saida: data/results/poder_primaria.csv, poder_resumo.csv

    python src/poder.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from config import PROCESSED_DIR, RESULTS_DIR, SEED
from estatistica import granger_F

rng = np.random.default_rng(SEED)
RHOS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
REPS, ALFA, PODER_ALVO = 1000, 0.05, 0.80


def painel(ativo):  # mesmo tratamento de analise_series.carregar
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data")
    p = p.dropna(subset=["r"])
    return p["r"].values, p["S_prob"].interpolate(limit_direction="both").values


linhas, resumo = [], []
for ativo in ("PETR4", "BTC", "ETH"):
    r, s = painel(ativo)
    n = len(r)
    z = (s - s.mean()) / s.std()
    for rho in RHOS:
        b = rho / np.sqrt(1 - rho ** 2)
        rej, corr = 0, []
        for _ in range(REPS):
            rs = np.roll(r, rng.integers(30, n - 30))
            rs[1:] += b * z[:-1] * r.std()
            p = stats.f.sf(granger_F(rs, s, 1), 1, n - 4)
            rej += p < ALFA
            corr.append(np.corrcoef(rs[1:], s[:-1])[0, 1])
        linhas.append({"ativo": ativo, "rho_alvo": rho, "rho_medio_realizado": np.mean(corr), "poder": rej / REPS})
    d = pd.DataFrame([l for l in linhas if l["ativo"] == ativo])
    emd = np.interp(PODER_ALVO, d["poder"], d["rho_alvo"])  # poder cresce com rho
    obs = np.corrcoef(r[1:], s[:-1])[0, 1]
    zf, se = np.arctanh(obs), 1 / np.sqrt(n - 1 - 3)
    resumo.append({"ativo": ativo, "n": n, "EMD_rho_poder80": emd, "EMD_R2_%": 100 * emd ** 2,
                   "EMD_retorno_%_por_dp_S": 100 * emd / np.sqrt(1 - emd ** 2) * r.std(),
                   "tamanho_rho0": d.loc[d["rho_alvo"] == 0, "poder"].iloc[0],
                   "corr_obs_r_S_lag1": obs, "IC95_inf": np.tanh(zf - 1.96 * se), "IC95_sup": np.tanh(zf + 1.96 * se)})

d, res = pd.DataFrame(linhas), pd.DataFrame(resumo)
assert (res["tamanho_rho0"] < 0.08).all(), "sem efeito, a taxa de rejeicao deve ficar perto de 5%"
d.to_csv(RESULTS_DIR / "poder_primaria.csv", index=False)
res.to_csv(RESULTS_DIR / "poder_resumo.csv", index=False)
pd.set_option("display.width", 200)
print(d.pivot(index="rho_alvo", columns="ativo", values="poder").round(3).to_string())
print("\n", res.round(4).to_string(index=False))
