"""O valor negativo da CCF pre-branqueada em +1 nas criptomoedas e real ou criado pelo filtro? (banca simulada)

(a) Simulacao: sentimento sintetico com efeito SO em -1 (o retorno de ontem move o sentimento de hoje), mais
    ruido com a mesma estrutura autorregressiva do sentimento real. Aplica-se o mesmo pre-branqueamento
    (AR por AIC, ordem ate 10, mesmo filtro nas duas series) e mede-se a CCF em +1. Se ela sair negativa
    e fora da banda, o valor em +1 dos dados reais pode ser so vazamento do filtro.
(b) Dados reais com filtro de ordem baixa (AR(1)) no lugar do AR por AIC.

Saida: data/results/vazamento_ccf.csv

    python src/vazamento_ccf.py
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from statsmodels.tsa.ar_model import AutoReg

from config import PROCESSED_DIR, RESULTS_DIR, SEED
from estatistica import ccf, prebranquear

rng = np.random.default_rng(SEED)
REPS = 500


def filtro_proprio(x):
    """AR por AIC (ordem ate 10) ajustado na propria serie: pre-branqueamento duplo de Haugh (1976)."""
    a, _, _ = prebranquear(x, x)
    return a


def ar1(x, y):
    """Filtro AR(1) de x aplicado as duas series."""
    phi = AutoReg(x, lags=1, trend="c").fit().params[1]
    return x[1:] - phi * x[:-1], y[1:] - phi * y[:-1]


linhas = []
for ativo in ("PETR4", "BTC", "ETH"):
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data").dropna(subset=["r"])
    s, r = p["S_prob"].interpolate(limit_direction="both").values, p["r"].values
    n = len(s)
    a, b, ordem = prebranquear(s, r)
    real = ccf(a, b, 1)
    a1, b1 = ar1(s, r)
    baixa = ccf(a1, b1, 1)
    # ruido com a estrutura AR do sentimento real (AR(10) ajustado) e efeito so em -1, calibrado para a CCF
    # bruta em -1 ficar perto da real
    fit = AutoReg(s, lags=10, trend="c").fit()
    phi, sd = fit.params[1:], fit.resid.std()
    bruta_real = ccf(s, r, 1)[-1]
    c = bruta_real * np.std(s) / np.std(r)
    # Haugh: cada serie com o seu filtro (alinhadas pelo fim, pois as ordens podem diferir)
    hs, hr = filtro_proprio(s), filtro_proprio(r)
    m = min(len(hs), len(hr))
    haugh = ccf(hs[-m:], hr[-m:], 1)
    c0 = ccf(s, r, 1)[0] * np.std(s) / np.std(r)  # efeito no mesmo dia, calibrado pela CCF bruta em 0
    sim = {"so_menos1": ([], 0), "menos1_e_0": ([], 0)}
    for _ in range(REPS):
        u = lfilter([1], np.r_[1, -phi], rng.normal(0, sd, n + 200))[200:]
        rr = np.roll(r, rng.integers(30, n - 30))  # retorno real deslocado: sem relacao com o ruido
        for nome in sim:
            ss = u.copy()
            ss[1:] += c * rr[:-1]
            if nome == "menos1_e_0":
                ss += c0 * rr
            x, y, _ = prebranquear(ss, rr)
            k = ccf(x, y, 1)
            vals, fora = sim[nome]
            vals.append(k[1])
            sim[nome] = (vals, fora + (k[1] < -1.96 / np.sqrt(len(x))))
    linhas.append({"ativo": ativo, "ordem_AIC": ordem, "ccf_mais1_real": real[1], "ccf_menos1_real": real[-1],
                   "ccf_menos1_bruta": bruta_real, "ccf_mais1_bruta": ccf(s, r, 1)[1],
                   "ccf_mais1_filtro_AR1": baixa[1], "ccf_menos1_filtro_AR1": baixa[-1],
                   "ccf_0_bruta": ccf(s, r, 1)[0], "ccf_mais1_Haugh": haugh[1], "ccf_menos1_Haugh": haugh[-1],
                   "banda": 1.96 / np.sqrt(len(a)),
                   **{f"sim_{k}_ccf_mais1_media": np.mean(v) for k, (v, f) in sim.items()},
                   **{f"sim_{k}_frac_mais1_neg_fora": f / REPS for k, (v, f) in sim.items()}})

res = pd.DataFrame(linhas)
res.to_csv(RESULTS_DIR / "vazamento_ccf.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(4).to_string(index=False))
