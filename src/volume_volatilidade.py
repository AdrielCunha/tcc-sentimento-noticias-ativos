"""Fase 5.9 — volume de noticias x volatilidade, com as correcoes de agosto (GUIA §18) embutidas.

1) Razao de volume: noticias em dias de movimento brusco (|r| > k desvios) / dias calmos (|r| < 1 desvio).
   O volume e normalizado pela media movel dos 90 dias ANTERIORES — sem isso, a tendencia comum (2022 teve
   mais noticia E mais volatilidade) infla a razao (em agosto: 2,56x bruto -> 1,77x normalizado).
   p-valor por placebo: 1.000 deslocamentos circulares da serie de noticias.
2) Defasagem: CCF entre log(1+noticias) e |r|, bruta e pre-branqueada. O monte simetrico da CCF bruta e
   assinatura de persistencia, nao de precedencia — so a pre-branqueada pode falar de direcao.

Noticias: N_t do painel (manchetes alinhadas pelo corte das 17h) quando existe; senao a contagem diaria do
GDELT por dia-calendario (so vale para a leitura contemporanea).

Saida: data/results/volume_razao.csv, data/results/volume_ccf.csv

    python src/volume_volatilidade.py
"""
import numpy as np
import pandas as pd

from estatistica import ccf, prebranquear
from config import N_PERMUTACOES, PROCESSED_DIR, RESULTS_DIR, SEED, TODOS_ATIVOS

rng = np.random.default_rng(SEED)
LIMIARES = [1.5, 2.0, 2.5, 3.0]


def razao(norm, z, k):
    return norm[np.abs(z) > k].mean() / norm[np.abs(z) < 1].mean()


razoes, ccfs = [], []
for ativo in TODOS_ATIVOS:
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data").dropna(subset=["r"])
    fonte = "N_t" if "N_t" in p and p["N_t"].sum() > 0 else "artigos_gdelt"
    noticias = p[fonte].fillna(0)
    norm = noticias / noticias.rolling(90, min_periods=30).mean().shift(1)
    d = pd.DataFrame({"norm": norm, "bruto": noticias / noticias.mean(), "z": p["r"] / p["r"].std()}).dropna()
    for k in LIMIARES:
        nulos = [razao(np.roll(d["norm"].values, rng.integers(30, len(d) - 30)), d["z"].values, k)
                 for _ in range(N_PERMUTACOES)]
        r_norm = razao(d["norm"].values, d["z"].values, k)
        razoes.append({"ativo": ativo, "fonte": fonte, "limiar_sd": k, "dias": int((d["z"].abs() > k).sum()),
                       "razao_bruta": razao(d["bruto"].values, d["z"].values, k), "razao_normalizada": r_norm,
                       "p_placebo": (1 + np.sum(np.array(nulos) >= r_norm)) / (1 + N_PERMUTACOES)})

    x, y = np.log1p(noticias.values), p["abs_r"].values
    a, b, ordem = prebranquear(x, y)
    bruta, pb = ccf(x, y, 5), ccf(a, b, 5)
    for lag in range(-5, 6):
        ccfs.append({"ativo": ativo, "lag": lag, "ccf_bruta": bruta[lag], "ccf_prebranqueada": pb[lag],
                     "banda": 1.96 / np.sqrt(len(a)), "AR_noticias": ordem})

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame(razoes).to_csv(RESULTS_DIR / "volume_razao.csv", index=False)
pd.DataFrame(ccfs).to_csv(RESULTS_DIR / "volume_ccf.csv", index=False)
pd.set_option("display.width", 200)
print(pd.DataFrame(razoes).round(3).to_string(index=False))
print("\nCCF log(1+noticias) x |r|  (lag > 0: noticia ANTES do movimento)")
c = pd.DataFrame(ccfs)
print(c.pivot(index="lag", columns="ativo", values="ccf_bruta").round(3).add_suffix("_bruta")
      .join(c.pivot(index="lag", columns="ativo", values="ccf_prebranqueada").round(3).add_suffix("_pb")).to_string())
print("banda +-", c.groupby("ativo")["banda"].first().round(3).to_dict())
