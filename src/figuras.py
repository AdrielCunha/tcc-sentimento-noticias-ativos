"""Figuras do artigo (PDF vetorial, legiveis em impressao preto e branco).

  ccf_sprob_r.pdf       CCF S_prob x r, bruta e pre-branqueada, PETR4 | BTC | ETH
  placebo_primaria.pdf  distribuicao nula do placebo circular (hipotese primaria) com o F observado

    python src/figuras.py      (depois de analise_series.py)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from config import GRAFICOS_DIR, RESULTS_DIR

ATIVOS = ["PETR4", "BTC", "ETH"]
TINTA, CINZA, GRADE = "#0b0b0b", "#8a8984", "#d9d8d4"
virgula = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 9,
                     "axes.edgecolor": CINZA, "axes.linewidth": 0.6, "xtick.color": CINZA, "ytick.color": CINZA,
                     "xtick.labelcolor": TINTA, "ytick.labelcolor": TINTA, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)

# --- CCF ---
c = pd.read_csv(RESULTS_DIR / "ccf.csv")
c = c[(c["x"] == "S_prob") & (c["y"] == "r")]
fig, eixos = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True, constrained_layout=True)
for ax, ativo in zip(eixos, ATIVOS):
    d = c[c["ativo"] == ativo].sort_values("lag")
    banda = d["banda"].iloc[0]
    ax.axhspan(-banda, banda, color=GRADE, alpha=0.6, lw=0)
    ax.axhline(0, color=CINZA, lw=0.6)
    ax.plot(d["lag"], d["ccf_bruta"], ls="none", marker="^", ms=4, mfc="white", mec=CINZA, mew=0.8,
            label="bruta")
    ax.vlines(d["lag"], 0, d["ccf"], color=TINTA, lw=1.2)
    ax.plot(d["lag"], d["ccf"], ls="none", marker="o", ms=3, color=TINTA, label="pré-branqueada")
    ax.set_title(ativo)
    ax.set_xlabel("defasagem $k$ (dias)")
    ax.set_xticks(range(-10, 11, 5))
    ax.yaxis.set_major_formatter(virgula)
    ax.xaxis.set_major_formatter(virgula)
eixos[0].set_ylabel("correlação")
eixos[0].legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
fig.savefig(GRAFICOS_DIR / "ccf_sprob_r.pdf")
plt.close(fig)

# --- placebo da hipotese primaria ---
n = pd.read_csv(RESULTS_DIR / "placebo_nulos_primaria.csv")
g = pd.read_csv(RESULTS_DIR / "granger.csv")
p_plac = g[g["primaria"]].set_index("ativo")["p_placebo_circular"]
fig, eixos = plt.subplots(1, 3, figsize=(7.0, 2.0), constrained_layout=True)
for ax, ativo in zip(eixos, ATIVOS):
    d = n[n["ativo"] == ativo]
    obs, p95 = d["F_observado"].iloc[0], np.percentile(d["F_nulo"], 95)
    ax.hist(d["F_nulo"], bins=np.linspace(0, max(d["F_nulo"].max(), obs) * 1.02, 40), color=GRADE,
            edgecolor="white", lw=0.4)
    ax.axvline(p95, color=CINZA, ls="--", lw=0.9)
    ax.axvline(obs, color=TINTA, lw=1.4)
    ax.set_title(ativo)
    ax.set_xlabel("estatística $F$ (Granger, defasagem 1)")
    ax.text(0.97, 0.93, f"$F$ observado = {obs:.2f}\n$p$ placebo = {p_plac[ativo]:.2f}".replace(".", ","),
            transform=ax.transAxes, ha="right", va="top", color=TINTA)
    ax.text(p95, ax.get_ylim()[1] * 0.55, " 95%", color=CINZA, ha="left", fontsize=7)
    ax.xaxis.set_major_formatter(virgula)
    ax.yaxis.set_major_formatter(virgula)
eixos[0].set_ylabel("réplicas")
fig.savefig(GRAFICOS_DIR / "placebo_primaria.pdf")
plt.close(fig)

# --- sentimento em torno dos maiores movimentos de preco (maiores_movimentos.py) ---
pf = pd.read_csv(RESULTS_DIR / "maiores_movimentos_perfil.csv")
fig, eixos = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True, constrained_layout=True)
for ax, ativo in zip(eixos, ATIVOS):
    ax.axhline(0, color=CINZA, lw=0.6)
    ax.axvline(0, color=GRADE, lw=4, zorder=0)
    for sentido, estilo in (("alta", dict(marker="^", mfc="white", mec=CINZA, color=CINZA, label="20 maiores altas")),
                            ("queda", dict(marker="o", color=TINTA, label="20 maiores quedas"))):
        d = pf[(pf["ativo"] == ativo) & (pf["sentido"] == sentido)]
        ax.errorbar(d["k"], d["z_medio"], yerr=d["ic95"], ms=4, lw=1, capsize=1.5, **estilo)
    ax.set_title(ativo)
    ax.set_xlabel("dias em relação ao movimento")
    ax.xaxis.set_major_formatter(virgula)
    ax.yaxis.set_major_formatter(virgula)
eixos[0].set_ylabel("$S^{prob}$ padronizado")
eixos[0].legend(loc="lower left", handletextpad=0.3, borderaxespad=0.2)
fig.savefig(GRAFICOS_DIR / "maiores_movimentos.pdf")
plt.close(fig)
# --- dois casos reais: preco e S_prob em volta de um evento confirmado (eventos_conhecidos.csv) ---
from config import PROCESSED_DIR

# (ativo, evento em eventos_conhecidos.csv, titulo curto do quadro)
CASOS = [("BTC", "Quebra da FTX", "BTC: quebra da FTX"),
         ("PETR4", "Demissão do presidente da Petrobras", "PETR4: troca do presidente")]
JAN = 10  # pregoes (ou dias, nas criptos) antes e depois do evento
ev = pd.read_csv(RESULTS_DIR / "eventos_conhecidos.csv", parse_dates=["data"])
fig, eixos = plt.subplots(2, 2, figsize=(7.0, 3.4), sharex=True, constrained_layout=True)
for col, (ativo, nome, titulo) in enumerate(CASOS):
    dia = ev.loc[(ev["ativo"] == ativo) & (ev["evento"] == nome), "data"].iloc[0]
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data").dropna(subset=["r"])
    i = p.index.get_loc(dia)
    w = p.iloc[i - JAN:i + JAN + 1]
    k = np.arange(-JAN, JAN + 1)
    preco = 100 * np.exp(w["r"].cumsum() - w["r"].iloc[0])  # 100 no primeiro dia da janela
    topo, base = eixos[0, col], eixos[1, col]
    for ax in (topo, base):
        ax.axvline(0, color=GRADE, lw=6, zorder=0)
    topo.plot(k, preco.values, color=TINTA, marker="o", ms=2.5, lw=1)
    topo.set_title(f"{titulo} ({dia:%d/%m/%Y})")
    base.axhline(p["S_prob"].mean(), color=CINZA, ls="--", lw=0.8, label="média do período")
    base.plot(k, w["S_prob"].values, color=TINTA, marker="s", ms=2.5, lw=1)
    base.set_xlabel("dias em relação ao evento")
    for ax in (topo, base):
        ax.xaxis.set_major_formatter(virgula)
        ax.yaxis.set_major_formatter(virgula)
eixos[0, 0].set_ylabel("preço (início = 100)")
eixos[1, 0].set_ylabel("$S^{prob}$")
eixos[1, 0].legend(loc="lower left", handletextpad=0.3, borderaxespad=0.2)
fig.savefig(GRAFICOS_DIR / "casos.pdf")
plt.close(fig)

print("figuras em", GRAFICOS_DIR)
