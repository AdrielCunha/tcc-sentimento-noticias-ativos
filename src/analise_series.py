"""Fase 5 (OE3 + 5.9) — sentimento x retorno com as salvaguardas contra correlacao espuria (parecer do Carlos).

HIPOTESE PRIMARIA (declarada antes de rodar, GUIA §6): S_prob Granger-causa r na defasagem 1.
Todo o resto e exploratorio e passa por FDR (Benjamini-Hochberg) sobre a grade inteira.

  5.1  ADF + KPSS em cada serie
  5.2  correlacao contemporanea com p-valor HAC (Newey-West)
  5.3  CCF pre-branqueada (Box-Jenkins): AR(p) de x por AIC, mesmo filtro em y, lags -10..+10
  5.4  Granger nas duas direcoes, ordem por BIC (VAR bivariado) + Ljung-Box nos residuos
  5.5  FDR sobre todos os p-valores de Granger
  5.6  placebos: (a) deslocamento circular de x, 1000x — preserva a autocorrelacao, quebra o alinhamento;
                 (c) cruzado entre classes de baixa correlacao (PETR4<->BTC, ITUB4<->ETH; NUNCA BTC<->ETH)
  5.9  HAR-RV: |r|_{t+1} ~ HAR + |S_t| + log(1+N_t) + D_t  vs  HAR puro

Lacunas: dias com N_t < N_min sao NaN no painel; aqui sao interpolados (so para os modelos que exigem serie
continua) e o percentual imputado e reportado. Ativo com > 20% de lacuna fica fora (VALE3).

Autoteste (4.1 das licoes): --autoteste troca TODAS as series de noticia por AR(1) aleatorio com a mesma
autocorrelacao de ordem 1 e mantem os retornos reais. A resposta certa de todo teste passa a ser "nao ha
relacao"; o que der significativo ali e falso positivo do procedimento. Saida em data/results/autoteste/.

Saida: data/results/*.csv

    python src/analise_series.py [--autoteste [--semente=K]]

--semente=K muda a semente do autoteste e grava em data/results/autoteste/semente_K/ (taxa de falso
positivo em varias sementes: src/autoteste_sementes.py).
"""
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.signal import lfilter
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss

from estatistica import ccf, granger_F, prebranquear
from config import (ALPHA_FDR, LAGS_CCF_MAX, N_PERMUTACOES, PROCESSED_DIR, RESULTS_DIR, SEED, TODOS_ATIVOS)

warnings.filterwarnings("ignore")
SEMENTE = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--semente=")), None)
rng = np.random.default_rng(SEED if SEMENTE is None else SEMENTE)
MAX_LACUNA = 0.20
XS = ["S_prob", "S_count", "D_t", "log_N", "tom_gdelt"]
YS = ["r", "abs_r"]
PARES_PLACEBO = {"PETR4": "BTC", "BTC": "PETR4", "ITUB4": "ETH", "ETH": "ITUB4"}
AUTOTESTE = "--autoteste" in sys.argv
SAIDA = RESULTS_DIR / "autoteste" if AUTOTESTE else RESULTS_DIR
if SEMENTE is not None:
    SAIDA = SAIDA / f"semente_{SEMENTE}"
CORTE_ESTABILIDADE = "2025-01-01"  # decomposicao: o padrao se repete nas duas metades do periodo?


def carregar(ativo):
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data")
    p = p.dropna(subset=["r"])
    if "N_t" in p:
        p["log_N"] = np.log1p(p["N_t"])
    imput = {}
    for c in ["S_prob", "S_count", "D_t", "tom_gdelt"]:
        if c in p:
            imput[c] = p[c].isna().mean()
            p[c] = p[c].interpolate(limit_direction="both")
    if AUTOTESTE:  # lacunas ficam as reais, para excluir os mesmos ativos
        for c in XS:
            if c in p:
                p[c] = lfilter([1], [1, -p[c].autocorr(1)], rng.standard_normal(len(p)))
    return p, imput


diag, contemp, ccfs, granger, placebos, har, cobertura, nulos_primaria = [], [], [], [], [], [], [], []
paineis = {}
for ativo in TODOS_ATIVOS:
    try:
        p, imput = carregar(ativo)
    except FileNotFoundError:
        continue
    lac = imput.get("S_prob", 1.0)
    cobertura.append({"ativo": ativo, "dias": len(p), "lacuna_S_prob": lac, "imputado_tom": imput.get("tom_gdelt")})
    # a regra de lacuna vale para CADA variavel: S_count/D_t herdam a do S_prob; log_N e contagem (sem lacuna)
    lacunas = {**imput, "S_count": lac, "D_t": lac, "log_N": 0.0}
    xs = [x for x in XS if x in p and lacunas.get(x, 1.0) <= MAX_LACUNA]
    if not xs:
        print(f"{ativo}: lacuna {lac:.0%} > {MAX_LACUNA:.0%} — fora do OE3")
        continue
    paineis[ativo] = p if lac <= MAX_LACUNA else p.drop(columns=["S_prob"])  # placebo cruzado so com serie valida

    # 5.1
    for c in xs + YS:
        s = p[c].dropna().values
        diag.append({"ativo": ativo, "serie": c, "ADF_p": adfuller(s, autolag="AIC")[1],
                     "KPSS_p": kpss(s, regression="c", nlags="auto")[1], "AC1": pd.Series(s).autocorr(1)})

    for x in xs:
        for y in YS:
            xv, yv = p[x].values, p[y].values
            # 5.2
            ols = sm.OLS((yv - yv.mean()) / yv.std(), sm.add_constant((xv - xv.mean()) / xv.std())).fit(
                cov_type="HAC", cov_kwds={"maxlags": 5})
            contemp.append({"ativo": ativo, "x": x, "y": y, "pearson": ols.params[1], "p_HAC": ols.pvalues[1],
                            "spearman": pd.Series(xv).corr(pd.Series(yv), method="spearman"),
                            "p_ingenuo": sm.OLS(yv, sm.add_constant(xv)).fit().pvalues[1]})
            # 5.3
            a, b, ordem = prebranquear(xv, yv)
            banda = 1.96 / np.sqrt(len(a))
            for k, v in ccf(a, b, LAGS_CCF_MAX).items():
                ccfs.append({"ativo": ativo, "x": x, "y": y, "lag": k, "ccf": v, "banda": banda, "AR_x": ordem,
                             "ccf_bruta": ccf(xv, yv, LAGS_CCF_MAX)[k]})
            # 5.4 — duas direcoes
            for causa, efeito in ((x, y), (y, x)):
                dados = p[[efeito, causa]]
                ordem_bic = max(1, VAR(dados.values).select_order(10).bic)
                fit = VAR(dados.values).fit(ordem_bic)
                teste = fit.test_causality(0, [1], kind="f")
                lb = acorr_ljungbox(fit.resid[:, 0], lags=[10])["lb_pvalue"].iloc[0]
                linha = {"ativo": ativo, "causa": causa, "efeito": efeito, "lags_BIC": ordem_bic,
                         "F": teste.test_statistic, "p": teste.pvalue, "estavel": fit.is_stable(),
                         "LjungBox_p": lb, "primaria": False}
                granger.append(linha)
                # 5.6a — so na direcao sentimento -> mercado, que e a afirmacao a ser defendida
                if causa == x:
                    F_real = granger_F(dados[efeito].values, dados[causa].values, ordem_bic)
                    n = len(dados)
                    nulos = [granger_F(dados[efeito].values, np.roll(dados[causa].values, rng.integers(30, n - 30)),
                                       ordem_bic) for _ in range(N_PERMUTACOES)]
                    linha["p_placebo_circular"] = (1 + np.sum(np.array(nulos) >= F_real)) / (1 + N_PERMUTACOES)
                    linha["F_placebo_p95"] = np.percentile(nulos, 95)
            # primaria: S_prob -> r, lag fixo 1
            if x == "S_prob" and y == "r":
                F1 = granger_F(p["r"].values, p["S_prob"].values, 1)
                n = len(p)
                nulos = [granger_F(p["r"].values, np.roll(p["S_prob"].values, rng.integers(30, n - 30)), 1)
                         for _ in range(N_PERMUTACOES)]
                granger.append({"ativo": ativo, "causa": "S_prob", "efeito": "r", "lags_BIC": 1, "F": F1,
                                "p": stats.f.sf(F1, 1, n - 4), "primaria": True,
                                "p_placebo_circular": (1 + np.sum(np.array(nulos) >= F1)) / (1 + N_PERMUTACOES),
                                "F_placebo_p95": np.percentile(nulos, 95)})
                nulos_primaria += [{"ativo": ativo, "F_nulo": f, "F_observado": F1} for f in nulos]  # figura

    # 5.9 — HAR-RV
    v = p["abs_r"]
    base = pd.DataFrame({"y": v.shift(-1), "d": v, "w": v.rolling(5).mean(), "m": v.rolling(22).mean()})
    extra = pd.DataFrame({c: p[c] for c in ["log_N", "D_t"] if c in xs})
    if "S_prob" in xs:
        extra["abs_S"] = p["S_prob"].abs()
    if "tom_gdelt" in xs:
        extra["abs_tom"] = p["tom_gdelt"].abs()
    d = base.join(extra).dropna()
    d = (d - d.mean()) / d.std()  # coeficientes comparaveis entre ativos
    m0 = sm.OLS(d["y"], sm.add_constant(d[["d", "w", "m"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    m1 = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    # placebo do HAR: o autoteste com sentimento ALEATORIO deu p_HAC = 0,004 no BTC (cauda pesada engana o HAC).
    # Desloca os termos de noticia JUNTOS (preserva a estrutura entre eles) e compara o ganho de R2.
    dR2 = m1.rsquared - m0.rsquared
    X0, Y = sm.add_constant(d[["d", "w", "m"]]).values, d["y"].values
    ex, n = d[list(extra)].values, len(d)
    r2 = lambda X: 1 - np.sum((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2) / np.sum((Y - Y.mean()) ** 2)
    nulos = [r2(np.column_stack([X0, np.roll(ex, rng.integers(30, n - 30), axis=0)])) - m0.rsquared
             for _ in range(N_PERMUTACOES)]
    p_dR2 = (1 + np.sum(np.array(nulos) >= dR2)) / (1 + N_PERMUTACOES)
    for c in extra:
        har.append({"ativo": ativo, "termo": c, "coef_padronizado": m1.params[c], "p_HAC": m1.pvalues[c],
                    "R2_HAR": m0.rsquared, "R2_HAR_mais_noticia": m1.rsquared, "p_placebo_dR2": p_dR2})

# 5.5 — FDR sobre a grade exploratoria inteira (a primaria fica de fora: tem alfa proprio)
g = pd.DataFrame(granger)
expl = ~g["primaria"]
g.loc[expl, "q_FDR"] = multipletests(g.loc[expl, "p"], alpha=ALPHA_FDR, method="fdr_bh")[1]

# decomposicao do Granger S_prob -> r exploratorio: o F diz que ha dependencia, nao que ela tem direcao.
# A soma dos coeficientes de S na equacao de r_{t+1} diz a direcao; as duas metades, a estabilidade.
decomp = []
for _, linha in g[(g["causa"] == "S_prob") & (g["efeito"] == "r") & expl].iterrows():
    p, L = paineis[linha["ativo"]], int(linha["lags_BIC"])
    d = pd.DataFrame({"y": p["r"].shift(-1)})
    for k in range(L):
        d[f"r{k}"], d[f"S{k}"] = p["r"].shift(k), p["S_prob"].shift(k)
    d, s = d.dropna(), [f"S{k}" for k in range(L)]
    for trecho, x in (("tudo", d), ("antes", d[d.index < CORTE_ESTABILIDADE]),
                      ("depois", d[d.index >= CORTE_ESTABILIDADE])):
        m = sm.OLS(x["y"], sm.add_constant(x.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        decomp.append({"ativo": linha["ativo"], "trecho": trecho, "n": len(x), "lags": L, "q_FDR": linha["q_FDR"],
                       **{f"coef_S_lag{k + 1}": m.params[c] for k, c in enumerate(s)},
                       "soma_coef_S": m.params[s].sum(),
                       "p_conjunto_S_HAC": float(m.f_test(", ".join(f"{c} = 0" for c in s)).pvalue)})

# 5.6c — placebo cruzado: sentimento de um ativo contra o retorno de OUTRA classe, baixa correlacao
for ativo, outro in PARES_PLACEBO.items():
    if ativo in paineis and outro in paineis and "S_prob" in paineis[ativo]:
        d = paineis[ativo][["S_prob"]].join(paineis[outro][["r"]], how="inner").dropna()
        F = granger_F(d["r"].values, d["S_prob"].values, 1)
        placebos.append({"sentimento_de": ativo, "retorno_de": outro, "n": len(d), "F_lag1": F,
                         "p": stats.f.sf(F, 1, len(d) - 4)})

SAIDA.mkdir(parents=True, exist_ok=True)
saidas = {"diagnostico": diag, "correlacao_contemporanea": contemp, "ccf": ccfs, "granger": g,
          "placebo_cruzado": placebos, "har_rv": har, "cobertura": cobertura, "decomposicao_granger": decomp,
          "placebo_nulos_primaria": nulos_primaria}
for nome, dados in saidas.items():
    pd.DataFrame(dados).to_csv(SAIDA / f"{nome}.csv", index=False)

pd.set_option("display.width", 220)
print("== PRIMARIA (S_prob -> r, lag 1)\n", g[g["primaria"]].round(4).to_string(index=False))
print("\n== Granger exploratorio com q < 0.10\n",
      g[expl & (g["q_FDR"] < 0.10)].round(4).to_string(index=False) or "nenhum")
c = pd.DataFrame(ccfs)
fora = (c["ccf"].abs() > c["banda"]) & (c["lag"] != 0)
# autoteste com ruido puro: ~5% dos lags caem fora da banda por acaso — o numero so diz algo se passar disso
print(f"\n== CCF pre-branqueada: {fora.sum()} de {(c['lag'] != 0).sum()} lags fora da banda "
      f"(acaso esperado: {0.05 * (c['lag'] != 0).sum():.0f})\n", c[fora].round(3).to_string(index=False))
print("\n== HAR-RV\n", pd.DataFrame(har).round(4).to_string(index=False))
print("\n== Placebo cruzado\n", pd.DataFrame(placebos).round(4).to_string(index=False))
print("\n== Decomposicao S_prob -> r (exploratorio)\n", pd.DataFrame(decomp).round(4).to_string(index=False))
