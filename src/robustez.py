"""Robustez do resultado principal (retorno -> sentimento), pedida na revisao da banca simulada.

A) Direcao r -> S_prob, nos tres ativos com serie diaria:
   - original: VAR com ordem por BIC (como em analise_series.py) + Ljung-Box nos residuos da equacao de S;
   - mais defasagens: aumenta a ordem do VAR ate o Ljung-Box (10 lags) nao rejeitar, ou ate 20;
   - HAC: o mesmo teste por regressao com erro-padrao robusto (Newey-West), sem supor residuo limpo;
   - placebo circular: 1.000 deslocamentos do RETORNO (a direcao que faltava na Tabela 5).
B) Corte das 17h (so PETR4): o indice e refeito com corte as 16h e as 18h, e sem as manchetes de
   fechamento ("fecha", "encerra", "em alta", "em queda"...). Se r -> S fosse so efeito do corte ou das
   manchetes que descrevem o pregao, ele deveria sumir nessas variantes.

Saida: data/results/robustez_r_para_S.csv, data/results/robustez_corte.csv

    python src/robustez.py
"""
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR

from config import MIN_NOTICIAS_DIA, N_PERMUTACOES, PROCESSED_DIR, RESULTS_DIR, SEED
from estatistica import ccf, granger_F, prebranquear
from indice import dia_de_mercado

rng = np.random.default_rng(SEED)
LB_LAGS, MAX_ORDEM = 10, 20
FECHAMENTO = re.compile(r"\bfech(a|ou|am|aram|amento)\b|\bencerr(a|ou|am)\b|\bem (alta|queda)\b", re.I)


def painel(ativo):
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data")
    p = p.dropna(subset=["r"])
    return p.assign(S_prob=p["S_prob"].interpolate(limit_direction="both"))


def granger_var(dados, ordem):
    """dados: colunas [efeito, causa]. F e p de causa -> efeito e Ljung-Box da equacao do efeito."""
    fit = VAR(dados.values).fit(ordem)
    t = fit.test_causality(0, [1], kind="f")
    lb = acorr_ljungbox(fit.resid[:, 0], lags=[LB_LAGS])["lb_pvalue"].iloc[0]
    return t.test_statistic, t.pvalue, lb


def granger_hac(y, x, p):
    """Wald com erro-padrao HAC para 'as p defasagens de x nao entram na equacao de y'."""
    n = len(y)
    lag = lambda s: np.column_stack([s[p - k:n - k] for k in range(1, p + 1)])
    X = sm.add_constant(np.column_stack([lag(y), lag(x)]))
    fit = sm.OLS(y[p:], X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    R = np.zeros((p, X.shape[1]))
    R[:, 1 + p:] = np.eye(p)
    return float(fit.wald_test(R, scalar=True).pvalue)


def direcao_r_para_s(p, ativo):
    dados = p[["S_prob", "r"]]
    bic = max(1, VAR(dados.values).select_order(10).bic)
    F0, p0, lb0 = granger_var(dados, bic)
    ordem = bic
    F1, p1, lb1 = F0, p0, lb0
    while lb1 < 0.05 and ordem < MAX_ORDEM:
        ordem += 1
        F1, p1, lb1 = granger_var(dados, ordem)
    s, r = dados["S_prob"].values, dados["r"].values
    n = len(s)
    F_ols = granger_F(s, r, bic)
    nulos = np.array([granger_F(s, np.roll(r, rng.integers(30, n - 30)), bic) for _ in range(N_PERMUTACOES)])
    return {"ativo": ativo, "ordem_BIC": bic, "F_BIC": F0, "p_BIC": p0, "LjungBox_BIC": lb0,
            "ordem_LB_ok": ordem, "F_LB_ok": F1, "p_LB_ok": p1, "LjungBox_LB_ok": lb1,
            "p_HAC_ordem_LB_ok": granger_hac(s, r, ordem),
            "p_placebo": (1 + np.sum(nulos >= F_ols)) / (1 + N_PERMUTACOES),
            "F_placebo_max": nulos.max()}


def indice_variante(m, pregoes, hora, sem_fechamento):
    d = m[~m["title"].str.contains(FECHAMENTO)] if sem_fechamento else m
    dia = dia_de_mercado(pd.to_datetime(d["seendate"], format="%Y%m%dT%H%M%SZ", utc=True),
                         pregoes.to_series().reset_index(drop=True), "acao", hora)
    d = d.assign(dia=dia.values).dropna(subset=["dia"]).drop_duplicates(["dia", "title"])
    g = d.assign(s=d["p_pos"] - d["p_neg"]).groupby("dia")["s"]
    S = g.mean().where(g.size() >= MIN_NOTICIAS_DIA)
    return S.reindex(pregoes)


def corte(ativo="PETR4"):
    p = painel(ativo)
    m = pd.read_parquet(PROCESSED_DIR / f"sentimento_{ativo}.parquet",
                        columns=["title", "seendate", "p_pos", "p_neg"])
    linhas = []
    for nome, hora, sem in (("17h (original)", 17, False), ("16h", 16, False), ("18h", 18, False),
                            ("17h sem manchetes de fechamento", 17, True)):
        S = indice_variante(m, p.index, hora, sem)
        lacuna = S.isna().mean()
        d = pd.DataFrame({"S_prob": S.interpolate(limit_direction="both"), "r": p["r"]}).dropna()
        bic = max(1, VAR(d.values).select_order(10).bic)
        F_rs, p_rs, _ = granger_var(d[["S_prob", "r"]], bic)
        F_sr = granger_F(d["r"].values, d["S_prob"].values, 1)
        a, b, _ = prebranquear(d["S_prob"].values, d["r"].values)
        c = ccf(a, b, 1)
        linhas.append({"variante": nome, "manchetes_removidas_%": 100 * (1 - len(m[~m["title"].str.contains(FECHAMENTO)]) / len(m)) if sem else 0.0,
                       "dias_sem_indice_%": 100 * lacuna, "ordem_BIC": bic, "F_r_para_S": F_rs, "p_r_para_S": p_rs,
                       "F_S_para_r_lag1": F_sr, "p_S_para_r_lag1": stats.f.sf(F_sr, 1, len(d) - 4),
                       "ccf_menos1": c[-1], "ccf_0": c[0], "ccf_mais1": c[1], "banda": 1.96 / np.sqrt(len(a))})
    return pd.DataFrame(linhas)


def variante_titulo(ativo):
    """C) Indice so com as manchetes que citam o ativo no titulo: primaria, r -> S e CCF pre-branqueada."""
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data")
    p = p.dropna(subset=["r"])
    lacuna = p["S_prob_titulo"].isna().mean()
    d = pd.DataFrame({"S": p["S_prob_titulo"].interpolate(limit_direction="both"), "r": p["r"],
                      "S_original": p["S_prob"].interpolate(limit_direction="both")}).dropna()
    s, r = d["S"].values, d["r"].values
    n = len(s)
    F1 = granger_F(r, s, 1)
    nulos = np.array([granger_F(r, np.roll(s, rng.integers(30, n - 30)), 1) for _ in range(N_PERMUTACOES)])
    bic = max(1, VAR(d[["S", "r"]].values).select_order(10).bic)
    F_rs, p_rs, lb = granger_var(d[["S", "r"]], bic)
    a, b, _ = prebranquear(s, r)
    c = ccf(a, b, 1)
    rs = direcao_r_para_s(p.assign(S_prob=p["S_prob_titulo"].interpolate(limit_direction="both")), ativo)
    extra = {f"r_para_S_{k}": rs[k] for k in ("ordem_LB_ok", "F_LB_ok", "p_LB_ok", "LjungBox_LB_ok",
                                               "p_HAC_ordem_LB_ok", "p_placebo")}
    return {**extra, "ativo": ativo, "dias_sem_indice_%": 100 * lacuna, "corr_com_S_prob": d["S"].corr(d["S_original"]),
            "F_primaria": F1, "p_primaria": stats.f.sf(F1, 1, n - 4),
            "p_primaria_placebo": (1 + np.sum(nulos >= F1)) / (1 + N_PERMUTACOES),
            "ordem_BIC": bic, "F_r_para_S": F_rs, "p_r_para_S": p_rs, "LjungBox": lb,
            "ccf_menos1": c[-1], "ccf_0": c[0], "ccf_mais1": c[1], "banda": 1.96 / np.sqrt(len(a))}


def har_com_sinal(ativo):
    """D) O VAR usou S com sinal -> |r|; o HAR usou |S|. Aqui o HAR recebe S com sinal (so ele, e junto dos
    termos originais), com o mesmo p-valor HAC e o mesmo placebo do ganho de R2 de analise_series.py."""
    p = painel(ativo)
    v = p["r"].abs()
    base = pd.DataFrame({"y": v.shift(-1), "d": v, "w": v.rolling(5).mean(), "m": v.rolling(22).mean()})
    linhas = []
    # "+ r_t": controle do efeito alavancagem (queda hoje -> volatilidade amanha); S reage a r_t no mesmo dia,
    # entao sem esse controle S pode so estar carregando o sinal do retorno. Aqui so S e deslocado no placebo.
    for nome, extra in (("S com sinal", pd.DataFrame({"S": p["S_prob"]})),
                        ("S com sinal + r_t", pd.DataFrame({"S": p["S_prob"], "r_t": p["r"]})),
                        ("S com sinal + termos originais",
                         pd.DataFrame({"S": p["S_prob"], "abs_S": p["S_prob"].abs(), "log_N": np.log1p(p["N_t"]),
                                       "D_t": p["D_t"].interpolate(limit_direction="both"),
                                       "abs_tom": p["tom_gdelt"].interpolate(limit_direction="both").abs()}))):
        d = base.join(extra).dropna()
        d = (d - d.mean()) / d.std()
        ctrl = ["d", "w", "m"] + [c for c in extra if c == "r_t"]  # r_t e controle, fica no modelo base
        noticia = [c for c in extra if c != "r_t"]
        m0 = sm.OLS(d["y"], sm.add_constant(d[ctrl])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        m1 = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        X0, Y = sm.add_constant(d[ctrl]).values, d["y"].values
        ex, n = d[noticia].values, len(d)
        r2 = lambda X: 1 - np.sum((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2) / np.sum((Y - Y.mean()) ** 2)
        nulos = np.array([r2(np.column_stack([X0, np.roll(ex, rng.integers(30, n - 30), axis=0)])) - m0.rsquared
                          for _ in range(N_PERMUTACOES)])
        dR2 = m1.rsquared - m0.rsquared
        linhas.append({"ativo": ativo, "variante": nome, "n": n, "coef_S": m1.params["S"], "p_HAC_S": m1.pvalues["S"],
                       "R2_HAR": m0.rsquared, "R2_com_noticia": m1.rsquared,
                       "p_placebo_dR2": (1 + np.sum(nulos >= dR2)) / (1 + N_PERMUTACOES)})
    return linhas


def sem_tendencia(ativo):
    """E) KPSS com tendencia ('ct') e S x |r| (contemporaneo, HAC) e S -> |r| (Granger + placebo circular) com as
    series originais e sem tendencia (menos a media dos 90 dias ANTERIORES, como no volume). Se a tendencia
    comum (cobertura e volatilidade caindo juntas) inflasse a significancia, ela cairia na versao sem tendencia."""
    from statsmodels.tsa.stattools import kpss
    p = painel(ativo)
    p["abs_r"] = p["r"].abs()
    kp = {f"KPSS_ct_p_{c}": kpss(v.dropna(), regression="ct", nlags="auto")[1]
          for c, v in (("S_prob", p["S_prob"]), ("abs_r", p["abs_r"]), ("log_N", np.log1p(p["N_t"])))}
    linhas = []
    for versao in ("original", "sem tendencia (90 dias)"):
        d = p[["S_prob", "abs_r"]]
        if versao != "original":
            d = d - d.rolling(90, min_periods=30).mean().shift(1)
        d = d.dropna()
        z = (d - d.mean()) / d.std()
        ols = sm.OLS(z["abs_r"], sm.add_constant(z["S_prob"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        bic = max(1, VAR(d[["abs_r", "S_prob"]].values).select_order(10).bic)
        F, pv, lb = granger_var(d[["abs_r", "S_prob"]], bic)
        s, v, n = d["S_prob"].values, d["abs_r"].values, len(d)
        F_ols = granger_F(v, s, bic)
        nulos = np.array([granger_F(v, np.roll(s, rng.integers(30, n - 30)), bic) for _ in range(N_PERMUTACOES)])
        linhas.append({"ativo": ativo, "versao": versao, "n": n, **kp, "corr_S_absr": ols.params["S_prob"],
                       "p_HAC_corr": ols.pvalues["S_prob"], "ordem_BIC": bic, "F_S_para_absr": F,
                       "p_S_para_absr": pv, "p_placebo_S_para_absr": (1 + np.sum(nulos >= F_ols)) / (1 + N_PERMUTACOES)})
    return linhas


def sobreviventes():
    """F) Todo teste noticia -> mercado que passou no FDR e no placebo circular (granger.csv), em qualquer
    variavel de noticia, nao so S_prob. Efeito r: a mesma decomposicao do BTC (soma dos coeficientes da noticia
    e teste conjunto em 2022-2024 e 2025-2026). Efeito |r|: HAR (d, w, m) + aquela variavel de noticia (em
    modulo, se tem sinal), com p HAC e placebo do ganho de R2, como em analise_series.py."""
    g = pd.read_csv(RESULTS_DIR / "granger.csv")
    g = g[~g["primaria"] & (g["q_FDR"] < 0.05) & (g["p_placebo_circular"] < 0.05)]
    linhas = []
    for _, t in g.iterrows():
        p = pd.read_csv(PROCESSED_DIR / f"painel_{t['ativo']}.csv", parse_dates=["data"], index_col="data")
        p = p.dropna(subset=["r"])
        p["log_N"] = np.log1p(p["N_t"])
        x = p[t["causa"]].interpolate(limit_direction="both")
        base = {"ativo": t["ativo"], "causa": t["causa"], "efeito": t["efeito"], "lags": int(t["lags_BIC"]),
                "q_FDR": t["q_FDR"], "p_placebo_granger": t["p_placebo_circular"]}
        if t["efeito"] == "r":
            L = int(t["lags_BIC"])
            d = pd.DataFrame({"y": p["r"].shift(-1)})
            for k in range(L):
                d[f"r{k}"], d[f"x{k}"] = p["r"].shift(k), x.shift(k)
            d, cols = d.dropna(), [f"x{k}" for k in range(L)]
            for trecho, s in (("tudo", d), ("2022-2024", d[d.index < "2025-01-01"]), ("2025-2026", d[d.index >= "2025-01-01"])):
                m = sm.OLS(s["y"], sm.add_constant(s.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                linhas.append({**base, "verificacao": f"decomposicao {trecho}", "soma_coef": m.params[cols].sum(),
                               "p": float(m.f_test(", ".join(f"{c} = 0" for c in cols)).pvalue)})
        else:
            v = p["r"].abs()
            termo = x if t["causa"] == "log_N" else x.abs()
            d = pd.DataFrame({"y": v.shift(-1), "d": v, "w": v.rolling(5).mean(), "m": v.rolling(22).mean(),
                              "r_t": p["r"], "x": termo}).dropna()
            d = (d - d.mean()) / d.std()
            # "HAR": como no artigo; "HAR + r_t": o retorno do dia (com sinal) entra como controle do efeito alavancagem
            for nome, ctrl in (("HAR", ["d", "w", "m"]), ("HAR + r_t", ["d", "w", "m", "r_t"])):
                m0 = sm.OLS(d["y"], sm.add_constant(d[ctrl])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                m1 = sm.OLS(d["y"], sm.add_constant(d[ctrl + ["x"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                X0, Y, n = sm.add_constant(d[ctrl]).values, d["y"].values, len(d)
                r2 = lambda X: 1 - np.sum((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2) / np.sum((Y - Y.mean()) ** 2)
                nulos = np.array([r2(np.column_stack([X0, np.roll(d["x"].values, rng.integers(30, n - 30))])) - m0.rsquared
                                  for _ in range(N_PERMUTACOES)])
                dR2 = m1.rsquared - m0.rsquared
                linhas.append({**base, "verificacao": nome, "coef": m1.params["x"], "p": m1.pvalues["x"],
                               "dR2": dR2, "p_placebo_dR2": (1 + np.sum(nulos >= dR2)) / (1 + N_PERMUTACOES)})
    f = pd.DataFrame(linhas)
    for nome in ("HAR", "HAR + r_t"):  # FDR entre os testes de volatilidade de cada especificacao
        ok = f["verificacao"] == nome
        f.loc[ok, "q_placebo_dR2"] = multipletests(f.loc[ok, "p_placebo_dR2"], method="fdr_bh")[1]
    return f


if __name__ == "__main__":
    a = pd.DataFrame([direcao_r_para_s(painel(x), x) for x in ("PETR4", "BTC", "ETH")])
    b = corte()
    c = pd.DataFrame([variante_titulo(x) for x in ("PETR4", "BTC", "ETH")])  # depois de A e B: nao muda o rng deles
    a.to_csv(RESULTS_DIR / "robustez_r_para_S.csv", index=False)
    b.to_csv(RESULTS_DIR / "robustez_corte.csv", index=False)
    c.to_csv(RESULTS_DIR / "robustez_titulo.csv", index=False)
    d = pd.DataFrame([l for x in ("PETR4", "BTC", "ETH") for l in har_com_sinal(x)])  # depois de A, B e C
    d["q_FDR_placebo"] = multipletests(d["p_placebo_dR2"], method="fdr_bh")[1]  # familia: as 9 linhas de D
    d.to_csv(RESULTS_DIR / "robustez_har_sinal.csv", index=False)
    print("\n== D) HAR com S com sinal\n", d.round(4).to_string(index=False))
    e = pd.DataFrame([l for x in ("PETR4", "BTC", "ETH") for l in sem_tendencia(x)])  # depois de A-D
    e.to_csv(RESULTS_DIR / "robustez_tendencia.csv", index=False)
    print("\n== E) tendencia\n", e.round(4).to_string(index=False))
    f = sobreviventes()  # depois de A-E
    f.to_csv(RESULTS_DIR / "robustez_sobreviventes.csv", index=False)
    print("\n== F) noticia -> mercado que passou no FDR e no placebo\n", f.round(4).to_string(index=False))
    pd.set_option("display.width", 250)
    print("== A) r -> S_prob\n", a.round(4).to_string(index=False))
    print("\n== B) corte das 17h (PETR4)\n", b.round(4).to_string(index=False))
    print("\n== C) indice so com o ativo no titulo\n", c.round(4).to_string(index=False))
