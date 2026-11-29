"""Fase 5.8 — estudo de eventos (OE4). MacKinlay (1997): market model + testes BMP e Corrado.

Dois conjuntos de eventos, com status diferente (GUIA §15):
  A) EXOGENO — fatos relevantes da CVM (so acoes). Datados pela empresa, nao pela reacao da midia.
     Sinal do evento = argmax do FinBERT-PT-BR sobre o `assunto` do fato relevante.
  B) ENDOGENO — dias de sentimento extremo no GDELT (S_prob <= p10 ou >= p90, com N_t >= N_min).
     A noticia pode ser REACAO ao preco (vale sobretudo para cripto, GUIA §17): CAR[-5,-1] e
     reportado justamente para expor isso.

Modelo normal: acoes -> market model contra o IBOV; cripto -> media constante (nao ha indice de mercado
equivalente). Estimacao: JANELA_ESTIMACAO pregoes terminando em t=-11.
Eventos do mesmo ativo a menos de 5 pregoes de outro anterior sao descartados (sobreposicao de janelas).
CVM sem hora de entrega -> a janela principal e CAR[0,+1], nao so t=0.

Saida: data/results/eventos_resumo.csv (+ eventos_detalhe.csv)

    python src/estudo_eventos.py [--espacamento=11]

--espacamento: minimo de pregoes entre dois eventos do mesmo ativo (padrao 5). Com a janela [-5,+5] (11
pregoes), so 11 garante janelas sem dia em comum; a saida vai com sufixo _esp11 (teste de sensibilidade).
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import (JANELA_ESTIMACAO, JANELA_EVENTOS, MIN_NOTICIAS_DIA, PERCENTIL_EXTREMO, PROCESSED_DIR, RAW_DIR,
                    RESULTS_DIR, TODOS_ATIVOS)

L0, L1 = JANELA_EVENTOS
ESPACAMENTO = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--espacamento=")), 5)
SUFIXO = "" if ESPACAMENTO == 5 else f"_esp{ESPACAMENTO}"
JANELAS_CAR = {"CAR[-5,-1]": (-5, -1), "AR[0]": (0, 0), "CAR[0,+1]": (0, 1), "CAR[-1,+1]": (-1, 1),
               "CAR[+2,+5]": (2, 5), "CAR[-5,+5]": (-5, 5)}

precos = pd.read_csv(RAW_DIR / "precos.csv", parse_dates=["data"])
ret = np.log(precos.pivot(index="data", columns="ativo", values="close")).diff()


def anormais(ativo, t0):
    """AR na janela [L0,L1] e desvio da estimacao, ou None se faltar historia. t0 = posicao do evento."""
    r = ret[ativo].dropna()
    est = slice(t0 - 10 - JANELA_ESTIMACAO, t0 - 10)
    if est.start < 0 or t0 + L1 >= len(r):
        return None
    ri = r.iloc[est]
    jan = r.iloc[t0 + L0:t0 + L1 + 1]
    if TODOS_ATIVOS[ativo]["tipo"] == "acao":
        rm = ret["IBOV"].reindex(r.index)
        X = np.column_stack([np.ones(len(ri)), rm.iloc[est].values])
        coef, *_ = np.linalg.lstsq(X, ri.values, rcond=None)
        resid = ri.values - X @ coef
        ar = jan.values - (coef[0] + coef[1] * rm.iloc[t0 + L0:t0 + L1 + 1].values)
        r2 = 1 - resid.var() / ri.values.var()
    else:
        resid = ri.values - ri.mean()
        ar = jan.values - ri.mean()
        r2 = np.nan
    return ar, resid.std(ddof=2), resid, r2


def corrado(ar_evento, resid_est, k):
    """Estatistica de posto de Corrado (1989) para o dia relativo k, agregada entre eventos."""
    desvios, total = [], []
    for ar, res in zip(ar_evento, resid_est):
        serie = np.concatenate([res, ar])
        postos = stats.rankdata(serie) / (len(serie) + 1) - 0.5
        total.append(postos)
        desvios.append(postos[len(res) + (k - L0)])
    total = np.array(total)
    s = np.sqrt(np.mean(total.mean(axis=0) ** 2))
    return np.mean(desvios) / s


def rodar(eventos, nome):
    """eventos: DataFrame com ativo, dia (pregao), grupo. Devolve linhas de resumo por (grupo, janela)."""
    detalhe, linhas = [], []
    for ativo, ev in eventos.groupby("ativo"):
        idx = ret[ativo].dropna().index
        ev = ev.assign(t0=np.searchsorted(idx.values, ev["dia"].values)).sort_values("t0")
        ev = ev[ev["t0"].diff().fillna(99) >= ESPACAMENTO]  # sobreposicao
        for _, e in ev.iterrows():
            res = anormais(ativo, int(e["t0"]))
            if res is None:
                continue
            ar, sd, resid, r2 = res
            linha = {"conjunto": nome, "ativo": ativo, "dia": idx[int(e["t0"])], "grupo": e["grupo"], "sd": sd,
                     "r2": r2, "ar": ar, "resid": resid}
            for j, (a, b) in JANELAS_CAR.items():
                linha[j] = ar[a - L0:b - L0 + 1].sum()
            detalhe.append(linha)
    det = pd.DataFrame(detalhe)
    for (ativo_ou_todos, grupo), g in [((a, gr), g) for (a, gr), g in det.groupby(["ativo", "grupo"])] + \
                                     [(("TODOS", gr), g) for gr, g in det.groupby("grupo")]:
        for j, (a, b) in JANELAS_CAR.items():
            car = g[j].values
            scar = car / (g["sd"].values * np.sqrt(b - a + 1))
            n = len(g)
            t_bmp = scar.mean() / (scar.std(ddof=1) / np.sqrt(n)) if n > 2 else np.nan
            linhas.append({"conjunto": nome, "ativo": ativo_ou_todos, "grupo": grupo, "janela": j, "n": n,
                           "CAR_medio_%": 100 * car.mean(), "t_BMP": t_bmp,
                           "p_BMP": 2 * stats.t.sf(abs(t_bmp), n - 1) if n > 2 else np.nan,
                           "z_Corrado_t0": corrado(g["ar"], g["resid"], 0) if j == "AR[0]" else np.nan,
                           "R2_medio": g["r2"].mean()})
    return det, pd.DataFrame(linhas)


# --- A) CVM ---
cvm = pd.read_parquet(PROCESSED_DIR / "sentimento_cvm.parquet")
cvm["dia"] = pd.to_datetime(cvm["data"])
cvm["grupo"] = cvm[["p_pos", "p_neg", "p_neu"]].idxmax(axis=1).map({"p_pos": "positivo", "p_neg": "negativo",
                                                                   "p_neu": "neutro"})
cvm = cvm.sort_values("p_neg", ascending=False).drop_duplicates(["ativo", "dia"])  # mesmo dia: o mais negativo
det_a, res_a = rodar(cvm[["ativo", "dia", "grupo"]], "A_CVM")
# |AR| no dia do evento vs |residuo| na estimacao: o fato relevante MOVE o preco, qualquer que seja o sinal?
det_a["abs_ratio"] = [np.abs(ar[-L0:-L0 + 2]).mean() / np.abs(res).mean() for ar, res in zip(det_a["ar"], det_a["resid"])]

# --- B) sentimento extremo no GDELT ---
partes = []
for ativo in TODOS_ATIVOS:
    arq = PROCESSED_DIR / f"painel_{ativo}.csv"
    if not arq.exists():
        continue
    p = pd.read_csv(arq, parse_dates=["data"])
    if "S_prob" not in p:
        continue
    p = p[p["N_t"] >= MIN_NOTICIAS_DIA]
    lo, hi = np.percentile(p["S_prob"], PERCENTIL_EXTREMO)
    partes += [p[p["S_prob"] <= lo].assign(ativo=ativo, grupo="negativo"),
               p[p["S_prob"] >= hi].assign(ativo=ativo, grupo="positivo")]
det_b = res_b = None
if partes:
    ev_b = pd.concat(partes).rename(columns={"data": "dia"})
    det_b, res_b = rodar(ev_b[["ativo", "dia", "grupo"]], "B_GDELT")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
res = pd.concat([r for r in (res_a, res_b) if r is not None])
# a grade (conjunto x ativo x grupo x janela) tem dezenas de testes: mesma regra do Granger, FDR sobre tudo
ok = res["p_BMP"].notna()
res.loc[ok, "q_FDR"] = multipletests(res.loc[ok, "p_BMP"], method="fdr_bh")[1]
# sensibilidade a familia: so as acoes (conjunto A inteiro + conjunto B das tres acoes; o "TODOS" do B mistura cripto)
so_acoes = ok & (res["ativo"].isin(["PETR4", "VALE3", "ITUB4"]) | ((res["conjunto"] == "A_CVM") & (res["ativo"] == "TODOS")))
res.loc[so_acoes, "q_FDR_so_acoes"] = multipletests(res.loc[so_acoes, "p_BMP"], method="fdr_bh")[1]
res.to_csv(RESULTS_DIR / f"eventos_resumo{SUFIXO}.csv", index=False)
pd.concat([d for d in (det_a, det_b) if d is not None]).drop(columns=["ar", "resid"]).to_csv(
    RESULTS_DIR / f"eventos_detalhe{SUFIXO}.csv", index=False)

pd.set_option("display.width", 200)
print(res[res["janela"].isin(["CAR[-5,-1]", "AR[0]", "CAR[0,+1]", "CAR[+2,+5]"])]
      .round(3).to_string(index=False))
print("\n|AR| em [0,+1] / |residuo| da estimacao (1 = nada acontece):")
print(det_a.groupby("ativo")["abs_ratio"].agg(["mean", "median", "count"]).round(2))
print("t (abs_ratio > 1):", stats.ttest_1samp(np.log(det_a["abs_ratio"]), 0).pvalue)
