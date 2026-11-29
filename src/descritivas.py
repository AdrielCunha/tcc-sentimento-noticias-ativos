"""Numeros descritivos citados no artigo (cobertura, classes, correlacoes entre ativos, CVM).

Regra: todo numero do texto sai de um script. Este junta os que nao pertencem a nenhuma analise.

  cobertura          manchetes, media/dia, maximo/dia, % com o termo no titulo, repetidas no mesmo dia,
                     % de dias com indice (N_t >= N_min, ja alinhado), media/dia por ano
  classes            argmax do FinBERT, S_prob medio, correlacao diaria com o tom do GDELT e com o indice so-titulo
  correlacao_ativos  log-retornos diarios entre ativos e contra o IBOV
  cvm                fatos relevantes e dias de evento por ativo; R2 medio do market model no conjunto A
  portais            documentos das acoes vindos de portais financeiros (o plano previa raspa-los a parte)
  sanidade           frases de teste passadas pelos dois modelos (pulada se o torch nao carregar)

Saida: data/results/descritivas_*.csv

    python src/descritivas.py
"""
import numpy as np
import pandas as pd

from config import PERIODO_FIM, PERIODO_INICIO, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, TODOS_ATIVOS

PORTAIS = {"InfoMoney": "infomoney.com.br", "Valor Econômico": "valor.globo.com", "Estadão": "estadao.com.br"}

dias_periodo = pd.date_range(PERIODO_INICIO, PERIODO_FIM, freq="D")
cobertura, anual, classes = [], [], []
for ativo in TODOS_ATIVOS:
    s = pd.read_parquet(PROCESSED_DIR / f"sentimento_{ativo}.parquet")
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"])
    p = p[p["r"].notna()]
    dia = s["data"].dt.normalize()
    por_dia = dia.value_counts().reindex(dias_periodo, fill_value=0)
    cobertura.append({"ativo": ativo, "manchetes": len(s), "media_dia": len(s) / len(dias_periodo),
                      "max_dia": por_dia.max(), "dia_do_max": por_dia.idxmax().date(),
                      "pct_termo_no_titulo": s["em_titulo"].mean(),
                      "pct_repetidas_mesmo_dia": 1 - len(s.assign(d=dia).drop_duplicates(["d", "title"])) / len(s),
                      "pct_dias_com_indice": p["S_prob"].notna().mean(),
                      "manchetes_nos_indices": int(p["N_t"].sum())})  # sem repetidas, no calendario do ativo
    for ano, n in por_dia.groupby(por_dia.index.year):
        anual.append({"ativo": ativo, "ano": ano, "media_dia": n.mean()})
    if p["S_prob"].notna().mean() > 0.8:  # so os ativos com serie diaria
        classe = s[["p_pos", "p_neg", "p_neu"]].idxmax(axis=1).value_counts(normalize=True)
        classes.append({"ativo": ativo, "pct_neg": classe.get("p_neg", 0), "pct_neu": classe.get("p_neu", 0),
                        "pct_pos": classe.get("p_pos", 0), "S_prob_medio": p["S_prob"].mean(),
                        "corr_tom_gdelt": p["S_prob"].corr(p["tom_gdelt"]),
                        "corr_so_titulo": p["S_prob"].corr(p["S_prob_titulo"])})
cobertura = pd.DataFrame(cobertura)
cobertura["PETR4_vezes_maior"] = cobertura.loc[cobertura["ativo"] == "PETR4", "media_dia"].iloc[0] / cobertura["media_dia"]

precos = pd.read_csv(RAW_DIR / "precos.csv", parse_dates=["data"])
ret = np.log(precos.pivot(index="data", columns="ativo", values="close")).diff()
ret = ret[(ret.index >= PERIODO_INICIO) & (ret.index <= PERIODO_FIM)]
corr = ret.corr()  # pares: cada um com os dias que tem em comum (acoes x cripto so nos pregoes)

cvm = pd.read_csv(RAW_DIR / "cvm_fatos_relevantes.csv", parse_dates=["data"])
eventos = pd.read_csv(RESULTS_DIR / "eventos_detalhe.csv")
cvm_res = pd.DataFrame({"fatos": cvm.groupby("ativo").size(), "dias_de_evento": cvm.groupby("ativo")["data"].nunique(),
                        "eventos_sem_sobreposicao": eventos[eventos["conjunto"] == "A_CVM"].groupby("ativo").size(),
                        "R2_market_model_medio": eventos[eventos["conjunto"] == "A_CVM"].groupby("ativo")["r2"].mean()})

urls = pd.concat([pd.read_parquet(PROCESSED_DIR / f"sentimento_{a}.parquet", columns=["url"])
                  for a, c in TODOS_ATIVOS.items() if c["tipo"] == "acao"])["url"]
portais = pd.DataFrame({"portal": list(PORTAIS), "documentos": [int(urls.str.contains(d, regex=False).sum())
                                                                 for d in PORTAIS.values()],
                        "total_acoes": len(urls)})

FRASES = {"BTC": ["Bitcoin crashes"]}  # exemplo citado na Metodologia (FinBERT em ingles)
try:
    from sentimento import classificar, modelo_de  # carrega o torch
    sanidade = pd.concat([classificar(f, modelo_de(a)).assign(ativo=a, frase=f) for a, f in FRASES.items()])
except OSError as e:  # ex.: Windows bloqueando a DLL do torch; mantem o CSV da rodada anterior
    print("sanidade pulada (torch nao carregou):", e)
    sanidade = None

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
for nome, df in {"cobertura": cobertura, "cobertura_anual": pd.DataFrame(anual), "classes": pd.DataFrame(classes),
                 "correlacao_ativos": corr, "cvm": cvm_res, "portais": portais, "sanidade": sanidade}.items():
    if df is not None:
        df.to_csv(RESULTS_DIR / f"descritivas_{nome}.csv", index=nome in ("correlacao_ativos", "cvm"))

pd.set_option("display.width", 220)
print(cobertura.round(3).to_string(index=False))
print("\n", pd.DataFrame(anual).pivot(index="ano", columns="ativo", values="media_dia").round(1).to_string())
print("\n", pd.DataFrame(classes).round(3).to_string(index=False))
print("\n", corr.round(3).to_string())
print("\n", cvm_res.round(3).to_string(), "\n total de fatos:", len(cvm))
print("\n", portais.to_string(index=False))
if sanidade is not None:
    print("\n", sanidade.round(3).to_string(index=False))
