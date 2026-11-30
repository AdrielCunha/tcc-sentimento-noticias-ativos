"""Sugestao do orientador: os maiores movimentos de preco do periodo comparados ao sentimento inferido.

Espelho do conjunto B do estudo de eventos: la o evento e escolhido pelo sentimento extremo; aqui, pelo PRECO.
  1) tabela: os N_TABELA maiores dias de alta e de queda de cada ativo, com S_prob na vespera, no dia e no
     seguinte, N_t e a manchete mais repetida do dia (a de maior cobertura, nao escolhida a dedo)
  2) perfil: S_prob padronizado (z) medio de t-5 a t+5 em torno dos N_PERFIL maiores dias de alta e de queda,
     com IC de 95%, nos ativos com serie diaria. Se o sentimento antecipasse o preco, o desvio apareceria
     ANTES de t = 0.
  3) eventos conhecidos: so os que uma manchete do PROPRIO corpus, no dia, nomeia (EVENTOS abaixo; a busca que
     levou a eles esta em episodios.py). O nome do evento nunca vem de fora dos dados.

Saida: data/results/maiores_movimentos.csv, data/results/maiores_movimentos_perfil.csv,
data/results/eventos_conhecidos.csv e as tabelas .tex do artigo (a figura sai do figuras.py)

    python src/maiores_movimentos.py
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, RESULTS_DIR, TODOS_ATIVOS
from indice import dia_de_mercado

N_TABELA, N_PERFIL, JANELA = 10, 20, 5
# (ativo, dia, nome, regex que a manchete do dia precisa conter para confirmar o evento)
EVENTOS = [("PETR4", "2022-10-31", "Eleição de Lula", r"eleito"),
           ("BTC", "2022-11-09", "Quebra da FTX", r"FTX"),
           ("BTC", "2024-01-11", "Aprovação dos ETFs de bitcoin", r"bitcoin funds|ETF"),
           ("PETR4", "2024-05-15", "Demissão do presidente da Petrobras", r"Prates"),
           ("BTC", "2024-11-06", "Eleição de Trump", r"Trump"),
           ("PETR4", "2025-04-03", "Tarifas dos EUA", r"[Tt]arifa")]

tabela, perfil, conhecidos = [], [], []
for ativo, a in TODOS_ATIVOS.items():
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data").dropna(subset=["r"])
    m = pd.read_parquet(PROCESSED_DIR / f"sentimento_{ativo}.parquet", columns=["title", "seendate"])
    m["dia"] = dia_de_mercado(pd.to_datetime(m["seendate"], format="%Y%m%dT%H%M%SZ", utc=True),
                              p.index.to_series().reset_index(drop=True), a["tipo"])
    s = p["S_prob"]
    for sentido, eventos in (("alta", p["r"].nlargest(N_TABELA)), ("queda", p["r"].nsmallest(N_TABELA))):
        for dia, r in eventos.items():
            i = p.index.get_loc(dia)
            do_dia = m.loc[m["dia"] == dia, "title"]
            tabela.append({"ativo": ativo, "sentido": sentido, "data": dia.date(), "retorno_%": 100 * r,
                           "S_prob_vespera": s.iloc[i - 1] if i > 0 else np.nan, "S_prob_dia": s.iloc[i],
                           "S_prob_seguinte": s.iloc[i + 1] if i + 1 < len(s) else np.nan, "N_t": p["N_t"].iloc[i],
                           "manchete_mais_repetida": do_dia.value_counts().index[0] if len(do_dia) else "",
                           "repeticoes": do_dia.value_counts().iloc[0] if len(do_dia) else 0})
    for _, dia, nome, padrao in [e for e in EVENTOS if e[0] == ativo]:
        i = p.index.get_loc(pd.Timestamp(dia))
        citam = m.loc[(m["dia"] == p.index[i]) & m["title"].str.contains(padrao), "title"].value_counts()
        assert len(citam), f"{ativo} {dia}: nenhuma manchete do dia cita '{padrao}' - evento nao confirmado"
        conhecidos.append({"ativo": ativo, "data": p.index[i].date(), "evento": nome,
                           "r_5_antes_%": 100 * p["r"].iloc[i - 5:i].sum(), "r_dia_%": 100 * p["r"].iloc[i],
                           "r_5_desde_%": 100 * p["r"].iloc[i:i + 5].sum(),
                           "S_vespera": s.iloc[i - 1], "S_dia": s.iloc[i], "S_seguinte": s.iloc[i + 1],
                           "cobertura_rel": p["N_t"].iloc[i] / p["N_t"].iloc[i - 90:i].mean(),
                           "manchete": citam.index[0], "manchetes_que_citam": citam.sum()})
    if s.notna().mean() < 0.8:  # VALE3 e ITUB4: sem serie diaria, so entram na tabela
        continue
    z = ((s - s.mean()) / s.std()).values
    for sentido, eventos in (("alta", p["r"].nlargest(N_PERFIL)), ("queda", p["r"].nsmallest(N_PERFIL))):
        pos = [p.index.get_loc(d) for d in eventos.index]
        for k in range(-JANELA, JANELA + 1):
            v = np.array([z[i + k] for i in pos if 0 <= i + k < len(z)])
            v = v[~np.isnan(v)]
            perfil.append({"ativo": ativo, "sentido": sentido, "k": k, "n": len(v), "z_medio": v.mean(),
                           "ic95": 1.96 * v.std(ddof=1) / np.sqrt(len(v))})

tabela, perfil = pd.DataFrame(tabela), pd.DataFrame(perfil)
assert (tabela.groupby(["ativo", "sentido"]).size() == N_TABELA).all()
tabela.to_csv(RESULTS_DIR / "maiores_movimentos.csv", index=False)
perfil.to_csv(RESULTS_DIR / "maiores_movimentos_perfil.csv", index=False)

# linhas da tabela do artigo (3 maiores altas e quedas de PETR4 e BTC), geradas daqui para nao transcrever a mao
ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
          "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
num = lambda v, casas: "n.d." if pd.isna(v) else f"${v:+.{casas}f}$".replace(".", ",")


def manchete_tex(titulo, ativo):
    """Escapa para LaTeX, marca o titulo truncado na fonte com [...] e poe em italico as manchetes em ingles."""
    t = "".join(ESCAPE.get(c, c) for c in titulo).rstrip()
    if t.endswith("...") or t.endswith("…"):
        t = t.rstrip(".…").rstrip()
        t = t.rsplit(" ", 1)[0] if " " in t else t  # a ultima palavra pode estar cortada ("Nov" de "Nova York")
        t += r" [\ldots]"
    return rf"\textit{{{t}}}" if TODOS_ATIVOS[ativo]["tipo"] != "acao" else t


assert manchete_tex("derruba ações em Nov...", "PETR4") == r"derruba ações em [\ldots]"
assert manchete_tex("a", "BTC") == r"\textit{a}"
linhas = []
for ativo in ("PETR4", "BTC"):
    for sentido in ("alta", "queda"):
        for _, l in tabela[(tabela["ativo"] == ativo) & (tabela["sentido"] == sentido)].head(3).iterrows():
            manchete = manchete_tex(l["manchete_mais_repetida"], ativo)
            linhas.append(f"{ativo} & {pd.Timestamp(l['data']):%d/%m/%Y} & {num(l['retorno_%'], 1)} & "
                          f"{num(l['S_prob_vespera'], 2)} & {num(l['S_prob_dia'], 2)} & "
                          f"{num(l['S_prob_seguinte'], 2)} & {manchete} \\\\")
    if ativo == "PETR4":
        linhas.append(r"\midrule")
cabecalho = [r"\begin{tabular}{@{}llrrrrp{0.5\textwidth}@{}}", r"\toprule",
             r"Ativo & Data & $r$ (\%) & $S_{t-1}$ & $S_t$ & $S_{t+1}$ & Manchete mais repetida \\", r"\midrule"]
(RESULTS_DIR / "maiores_movimentos_tabela.tex").write_text(
    "\n".join(cabecalho + linhas + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

conhecidos = pd.DataFrame(conhecidos).sort_values("data")
conhecidos.to_csv(RESULTS_DIR / "eventos_conhecidos.csv", index=False)
linhas = [f"{l['evento']} & {l['ativo']} & {pd.Timestamp(l['data']):%d/%m/%Y} & {num(l['r_5_antes_%'], 1)} & "
          f"{num(l['r_dia_%'], 1)} & {num(l['r_5_desde_%'], 1)} & {num(l['S_vespera'], 2)} & {num(l['S_dia'], 2)} & "
          f"{num(l['S_seguinte'], 2)} & {l['cobertura_rel']:.1f}".replace(".", ",") + r"$\times$ & "
          + manchete_tex(l["manchete"], l["ativo"]) + r" \\" for _, l in conhecidos.iterrows()]
cabecalho = [r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.11\textwidth}lrrrrrrrr"
             r">{\raggedright\arraybackslash}p{0.27\textwidth}@{}}", r"\toprule",
             r"Evento & Ativo & Data & \multicolumn{3}{c}{Retorno (\%)} & \multicolumn{3}{c}{$S^{\mathit{prob}}$}"
             r" & Cob. & Manchete do dia que cita o evento \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             r" & & & $[-5,-1]$ & $0$ & $[0,+4]$ & $t-1$ & $t$ & $t+1$ & & \\", r"\midrule"]
(RESULTS_DIR / "eventos_conhecidos_tabela.tex").write_text(
    "\n".join(cabecalho + linhas + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

pd.set_option("display.width", 250, "display.max_colwidth", 90)
print(tabela.round(3).to_string(index=False))
print("\nS_prob padronizado em torno dos", N_PERFIL, "maiores movimentos (t = 0: dia do movimento)")
print(perfil.pivot_table(index="k", columns=["ativo", "sentido"], values="z_medio").round(2).to_string())
