"""Busca sistematica de episodios de preco que mexeram nos ativos, alem dos maiores dias isolados.

Um choque como o tarifaco de abril/2025 nao aparece entre os maiores DIAS: e uma sequencia de quedas medias.
  1) episodios: maiores altas e quedas ACUMULADAS em JANELA pregoes, sem sobreposicao (escolha gulosa)
  2) choques comuns: dias em que >= 3 dos 5 ativos tiveram |r| acima do percentil 95 do proprio ativo
Para cada episodio: sentimento medio antes (5 dias), durante e depois (5 dias), cobertura relativa e as
manchetes mais repetidas da janela (criterio de cobertura, nao escolhidas a dedo).

Saida: data/results/episodios.csv, data/results/choques_comuns.csv

    python src/episodios.py
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, RESULTS_DIR, TODOS_ATIVOS
from indice import dia_de_mercado

JANELA, N_EPISODIOS, N_MANCHETES = 5, 8, 3


def gulosa(soma, n, raio):
    """Os n maiores valores de soma sem dois a menos de raio posicoes um do outro."""
    s, escolhidos = soma.copy(), []
    while len(escolhidos) < n and s.notna().any():
        i = s.index.get_loc(s.idxmax())
        escolhidos.append(s.index[i])
        s.iloc[max(0, i - raio):i + raio + 1] = np.nan
    return escolhidos


episodios, extremos = [], {}
for ativo, a in TODOS_ATIVOS.items():
    p = pd.read_csv(PROCESSED_DIR / f"painel_{ativo}.csv", parse_dates=["data"], index_col="data").dropna(subset=["r"])
    m = pd.read_parquet(PROCESSED_DIR / f"sentimento_{ativo}.parquet", columns=["title", "seendate"])
    m["dia"] = dia_de_mercado(pd.to_datetime(m["seendate"], format="%Y%m%dT%H%M%SZ", utc=True),
                              p.index.to_series().reset_index(drop=True), a["tipo"])
    extremos[ativo] = p["r"].abs() > p["r"].abs().quantile(0.95)
    acum = p["r"].rolling(JANELA).sum()  # rotulada no ULTIMO dia da janela
    base_n = p["N_t"].rolling(90, min_periods=30).mean().shift(JANELA)
    for sentido, serie in (("alta", acum), ("queda", -acum)):
        for fim in gulosa(serie, N_EPISODIOS, JANELA):
            j = p.index.get_loc(fim)
            ini = j - JANELA + 1
            dias = p.index[ini:j + 1]
            manchetes = m.loc[m["dia"].isin(dias), "title"].value_counts().head(N_MANCHETES)
            episodios.append({
                "ativo": ativo, "sentido": sentido, "inicio": dias[0].date(), "fim": fim.date(),
                "retorno_acum_%": 100 * acum.iloc[j], "pct_janelas": (acum.abs() < abs(acum.iloc[j])).mean(),
                "pior_ou_melhor_dia_%": 100 * (p["r"].iloc[ini:j + 1].min() if sentido == "queda"
                                               else p["r"].iloc[ini:j + 1].max()),
                "S_antes": p["S_prob"].iloc[max(0, ini - 5):ini].mean(), "S_durante": p["S_prob"].iloc[ini:j + 1].mean(),
                "S_depois": p["S_prob"].iloc[j + 1:j + 6].mean(),
                "cobertura_rel": p["N_t"].iloc[ini:j + 1].mean() / base_n.iloc[j] if base_n.iloc[j] else np.nan,
                "manchetes": " || ".join(f"{t} ({c})" for t, c in manchetes.items())})

ext = pd.DataFrame(extremos).fillna(False)  # acoes x cripto: dias sem pregao contam como nao extremos
comuns = ext[ext.sum(axis=1) >= 3]
choques = pd.DataFrame({"data": comuns.index.date, "n_ativos": comuns.sum(axis=1).values,
                        "ativos": comuns.apply(lambda l: ",".join(l.index[l]), axis=1).values})

ep = pd.DataFrame(episodios)
assert (ep.groupby(["ativo", "sentido"]).size() <= N_EPISODIOS).all()
ep.to_csv(RESULTS_DIR / "episodios.csv", index=False)
choques.to_csv(RESULTS_DIR / "choques_comuns.csv", index=False)

pd.set_option("display.width", 300, "display.max_colwidth", 230)
for (ativo, sentido), g in ep.groupby(["ativo", "sentido"], sort=False):
    print(f"\n=== {ativo} {sentido}s de {JANELA} pregoes")
    for _, l in g.iterrows():
        print(f"{l['inicio']}..{l['fim']} {l['retorno_acum_%']:+6.1f}% (pct {l['pct_janelas']:.0%}) "
              f"S {l['S_antes']:+.2f}/{l['S_durante']:+.2f}/{l['S_depois']:+.2f} cob x{l['cobertura_rel']:.1f}\n"
              f"      {l['manchetes'][:220]}")
print("\n=== dias com >= 3 ativos acima do percentil 95 de |r|\n", choques.to_string(index=False))
