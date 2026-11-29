"""Fases 3 + 4.3 — alinhamento temporal, retornos e indices diarios de sentimento. Um painel por ativo.

Alinhamento (GUIA §7 — o ponto mais caro de errar):
- acoes: seendate (UTC) -> America/Sao_Paulo; a partir das 17h, fim de semana ou feriado -> PROXIMO pregao.
  O calendario de pregoes e o proprio calendario de precos do Yahoo (dia com preco = dia de pregao).
- cripto: candle diario do Yahoo fecha 00:00 UTC -> data UTC do seendate.

Indices por dia t (manchetes repetidas no mesmo dia contam UMA vez: republicacao de release nao e evento novo):
  s_i = p_pos - p_neg ;  S_prob = media(s_i) ;  S_count = (P - N)/(P + Neu + N)  [Eq. 1, Hiew et al. 2019]
  D_t = desvio-padrao(s_i) ;  H = media da entropia de cada manchete
  N_t < MIN_NOTICIAS_DIA -> indices NaN, nunca zero (resposta a Fernanda)

Saida: data/processed/painel_<ATIVO>.csv

    python src/indice.py
"""

import numpy as np
import pandas as pd

from config import (HORA_CORTE_B3, MIN_NOTICIAS_DIA, PERIODO_FIM, PERIODO_INICIO, PROCESSED_DIR, RAW_DIR,
                    TODOS_ATIVOS, TZ_MERCADO)

precos = pd.read_csv(RAW_DIR / "precos.csv", parse_dates=["data"])
timeline = pd.read_csv(RAW_DIR / "gdelt_timeline.csv", parse_dates=["data"])
corte = int(HORA_CORTE_B3.split(":")[0])


def dia_de_mercado(seen_utc, pregoes, tipo, hora=corte):
    """hora: corte do pregao (17h no trabalho; outros valores so para o teste de robustez)."""
    if tipo == "cripto":
        return seen_utc.dt.tz_localize(None).dt.normalize()
    local = seen_utc.dt.tz_convert(TZ_MERCADO)
    dia = local.dt.tz_localize(None).dt.normalize() + pd.to_timedelta((local.dt.hour >= hora).astype(int), unit="D")
    # proximo pregao >= dia (cobre fim de semana e feriado)
    idx = np.searchsorted(pregoes.values, dia.values, side="left")
    out = pd.Series(pd.NaT, index=dia.index)
    ok = idx < len(pregoes)
    out[ok] = pregoes.values[idx[ok]]
    return out


if __name__ == "__main__":
    for ativo, a in TODOS_ATIVOS.items():
        p = precos[precos["ativo"] == ativo].set_index("data")["close"]
        painel = pd.DataFrame({"r": np.log(p / p.shift(1))})
        painel["abs_r"] = painel["r"].abs()
        painel["vol_5d"], painel["vol_21d"] = painel["r"].rolling(5).std(), painel["r"].rolling(21).std()

        tl = timeline[timeline["ativo"] == ativo].set_index("data")[["artigos", "tom"]]
        if a["tipo"] == "acao":
            # a timeline e por dia-calendario UTC, sem hora: nao da para aplicar o corte das 17h. O dia vai para o
            # proprio pregao (meio-dia UTC), fim de semana/feriado somam no seguinte. So serve para analise
            # CONTEMPORANEA (5.9); precedencia temporal usa as manchetes, que tem hora.
            tl.index = dia_de_mercado(pd.Series(tl.index.tz_localize("UTC") + pd.Timedelta(hours=12)),
                                      p.index.to_series().reset_index(drop=True), "acao").values
            tl = tl.groupby(level=0).agg({"artigos": "sum", "tom": "mean"})
        painel = painel.join(tl.rename(columns={"artigos": "artigos_gdelt", "tom": "tom_gdelt"}))

        arq = PROCESSED_DIR / f"sentimento_{ativo}.parquet"
        if arq.exists():
            m = pd.read_parquet(arq)
            m["dia"] = dia_de_mercado(pd.to_datetime(m["seendate"], format="%Y%m%dT%H%M%SZ", utc=True),
                                      p.index.to_series().reset_index(drop=True), a["tipo"])
            m = m.dropna(subset=["dia"]).drop_duplicates(["dia", "title"])
            m["s"] = m["p_pos"] - m["p_neg"]
            pr = m[["p_pos", "p_neg", "p_neu"]].clip(1e-12)
            m["H"] = -(pr * np.log(pr)).sum(axis=1)
            m["rot"] = pr.idxmax(axis=1)
            g = m.groupby("dia")
            d = pd.DataFrame({"N_t": g.size(), "S_prob": g["s"].mean(), "D_t": g["s"].std(), "H": g["H"].mean(),
                              "S_count": (g["rot"].apply(lambda r: (r == "p_pos").sum() - (r == "p_neg").sum()))
                              / g.size()})
            painel = painel.join(d)
            painel["N_t"] = painel["N_t"].fillna(0).astype(int)
            painel.loc[painel["N_t"] < MIN_NOTICIAS_DIA, ["S_prob", "S_count", "D_t", "H"]] = np.nan
            # robustez: so manchetes com o ativo NO TITULO (o indice principal inclui as que so o citam no texto)
            gt = m[m["em_titulo"]].groupby("dia")
            painel = painel.join(pd.DataFrame({"N_t_titulo": gt.size(), "S_prob_titulo": gt["s"].mean()}))
            painel["N_t_titulo"] = painel["N_t_titulo"].fillna(0).astype(int)
            painel.loc[painel["N_t_titulo"] < MIN_NOTICIAS_DIA, "S_prob_titulo"] = np.nan

        painel = painel.loc[PERIODO_INICIO:PERIODO_FIM].rename_axis("data")
        painel.to_csv(PROCESSED_DIR / f"painel_{ativo}.csv")
        cob = f"{painel['S_prob'].notna().mean():.1%} dias com indice" if "S_prob" in painel else "sem manchetes"
        print(f"{ativo:6s} {len(painel)} dias  {cob}")
