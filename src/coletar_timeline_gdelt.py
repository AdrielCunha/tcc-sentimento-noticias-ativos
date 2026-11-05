"""Fase 2.2a — series diarias do GDELT para o periodo inteiro, UMA chamada por ativo e por serie.

- timelinevolraw: numero de artigos por dia (cobertura, N_min, volume x volatilidade da Fase 5.9)
- timelinetone:   tom medio do proprio GDELT (lexico). Nao substitui o FinBERT — serve de segunda
                  medida de sentimento, com cobertura COMPLETA, para comparar com a amostra de manchetes

Saida: data/raw/gdelt_timeline.csv (data, ativo, artigos, tom)

    python src/coletar_timeline_gdelt.py
"""
from datetime import datetime, timedelta

import pandas as pd

from config import PERIODO_FIM, PERIODO_INICIO, RAW_DIR, TODOS_ATIVOS
from gdelt import consultar

inicio = datetime.fromisoformat(PERIODO_INICIO)
fim = datetime.fromisoformat(PERIODO_FIM) + timedelta(days=1)


def serie(query, mode):
    tl = consultar(query, mode, inicio, fim, timelinesmooth=0).get("timeline", [])
    if not tl:
        return pd.Series(dtype=float)
    pts = tl[0]["data"]
    return pd.Series({pd.Timestamp(p["date"][:8]).date(): p["value"] for p in pts})


partes = []
for nome, a in TODOS_ATIVOS.items():
    vol, tom = serie(a["query_gdelt"], "timelinevolraw"), serie(a["query_gdelt"], "timelinetone")
    df = pd.DataFrame({"artigos": vol, "tom": tom}).rename_axis("data").reset_index()
    df.insert(1, "ativo", nome)
    partes.append(df)
    print(f"{nome:6s} {len(df):5d} dias  media {df['artigos'].mean():7.1f} art/dia  "
          f"max {df['artigos'].max():6.0f}  dias<3: {(df['artigos'] < 3).mean():6.1%}")

RAW_DIR.mkdir(parents=True, exist_ok=True)
pd.concat(partes).to_csv(RAW_DIR / "gdelt_timeline.csv", index=False)
